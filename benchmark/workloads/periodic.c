// SPDX-License-Identifier: GPL-2.0
/*
 * periodic: threads that wake on a period, compute for a while, and sleep,
 * like a video, audio or game loop; the "periodic" family of the dataset
 * (experiments/00-dataset.md).
 *
 *   periodic [-t THREADS] [-u UTIL] [-d SECONDS] [-s SEED] [-r]
 *
 * Every thread runs a sequence of MODES, each lasting 2-6 s. A mode has a
 * period P (1, 2, 5, 10, 16.7 or 33.3 ms) and a mean compute time C. In each
 * period the thread computes for c ~ log-normal(mean C, sigma 0.3) of its own
 * CPU time (CLOCK_THREAD_CPUTIME_ID, so c is the burst whatever the
 * contention), then sleeps until the next period, which starts P * (1 +- 10 %)
 * after the previous one (re-synchronised to now if it is already late). So a
 * task's history predicts its next burst, but not exactly, and the
 * prediction has to follow when the mode changes.
 *
 * Mean demand: UTIL CPUs in total (default 1.5), spread over the threads; each
 * mode draws its duty C/P from [0.5, 1.5] x the thread's share, at most 0.9.
 * Everything random comes from SEED (default 1), so a capture can be repeated.
 *
 * -r (experiment 01): at exit, print one JSON line with every period's
 *   wake lateness (the actual start minus the time the thread asked to be
 *   woken at: what the scheduler controls) and the share of missed periods
 *   (the compute ran past the next period's start). Without -r the workload
 *   is exactly the dataset's: the same random sequence, no extra clock reads.
 */
#define _GNU_SOURCE
#include <math.h>
#include <pthread.h>
#include <string.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>

static const double periods_ms[] = { 1, 2, 5, 10, 16.7, 33.3 };
#define N_PERIODS (sizeof(periods_ms) / sizeof(periods_ms[0]))

static int n_threads = 4;
static double util = 1.5, duration_s = 90;
static uint64_t seed = 1;
static uint64_t t_end;
static int report;

struct stats {			/* per thread, with -r */
	uint32_t *late_ns;	/* wake lateness of every period, capped at ~4.3 s */
	size_t n, cap;
	uint64_t missed;
};
static struct stats st[256];

static void record(struct stats *s, uint64_t late)
{
	if (s->n == s->cap) {
		s->cap = s->cap ? 2 * s->cap : 65536;
		s->late_ns = realloc(s->late_ns, s->cap * sizeof(*s->late_ns));
		if (!s->late_ns) {
			perror("realloc");
			exit(1);
		}
	}
	s->late_ns[s->n++] = late > UINT32_MAX ? UINT32_MAX : (uint32_t)late;
}

struct rng { uint64_t s; };

static uint64_t next_u64(struct rng *r)	/* splitmix64 */
{
	uint64_t z = (r->s += 0x9e3779b97f4a7c15ull);

	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
	z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
	return z ^ (z >> 31);
}

static double uniform(struct rng *r)	/* [0, 1) */
{
	return (next_u64(r) >> 11) * (1.0 / 9007199254740992.0);
}

static double normal(struct rng *r)
{
	double u1 = uniform(r), u2 = uniform(r);

	return sqrt(-2 * log(1 - u1)) * cos(2 * M_PI * u2);
}

static uint64_t now_ns(clockid_t c)
{
	struct timespec ts;

	clock_gettime(c, &ts);
	return (uint64_t)ts.tv_sec * 1000000000ull + ts.tv_nsec;
}

static void sleep_until(uint64_t t)
{
	struct timespec ts = { .tv_sec = t / 1000000000ull, .tv_nsec = t % 1000000000ull };

	while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, NULL))
		;
}

static volatile uint64_t sink;

static void compute(uint64_t ns)	/* spin for ns of this thread's CPU time */
{
	uint64_t end = now_ns(CLOCK_THREAD_CPUTIME_ID) + ns, x = sink;

	while (now_ns(CLOCK_THREAD_CPUTIME_ID) < end)
		for (int i = 0; i < 5000; i++)	/* ~3 us between clock reads */
			x = x * 6364136223846793005ull + 1442695040888963407ull;
	sink = x;
}

static int cmp_u32(const void *a, const void *b)
{
	uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;

	return (x > y) - (x < y);
}

static void print_report(void)
{
	size_t n = 0, k = 0;
	uint64_t missed = 0;

	for (int i = 0; i < n_threads; i++) {
		n += st[i].n;
		missed += st[i].missed;
	}
	uint32_t *all = malloc((n ? n : 1) * sizeof(*all));

	if (!all) {
		perror("malloc");
		exit(1);
	}
	for (int i = 0; i < n_threads; i++) {
		memcpy(all + k, st[i].late_ns, st[i].n * sizeof(*all));
		k += st[i].n;
	}
	qsort(all, n, sizeof(*all), cmp_u32);
#define Q(q) (n ? all[(size_t)((q) * (n - 1))] / 1e3 : 0.0)
	printf("{\"periods\": %zu, \"missed\": %llu, \"missed_share\": %.6f, "
	       "\"wake_lateness_us\": {\"p50\": %.1f, \"p90\": %.1f, \"p99\": %.1f, "
	       "\"p999\": %.1f, \"max\": %.1f, \"mean\": %.1f}}\n",
	       n, (unsigned long long)missed, n ? (double)missed / n : 0.0,
	       Q(0.5), Q(0.9), Q(0.99), Q(0.999), n ? all[n - 1] / 1e3 : 0.0,
	       ({ double m = 0; for (size_t i = 0; i < n; i++) m += all[i]; n ? m / n / 1e3 : 0.0; }));
	free(all);
}

static void *thread_main(void *arg)
{
	long id = (long)arg;
	struct stats *s = &st[id];
	struct rng r = { seed * 1000003ull + (uint64_t)id };
	double share = util / n_threads;
	uint64_t t = now_ns(CLOCK_MONOTONIC);

	while (t < t_end) {
		double p_ns = periods_ms[next_u64(&r) % N_PERIODS] * 1e6;
		double duty = share * (0.5 + uniform(&r));
		double c_mean = (duty < 0.9 ? duty : 0.9) * p_ns;
		/* log-normal with mean c_mean and sigma 0.3 of the log */
		double mu = log(c_mean) - 0.3 * 0.3 / 2;
		uint64_t mode_end = t + (uint64_t)((2 + 4 * uniform(&r)) * 1e9);

		while (t < mode_end && t < t_end) {
			if (report) {	/* t: when this period asked to start */
				uint64_t start = now_ns(CLOCK_MONOTONIC);

				record(s, start > t ? start - t : 0);
			}
			compute((uint64_t)exp(mu + 0.3 * normal(&r)));
			t += (uint64_t)(p_ns * (0.9 + 0.2 * uniform(&r)));
			uint64_t now = now_ns(CLOCK_MONOTONIC);

			if (t < now) {
				t = now;	/* late: start the next period now */
				s->missed++;
			}
			sleep_until(t);
		}
	}
	return NULL;
}

int main(int argc, char **argv)
{
	pthread_t th[256];
	int c;

	while ((c = getopt(argc, argv, "t:u:d:s:rh")) != -1) {
		switch (c) {
		case 't': n_threads = atoi(optarg); break;
		case 'u': util = atof(optarg); break;
		case 'd': duration_s = atof(optarg); break;
		case 's': seed = strtoull(optarg, NULL, 10); break;
		case 'r': report = 1; break;
		default:
			fprintf(stderr, "usage: %s [-t THREADS] [-u UTIL] [-d SECONDS] [-s SEED] [-r]\n", argv[0]);
			return 1;
		}
	}
	if (n_threads < 1 || n_threads > 256 || util <= 0) {
		fprintf(stderr, "bad -t or -u\n");
		return 1;
	}
	t_end = now_ns(CLOCK_MONOTONIC) + (uint64_t)(duration_s * 1e9);
	for (long i = 0; i < n_threads; i++)
		if (pthread_create(&th[i], NULL, thread_main, (void *)i)) {
			perror("pthread_create");
			return 1;
		}
	for (int i = 0; i < n_threads; i++)
		pthread_join(th[i], NULL);
	if (report)
		print_report();
	return 0;
}
