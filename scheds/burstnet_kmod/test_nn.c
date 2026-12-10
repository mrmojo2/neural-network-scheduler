/* Userspace check of burstnet_nn.h against the Python mirror (test_nn.py).
 * stdin: "F x1..x24" (Q8 inputs) -> forward;  "L v" -> l1p_q8;  "E y" -> exp2_q8 */
#include <stdint.h>
#include <stdio.h>
typedef int32_t s32; typedef int64_t s64; typedef uint16_t u16; typedef uint32_t u32; typedef uint64_t u64;
static inline int fls64(u64 x) { return x ? 64 - __builtin_clzll(x) : 0; }
#include "burstnet_model.h"
#include "burstnet_nn.h"
int main(void)
{
	char c;
	while (scanf(" %c", &c) == 1) {
		if (c == 'F') {
			s32 x[BN_NF];
			for (int i = 0; i < BN_NF; i++)
				if (scanf("%d", &x[i]) != 1) return 1;
			printf("%lld\n", (long long)forward(x));
		} else if (c == 'L') {
			unsigned long long v;
			if (scanf("%llu", &v) != 1) return 1;
			printf("%d\n", l1p_q8(v));
		} else if (c == 'E') {
			long long y;
			if (scanf("%lld", &y) != 1) return 1;
			printf("%llu\n", (unsigned long long)exp2_q8(y));
		}
	}
	return 0;
}
