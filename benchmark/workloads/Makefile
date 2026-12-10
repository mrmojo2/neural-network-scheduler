CC     := cc
CFLAGS := -O2 -Wall -Wextra

bin/periodic: periodic.c | bin
	$(CC) $(CFLAGS) $< -o $@ -lm -lpthread

bin:
	mkdir -p $@

clean:
	rm -rf bin
