CC       := clang
BPFTOOL  := bpftool
ARCH     := $(shell uname -m | sed -e 's/x86_64/x86/' -e 's/aarch64/arm64/')

CFLAGS     := -g -O2 -Wall -Wextra
BPF_CFLAGS := -g -O2 -Wall -Wno-missing-declarations -target bpf -D__TARGET_ARCH_$(ARCH)

BIN  := bin
APP  := $(BIN)/procwatch
BOBJ := $(BIN)/procwatch.bpf.o
SKEL := procwatch.skel.h

.PHONY: all clean

all: $(APP)

$(BIN):
	mkdir -p $@

$(APP): procwatch.c events.h $(SKEL) | $(BIN)
	$(CC) $(CFLAGS) procwatch.c -o $@ -lbpf

$(SKEL): $(BOBJ)
	$(BPFTOOL) gen skeleton $< > $@

$(BOBJ): procwatch.bpf.c events.h vmlinux.h | $(BIN)
	$(CC) $(BPF_CFLAGS) -c procwatch.bpf.c -o $@

# Only generated when missing; delete it to regenerate for a new kernel.
vmlinux.h:
	$(BPFTOOL) btf dump file /sys/kernel/btf/vmlinux format c > $@

clean:
	rm -rf $(BIN) $(SKEL)
