#!/usr/bin/env bash
# One-time preparation for procwatch/collect.py (experiments/00-dataset.md).
# Run as your user, not root. Everything goes to work/ (not in git):
#   work/binutils-configured/  out-of-tree configured build of ~/src/binutils-2.35.2
#                              (collect.py copies it to work/binutils-build before
#                              every compile capture)
#   work/binutils-src.sha256   checksum of the source tree, recorded in config.json
#   work/testsrc2-1080p30.mkv  the video mpv plays (generated: no download)
#   work/fio.dat               the 2 GiB file fio reads
# Also builds benchmark/workloads/bin/periodic and fetches the aquarium demo.
set -euo pipefail
[[ $EUID -ne 0 ]] || { echo "run as your user, not root" >&2; exit 1; }
cd "$(dirname "$0")/.."
ROOT=$PWD
SRC=${BINUTILS_SRC:-$HOME/src/binutils-2.35.2}
W=$ROOT/work
mkdir -p "$W"

echo "== periodic"
make -s -C benchmark/workloads

echo "== aquarium"
[[ -e benchmark/aquarium/site/aquarium/aquarium.html ]] || benchmark/aquarium/fetch.sh

echo "== binutils source checksum ($SRC)"
(cd "$SRC" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum \
	| cut -d' ' -f1) > "$W/binutils-src.sha256"
cat "$W/binutils-src.sha256"

echo "== binutils configure (out of tree; the source is only read)"
rm -rf "$W/binutils-configured"
mkdir -p "$W/binutils-configured"
# gnu11: binutils 2.35 predates C23, today's GCC default
(cd "$W/binutils-configured" && "$SRC/configure" -q --disable-werror --disable-nls \
	--disable-gdb --disable-gdbserver --disable-sim --disable-gprofng \
	CFLAGS="-O2 -std=gnu11" CXXFLAGS="-O2" >/dev/null)
# Configure every subproject too (binutils runs their configure scripts during
# make), then delete what that compiled: every capture starts the same
# compile from scratch, with no configure scripts left to run. (Without the
# clean, the rest of the build took only 71 s at -j2: shorter than a capture.)
make -s -C "$W/binutils-configured" -j"$(nproc)" configure-host >/dev/null 2>&1
make -s -C "$W/binutils-configured" clean >/dev/null 2>&1

echo "== video"
[[ -e $W/testsrc2-1080p30.mkv ]] || ffmpeg -loglevel error -f lavfi \
	-i testsrc2=size=1920x1080:rate=30 -t 60 -c:v libx264 -preset medium -crf 23 \
	-threads 1 -pix_fmt yuv420p "$W/testsrc2-1080p30.mkv"

echo "== fio file (2 GiB)"
[[ -e $W/fio.dat ]] || fio --name=prep --filename="$W/fio.dat" --size=2G --rw=write \
	--bs=1M --direct=1 --output=/dev/null

echo "done: $W"
