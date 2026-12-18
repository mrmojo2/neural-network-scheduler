#!/bin/sh
# Rebuild flowcharts-explained.pdf from the .md (pandoc + headless Chromium).
cd "$(dirname "$0")" || exit 1
tmp=$(mktemp --suffix=.html) || exit 1
pandoc flowcharts-explained.md -s --embed-resources --css pdf-style.css -o "$tmp" &&
chromium --headless --disable-gpu --no-pdf-header-footer \
	--print-to-pdf=flowcharts-explained.pdf "file://$tmp" 2>/dev/null
rm -f "$tmp"
