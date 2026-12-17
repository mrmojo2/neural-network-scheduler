#!/bin/sh
# Render every flowchart to PNG (200 dpi), PDF and SVG.
cd "$(dirname "$0")" || exit 1
for f in *.dot; do
	n=${f%.dot}
	dot -Tpng -Gdpi=200 "$f" -o "$n.png" &&
	dot -Tpdf "$f" -o "$n.pdf" &&
	dot -Tsvg "$f" -o "$n.svg" && echo "$n"
done
