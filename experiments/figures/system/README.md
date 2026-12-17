# System block diagram

`system-block-diagram.dot` is the source (Graphviz). Edit the text in it and
re-render all three formats:

```bash
cd experiments/figures/system
dot -Tpng -Gdpi=200 system-block-diagram.dot -o system-block-diagram.png
dot -Tpdf           system-block-diagram.dot -o system-block-diagram.pdf   # for the report
dot -Tsvg           system-block-diagram.dot -o system-block-diagram.svg
```

- Each box is one `name [label=<...>]` line; `<b>...</b>` is bold, `<br/>` a new line.
- Arrows are `a -> b [label="..."]` lines; the arrows between stages are at the end of the file.
- Colours: blue = kernel space, grey = user space, orange = the model and its data.
