# Writing your own analysis

Put a Python file in the `CytoMAP/extensions` folder inside your home folder, then restart CytoMAP.
Each analysis appears in the menus, and CytoMAP makes its form from the options you list. If a file
has a mistake, CytoMAP still starts and shows a note saying what went wrong.

Extensions run with full access to your computer, so only use ones from people you trust.

```python
from typing import Annotated

from pydantic import Field

from cytomap.analyses.base import (
    ChannelName, Context, DataTable, Options, Result, SampleIds, analysis,
)


class BrightCellOptions(Options):
    samples: SampleIds
    channel: Annotated[ChannelName, Field(title="Channel")]
    above: Annotated[float, Field(title="Brighter than")] = 10
    """In the units of the channel."""


@analysis("Count bright cells", "My analyses")
def bright_cells(context: Context, options: BrightCellOptions) -> Result:
    """Count the cells above a value in each sample."""
    rows = []
    for sample in context.choose(options.samples):
        values = sample.column(options.channel)
        rows.append([sample.name, int((values > options.above).sum())])
    bars = {"type": "bar", "x": [r[0] for r in rows], "y": [r[1] for r in rows]}
    return Result(
        figures=[{"data": [bars], "layout": {"title": {"text": options.channel}}}],
        tables=[DataTable("Bright cells", ["Sample", "Cells"], rows)],
    )
```

- Figures are [Plotly](https://plotly.com/javascript/) charts, written as dictionaries.
- `sample.channels` holds one array for each channel, and `sample.gates` one for each cell type.
- To add or replace a channel, use `set_channel(sample, "Name", values)`, and for a cell type use
  `set_gate(sample, ("Name",), inside)`. Both come from `cytomap.core.editing` and need one value for
  every cell, in the same order. Anything already counted from the old values is worked out again.
  Do not change the arrays themselves, since that could not be undone if your analysis stops.
- To add a sample, use `context.add_samples([sample])`. It needs X, Y and Z, and appears once your
  analysis has finished.
- Everything you change is kept only if your analysis finishes. If it fails or is stopped, the
  samples stay as they were. Plots show the old values until then.
- For neighbourhoods, `table.average("CD3")` is the average over the cells that have a value, and
  `table.total("CD3")` is their total.
- Raise `ValueError("...")` to tell the person what to do differently.
- Call `context.progress(0.5, "Half way")` in slow analyses, so that they can be followed and stopped.

The built-in analyses in `backend/src/cytomap/analyses/` are written the same way.
The installed app includes NumPy, pandas, SciPy, scikit-learn and shapely, but no other packages can
be added to it. Run CytoMAP from its source code if you need more.
