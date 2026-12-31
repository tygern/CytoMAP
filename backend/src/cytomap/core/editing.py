"""Change the cell types, channels and rows of samples.

Always change cell types and channels here, so that everything worked out from them follows.
"""

from dataclasses import replace

import numpy as np
import pandas as pd

from cytomap.core.gating import cells_in_shape
from cytomap.core.provenance import before_rows_change, carry_over, rename_inputs, renaming
from cytomap.core.sample import (
    AXES,
    GatePath,
    GateShape,
    Input,
    Neighbourhoods,
    Sample,
    Scan,
    Table,
)


def members_of(sample: Sample, path: GatePath) -> np.ndarray:
    """Cells of one type, or every cell for the empty path."""
    if not path:
        return np.ones(len(sample), dtype=np.bool_)
    if path not in sample.gates:
        raise ValueError(f"{sample.name} has no cell type called {'/'.join(path)}")
    return sample.gates[path].astype(np.bool_)


def inside_shape(sample: Sample, shape: GateShape) -> np.ndarray:
    for axis in shape.axes:
        if axis not in sample.channels:
            raise ValueError(f"{sample.name} has no channel called {axis}")
    x, y = (sample.channels[axis] for axis in shape.axes)
    return cells_in_shape(x, y, shape)


def set_gate(
    sample: Sample, path: GatePath, member: np.ndarray, shape: GateShape | None = None
) -> None:
    """Make or replace a cell type. Cell types inside it lose any cells that it has lost."""
    # Work everything out first, so that a problem leaves the sample as it was.
    found = {path: np.asarray(member, dtype=np.bool_)}
    if len(found[path]) != len(sample):
        raise ValueError("A cell type needs one value for every cell")
    for child in sorted(sample.gates, key=len):
        if len(child) > len(path) and child[: len(path)] == path:
            parent = child[:-1]
            while parent not in found and parent not in sample.gates:
                parent = parent[:-1]
            within = found.get(parent, sample.gates.get(parent))
            drawn = sample.shapes.get(child)
            own = sample.gates[child] if drawn is None else inside_shape(sample, drawn)
            found[child] = own.astype(np.bool_) & np.asarray(within, dtype=np.bool_)
    sample.gates.update(found)
    sample.guesses.discard(path)
    if shape is None:
        sample.shapes.pop(path, None)
    else:
        sample.shapes[path] = shape
    for table in sample.neighbourhoods.values():
        for changed in found:
            table.forget(gate=changed)


def set_channel(sample: Sample, name: str, values: np.ndarray) -> list[str]:
    """Make or replace a channel. Returns gates that were drawn on the old values.

    Those keep their cells but lose their outline, which would no longer fit. Undefined values, such
    as from dividing by zero, become blank.
    """
    if len(values) != len(sample):
        raise ValueError("A channel needs one value for every cell")
    if name in sample.labels or any(name in t.own for t in sample.neighbourhoods.values()):
        raise ValueError(
            f"{sample.name} already uses the name {name} for regions or for neighbourhoods. "
            "Choose another"
        )
    replaced = name in sample.channels
    sample.unchecked.discard(name)
    sample.runs.pop(name, None)
    values = np.asarray(values, dtype=np.float64)
    sample.channels[name] = np.where(np.isfinite(values), values, np.nan)
    for table in sample.neighbourhoods.values():
        table.forget(channel=name)
    return _detach(sample, name) if replaced else []


def set_neighbourhoods(sample: Sample, scan: Scan, table: Neighbourhoods | None) -> bool:
    """Replace or remove one kind of neighbourhoods, with the regions that cells got from them.

    Returns whether there were any before.
    """
    old = sample.neighbourhoods.pop(scan, None)
    if old is not None:
        for name in old.labels:
            sample.labels.pop(name, None)
    if table is not None:
        sample.neighbourhoods[scan] = table
    return old is not None


def set_microns(sample: Sample, microns: float) -> None:
    """Say how long one unit of the positions is, and correct the sizes of neighbourhoods."""
    ratio = microns / sample.microns
    sample.microns = microns
    for table in sample.neighbourhoods.values():
        scale = ratio ** (2 if table.flat else 3)
        table.size *= scale
        if table.effective_size is not None:
            table.effective_size = table.effective_size * scale


def rename_channel(sample: Sample, old: str, new: str) -> None:
    for table in (sample, *sample.neighbourhoods.values()):
        if new in table.channels:
            raise ValueError(f"{sample.name} already has a channel called {new}")
    sample.channels = {new if k == old else k: v for k, v in sample.channels.items()}
    sample.unchecked = {new if k == old else k for k in sample.unchecked}
    sample.runs = {new if k == old else k: v for k, v in sample.runs.items()}
    for table in sample.neighbourhoods.values():
        if old in table.own:
            continue
        table.channels = {new if k == old else k: v for k, v in table.channels.items()}
        table.measured = {new if k == old else k: v for k, v in table.measured.items()}
    rename_inputs(
        sample, renaming(Input("cells", "channel", (old,)), Input("cells", "channel", (new,)))
    )
    _rename_axis(sample, old, new)
    for path, shape in sample.shapes.items():
        if old in shape.axes:
            x, y = (new if axis == old else axis for axis in shape.axes)
            sample.shapes[path] = GateShape((x, y), shape.points, shape.log)


def remove_channel(sample: Sample, name: str) -> list[str]:
    """Returns gates that were drawn on it. They keep their cells but lose their outline."""
    sample.channels.pop(name, None)
    sample.unchecked.discard(name)
    sample.runs.pop(name, None)
    for table in sample.neighbourhoods.values():
        table.forget(channel=name)
    return _detach(sample, name)


def _rename_axis(sample: Sample, old: str, new: str) -> None:
    for name, surface in sample.surfaces.items():
        if old in surface.axes:
            axes = tuple(new if axis == old else axis for axis in surface.axes)
            sample.surfaces[name] = replace(surface, axes=axes)


def _detach(sample: Sample, channel: str) -> list[str]:
    # A surface keeps its shape, but must not be used with values that it was not drawn on.
    if channel not in AXES:
        taken = {*sample.channels, *(axis for s in sample.surfaces.values() for axis in s.axes)}
        earlier, number = f"{channel} (earlier)", 2
        while earlier in taken:
            earlier, number = f"{channel} (earlier {number})", number + 1
        _rename_axis(sample, channel, earlier)
    gone = [path for path, shape in sample.shapes.items() if channel in shape.axes]
    for path in gone:
        del sample.shapes[path]
    return ["/".join(path) for path in gone]


def rename_gate(sample: Sample, old: GatePath, new: GatePath) -> None:
    """Rename a cell type along with everything inside it."""
    if old == new or old not in sample.gates:
        return
    if new in sample.gates:
        raise ValueError(f"{sample.name} already has a cell type called {'/'.join(new)}")

    follow = renaming(Input("cells", "gate", old), Input("cells", "gate", new))

    def moved(path: GatePath) -> GatePath:
        return follow(Input("cells", "gate", path)).name

    for table in (sample, *sample.neighbourhoods.values()):
        table.gates = {moved(path): values for path, values in table.gates.items()}
    sample.shapes = {moved(path): shape for path, shape in sample.shapes.items()}
    sample.guesses = set(map(moved, sample.guesses))
    rename_inputs(sample, follow)


def remove_gate(sample: Sample, gone: GatePath) -> None:
    """Remove a cell type along with everything inside it. The cells themselves are kept."""

    def kept(path: GatePath) -> bool:
        return path[: len(gone)] != gone

    for table in (sample, *sample.neighbourhoods.values()):
        table.gates = {path: values for path, values in table.gates.items() if kept(path)}
    sample.shapes = {path: shape for path, shape in sample.shapes.items() if kept(path)}
    sample.guesses = set(filter(kept, sample.guesses))


def lasting_labels(sample: Sample) -> dict[str, np.ndarray]:
    """Regions found from the cells themselves, not from neighbourhoods that may be discarded.

    Regions within or made from those of neighbourhoods would mean nothing without them.
    """
    lost = {name for table in sample.neighbourhoods.values() for name in table.labels}
    lost |= {
        name
        for name, inputs in sample.origins.items()
        if any(used.place != "cells" for used in inputs)
    }
    return {name: values for name, values in sample.labels.items() if name not in lost}


def subset(sample: Sample, rows: np.ndarray, name: str) -> Sample:
    """A new sample with only some of the cells, and without neighbourhoods or their regions."""
    kept = Sample(
        name=name,
        channels={k: v[rows] for k, v in sample.channels.items()},
        gates={k: v[rows] for k, v in sample.gates.items()},
        labels={k: v[rows] for k, v in lasting_labels(sample).items()},
        unchecked=set(sample.unchecked),
        runs=dict(sample.runs),
        guesses=set(sample.guesses),
        made_from=[sample.id],
        shapes=dict(sample.shapes),
        group=sample.group,
        annotation=sample.annotation,
        microns=sample.microns,
    )
    carry_over(kept, before_rows_change(sample))
    return kept


def merge(samples: list[Sample], name: str) -> tuple[Sample, list[str]]:
    """Put the cells of several samples together. Also returns notes about what was left out."""

    def shared(kind: str) -> tuple[list[str], list[str]]:
        held = [list(lasting_labels(s) if kind == "labels" else getattr(s, kind)) for s in samples]
        kept = [c for c in held[0] if all(c in names for names in held)]
        return kept, sorted({c for names in held for c in names} - set(kept))

    if len({s.microns for s in samples}) > 1:
        raise ValueError("The positions in these samples are in different units, so convert them")
    cleared = {n for s in samples for n in s.labels.keys() - lasting_labels(s).keys()}
    channels, lost_channels = shared("channels")
    labels, lost_labels = shared("labels")
    # Numbers from separate runs would look as if they could be compared.
    apart_from = [c for c in channels if len({s.runs.get(c, "") for s in samples}) > 1]
    channels = [c for c in channels if c not in apart_from]
    gates = list(dict.fromkeys(path for s in samples for path in s.gates))
    notes = [
        f"Left out {kind} that some samples do not have: {', '.join(lost)}"
        for kind, lost in (("channels", lost_channels), ("regions", lost_labels))
        if lost
    ]
    if apart_from:
        notes.append(
            f"Left out {', '.join(apart_from)}, which came from separate runs, so the numbers do "
            "not mean the same in each sample. Make them again in the new one"
        )
    if cleared:
        notes.append(
            f"Left out regions of neighbourhoods: {', '.join(sorted(cleared))}. Make "
            "neighbourhoods in the new sample to find its regions"
        )
    for path in gates:
        if without := [s.name for s in samples if path not in s.gates]:
            notes.append(
                f"{'/'.join(path)} is not in {', '.join(without)}, "
                "so no cells from there were counted as that type"
            )

    def flags(table: Table, path: GatePath) -> np.ndarray:
        if path in table.gates:
            return table.gates[path].astype(np.bool_)
        return np.zeros(len(table), dtype=np.bool_)

    merged = Sample(
        name=name,
        channels={c: np.concatenate([s.channels[c] for s in samples]) for c in channels},
        gates={p: np.concatenate([flags(s, p) for s in samples]) for p in gates},
        labels={m: np.concatenate([s.labels[m] for s in samples]) for m in labels},
        unchecked={c for s in samples for c in s.unchecked if c in channels},
        runs={c: samples[0].runs[c] for c in channels if c in samples[0].runs},
        guesses={path for s in samples for path in s.guesses},
        group=samples[0].group,
        annotation=samples[0].annotation,
        microns=samples[0].microns,
    )
    # A cell in two overlapping samples counts once, with the cell types it has in either. Cells
    # that look alike within one sample are different cells.
    rows = pd.DataFrame({f"c{i}": merged.channels[c] for i, c in enumerate(channels)})
    columns = list(rows)
    rows["sample"] = np.repeat(np.arange(len(samples)), [len(s) for s in samples])
    rows["turn"] = rows.groupby([*columns, "sample"], sort=False, dropna=False).cumcount()
    cell = rows.groupby([*columns, "turn"], sort=False, dropna=False).ngroup().to_numpy()
    apart = np.zeros(len(merged), dtype=np.bool_)
    for channel in lost_channels:
        # Cells that disagree about anything measured in both samples are different cells.
        blank = [np.full(len(s), np.nan) for s in samples]
        found = np.concatenate(
            [s.channels.get(channel, b) for s, b in zip(samples, blank, strict=True)]
        )
        known = np.isfinite(found)
        low, high = np.full(cell.max() + 1, np.inf), np.full(cell.max() + 1, -np.inf)
        np.minimum.at(low, cell[known], found[known])
        np.maximum.at(high, cell[known], found[known])
        apart |= (high > low)[cell]
    if apart.any():
        notes.append(
            f"{int(apart.sum()):,} cells match others except for channels that were left out, so "
            "they were kept as different cells"
        )
        cell = np.where(apart, cell.max() + 1 + np.arange(len(cell)), cell)
        cell = np.unique(cell, return_inverse=True)[1]
    first = np.unique(cell, return_index=True)[1]
    if repeated := len(merged) - len(first):
        notes.append(f"{repeated:,} cells were in more than one sample, and were counted once")
        for path, member in merged.gates.items():
            merged.gates[path] = np.bincount(cell, member)[cell] > 0
        unclear = {
            model: np.bincount(cell, given != given[first][cell])[cell] > 0
            for model, given in merged.labels.items()
        }
        for model, given in merged.labels.items():
            # Nor can they be in regions within those, however many there are in between.
            above = {
                used.name[0]
                for s in samples
                for used in s.origins.get(model, {})
                if used.kind == "label"
            }
            differs = np.any([unclear[m] for m in {model} | (above & unclear.keys())], axis=0)
            if differs.any():
                merged.labels[model] = np.where(differs, 0, given).astype(np.int32)
                notes.append(
                    f"{int(differs[first].sum()):,} of those cells were in different regions of "
                    f"{model} in each sample, so they now have none. Find the regions again"
                )
        merged = subset(merged, first, name)
    merged.made_from = [i for s in samples for i in s.made_from or [s.id]]
    carry_over(merged, *(before_rows_change(s) for s in samples))
    return merged, notes
