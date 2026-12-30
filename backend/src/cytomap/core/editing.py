"""Change the cell types and rows of samples."""

import numpy as np

from cytomap.core.sample import GatePath, Sample, Table


def rename_gate(sample: Sample, old: GatePath, new: GatePath) -> None:
    """Rename a cell type along with everything inside it."""
    if old == new or old not in sample.gates:
        return
    if new in sample.gates:
        raise ValueError(f"{sample.name} already has a cell type called {'/'.join(new)}")

    def moved(path: GatePath) -> GatePath:
        return new + path[len(old) :] if path[: len(old)] == old else path

    for table in (sample, *sample.neighbourhoods.values()):
        table.gates = {moved(path): values for path, values in table.gates.items()}
    sample.shapes = {moved(path): shape for path, shape in sample.shapes.items()}


def remove_gate(sample: Sample, gone: GatePath) -> None:
    """Remove a cell type along with everything inside it. The cells themselves are kept."""

    def kept(path: GatePath) -> bool:
        return path[: len(gone)] != gone

    for table in (sample, *sample.neighbourhoods.values()):
        table.gates = {path: values for path, values in table.gates.items() if kept(path)}
    sample.shapes = {path: shape for path, shape in sample.shapes.items() if kept(path)}


def subset(sample: Sample, rows: np.ndarray, name: str) -> Sample:
    """A new sample with only some of the cells."""
    return Sample(
        name=name,
        channels={k: v[rows] for k, v in sample.channels.items()},
        gates={k: v[rows] for k, v in sample.gates.items()},
        labels={k: v[rows] for k, v in sample.labels.items()},
        shapes=dict(sample.shapes),
        group=sample.group,
        annotation=sample.annotation,
    )


def merge(samples: list[Sample], name: str) -> tuple[Sample, list[str]]:
    """Put the cells of several samples together. Also returns the channels that were left out."""
    shared = [c for c in samples[0].channels if all(c in s.channels for s in samples)]
    dropped = sorted({c for s in samples for c in s.channels} - set(shared))
    gates = list(dict.fromkeys(path for s in samples for path in s.gates))
    labels = [m for m in samples[0].labels if all(m in s.labels for s in samples)]

    def flags(table: Table, path: GatePath) -> np.ndarray:
        if path in table.gates:
            return table.gates[path].astype(np.bool_)
        return np.zeros(len(table), dtype=np.bool_)

    merged = Sample(
        name=name,
        channels={c: np.concatenate([s.channels[c] for s in samples]) for c in shared},
        gates={p: np.concatenate([flags(s, p) for s in samples]) for p in gates},
        labels={m: np.concatenate([s.labels[m] for s in samples]) for m in labels},
        group=samples[0].group,
        annotation=samples[0].annotation,
    )
    # A cell exported from two overlapping samples should count once.
    everything = np.column_stack([*merged.channels.values(), *merged.gates.values()])
    first = np.sort(np.unique(everything, axis=0, return_index=True)[1])
    return (merged if len(first) == len(merged) else subset(merged, first, name)), dropped
