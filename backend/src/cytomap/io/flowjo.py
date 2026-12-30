"""Import FlowJo workspaces (.wsp) and the .fcs files beside them."""

from pathlib import Path

import flowkit as fk
import numpy as np

from cytomap.core.sample import Sample


def load_workspace(path: Path) -> list[Sample]:
    """Load every sample in the workspace whose .fcs file is in the same folder."""
    # CytoMAP's own sample files report data offsets that are off by one.
    fcs = [
        fk.Sample(file, ignore_offset_error=True, use_flowjo_labels=True)
        for file in sorted(path.parent.glob("*.fcs"))
    ]
    workspace = fk.Workspace(path, fcs_samples=fcs)
    by_id = {sample.id: sample for sample in fcs}
    loaded = set(workspace.get_sample_ids(loaded_only=True))
    if not loaded:
        raise ValueError(f"No .fcs files matching {path.name} were found in {path.parent}")
    return [_load_sample(workspace, by_id[sample_id]) for sample_id in by_id if sample_id in loaded]


def _load_sample(workspace: fk.Workspace, fcs: fk.Sample) -> Sample:
    workspace.analyze_samples(sample_id=fcs.id, use_mp=False)
    events = fcs.get_events(source="raw")
    gates = {
        (*path[1:], name): np.asarray(
            workspace.get_gate_membership(fcs.id, name, gate_path=path), dtype=np.bool_
        )
        for name, path in workspace.get_gate_ids(fcs.id)
    }
    return Sample(
        name=Path(fcs.id).stem,
        channels=dict(zip(_labels(fcs), events.T, strict=True)),
        gates=gates,
    )


def _labels(fcs: fk.Sample) -> list[str]:
    """Prefer the descriptive marker name, falling back to the parameter name."""
    labels = [
        marker or parameter
        for marker, parameter in zip(fcs.pns_labels, fcs.pnn_labels, strict=True)
    ]
    return [
        f"{label} ({parameter})" if labels.count(label) > 1 else label
        for label, parameter in zip(labels, fcs.pnn_labels, strict=True)
    ]
