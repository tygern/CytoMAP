"""Import FlowJo workspaces (.wsp) and the .fcs files that they describe."""

import filecmp
import os
import re
import warnings as python_warnings
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import url2pathname

import flowkit as fk
import numpy as np
from lxml import etree

from cytomap.core.equations import evaluate
from cytomap.core.sample import AXES, Sample, guess_position

DEPTH = 4
"""How many folders deep to look for .fcs files."""
ORDINARY_GROUPS = ("All Samples", "Compensation")
UNGROUPED = "in no group"


@dataclass
class _Entry:
    """What the workspace says about one sample, beyond what FlowKit reads."""

    file_name: str = ""
    stored_at: Path | None = None
    groups: list[str] = field(default_factory=list)
    prefix: str = ""
    suffix: str = ""
    derived: list[tuple[str, str]] = field(default_factory=list)
    """Names and formulas."""


def load_workspace(path: Path) -> tuple[list[Sample], list[str]]:
    """Every sample whose .fcs file can be found, and anything the user should know."""
    notes: list[str] = []
    entries, group_names = _read_entries(path, notes)
    fcs = _find_files(path, entries, notes)
    with python_warnings.catch_warnings():
        # Samples that were not found are reported below.
        python_warnings.simplefilter("ignore")
        try:
            workspace = fk.Workspace(path, fcs_samples=fcs)
        except (NotImplementedError, ValueError, KeyError, AttributeError) as error:
            raise ValueError(f"{path.name} could not be read: {error}") from error
    loaded = set(workspace.get_sample_ids(loaded_only=True))
    if not loaded:
        raise ValueError(f"No .fcs files matching {path.name} were found in {path.parent}")
    if missing := [name for name in entries if name not in loaded]:
        notes.append(
            f"No .fcs file was found for {', '.join(missing)}. "
            f"Put the files beside {path.name} and import it again to include them"
        )
    samples = []
    numbers = {name: number for number, name in enumerate(group_names, 1)}
    for data in fcs:
        if data.id not in loaded:
            continue
        entry = entries.get(data.id, _Entry())
        sample = _load_sample(workspace, data, entry, notes)
        if group_names:
            chosen = entry.groups[0] if entry.groups else UNGROUPED
            sample.group = numbers.setdefault(chosen, len(group_names) + 1)
            if len(entry.groups) > 1:
                notes.append(
                    f"{sample.name} is in several groups, {', '.join(entry.groups)}. "
                    f"It was put in {chosen}"
                )
        samples.append(sample)
    if len(numbers) > 1:
        listed = ", ".join(f"{number} is {name}" for name, number in numbers.items())
        notes.append(f"Sample groups were numbered: {listed}")
    return samples, list(dict.fromkeys(notes))


def _read_entries(path: Path, notes: list[str]) -> tuple[dict[str, _Entry], list[str]]:
    try:
        root = etree.parse(path, etree.XMLParser(resolve_entities=False, huge_tree=True)).getroot()
    except etree.XMLSyntaxError as error:
        raise ValueError(f"{path.name} is damaged or is not a FlowJo workspace") from error
    entries: dict[str, _Entry] = {}
    by_number: dict[str, _Entry] = {}
    repeated: list[str] = []
    for sample in root.iterfind("SampleList/Sample"):
        node = sample.find("SampleNode")
        if node is None:
            continue
        entry = _Entry()
        data = sample.find("DataSet")
        if data is not None and data.get("uri"):
            stored = Path(url2pathname(urlparse(data.get("uri")).path))
            entry.file_name, entry.stored_at = stored.name, path.parent / stored
        for matrix in sample.iterfind("{*}spilloverMatrix"):
            entry.prefix, entry.suffix = matrix.get("prefix", ""), matrix.get("suffix", "")
        for made in sample.iter("DerivedParameter"):
            entry.derived.append((made.get("name", "Derived"), made.get("formula", "")))
        name = node.get("name", "")
        if name in entries:
            repeated.append(name)
        entries[name] = entry
        by_number[node.get("sampleID", "")] = entry
    groups = []
    for group in root.iterfind("Groups/GroupNode"):
        name = group.get("name", "")
        inside = [by_number.get(ref.get("sampleID", "")) for ref in group.iter("SampleRef")]
        found = [entry for entry in inside if entry]
        if name in ORDINARY_GROUPS or not found:
            continue
        groups.append(name)
        for entry in found:
            if name not in entry.groups:
                entry.groups.append(name)
    if repeated:
        notes.append(
            f"{path.name} has several samples called {', '.join(dict.fromkeys(repeated))}. Only "
            "the last was imported. Give them different names in FlowJo to include the others"
        )
    return entries, [
        name for name in groups if any(e.groups[:1] == [name] for e in entries.values())
    ]


def _find_files(path: Path, entries: dict[str, _Entry], notes: list[str]) -> list[fk.Sample]:
    """The file that each sample refers to, or else one with the same name nearby."""
    found: dict[str, fk.Sample] = {}
    nearby: dict[str, list[Path]] = {}
    beside = sorted(p for p in path.parent.iterdir() if p.suffix.lower() == ".fcs")
    for file in [*beside, *_deeper(path.parent)]:
        nearby.setdefault(file.name.lower(), []).append(file)
    named: set[str] = set()
    for name, entry in entries.items():
        names = dict.fromkeys(n.lower() for n in (entry.file_name, name) if n)
        named.update(names)
        alike = [file for n in names for file in nearby.get(n, [])]
        exact = entry.stored_at if entry.stored_at and entry.stored_at.is_file() else None
        if moved := _moved(path.parent, entry):
            alike.insert(0, moved)
        if exact is None and not alike:
            continue
        file = exact or alike[0]
        others = [other for other in dict.fromkeys(alike) if not _same_contents(file, other)]
        if others:
            if exact is None:
                raise ValueError(
                    f"{name} could be any of these files, which are different: "
                    f"{', '.join(str(f.relative_to(path.parent)) for f in (file, *others))}. "
                    f"Keep only the right one near {path.name}"
                )
            notes.append(
                f"{name}: used {exact}, which {path.name} refers to, and not "
                f"{', '.join(str(f.relative_to(path.parent)) for f in others)}, which is different"
            )
        if data := _read_fcs(file, name, notes):
            found[name] = data
    if len(found) < len(entries):
        # A file that has been renamed still says what it was called.
        renamed: dict[str, list[tuple[Path, fk.Sample]]] = {}
        for file in beside:
            if file.name.lower() not in named and (data := _read_fcs(file, None, [])):
                renamed.setdefault(data.id, []).append((file, data))
        for name, choices in renamed.items():
            if name not in entries or name in found:
                continue
            file, data = choices[0]
            if not all(_same_contents(file, other) for other, _ in choices):
                raise ValueError(
                    f"{name} could be any of these files, which are different: "
                    f"{', '.join(f.name for f, _ in choices)}. Keep only the right one"
                )
            notes.append(f"{name}: used {file.name}, which says that it was once called that")
            found[name] = data
    return list(found.values())


def _moved(folder: Path, entry: _Entry) -> Path | None:
    """The same place within a folder that has moved, which could be some other study's."""
    if entry.stored_at is None:
        return None
    parts = [part for part in entry.stored_at.parts if part not in (entry.stored_at.anchor, "..")]
    for start in range(len(parts) - 1):
        if (file := folder.joinpath(*parts[start:])).is_file():
            return file
    return None


def _same_contents(one: Path, other: Path) -> bool:
    try:
        return one.samefile(other) or filecmp.cmp(one, other, shallow=False)
    except OSError:
        return False


def _read_fcs(file: Path, name: str | None, notes: list[str]) -> fk.Sample | None:
    try:
        # CytoMAP's own sample files report data offsets that are off by one.
        return fk.Sample(file, sample_id=name, ignore_offset_error=True, use_flowjo_labels=True)
    except Exception as error:  # FlowKit raises many kinds for damaged files.
        notes.append(f"{file.name} could not be read: {error}")
        return None


def _deeper(folder: Path) -> Iterator[Path]:
    for place, inner, files in os.walk(folder):
        depth = len(Path(place).relative_to(folder).parts)
        inner[:] = sorted(n for n in inner if not n.startswith(".")) if depth < DEPTH else []
        if depth:
            yield from (Path(place, f) for f in sorted(files) if f.lower().endswith(".fcs"))


def _load_sample(
    workspace: fk.Workspace, fcs: fk.Sample, entry: _Entry, notes: list[str]
) -> Sample:
    name = Path(fcs.id).stem
    events = np.array(fcs.get_events(source="raw"), dtype=np.float64)
    raw = {label: events[:, i] for i, label in enumerate(fcs.pnn_labels)}
    columns = dict(raw)
    matrix = workspace.get_comp_matrix(fcs.id)
    if matrix is not None:
        try:
            compensated = np.asarray(matrix.apply(fcs), dtype=np.float64)
        except Exception as error:  # FlowKit raises its own kinds.
            notes.append(f"{name}: compensation could not be applied, so values are raw ({error})")
        else:
            for label in matrix.detectors:
                at = fcs.pnn_labels.index(label)
                columns[label] = compensated[:, at]
                raw[f"{entry.prefix}{label}{entry.suffix}"] = compensated[:, at]
            notes.append("Channels were compensated using the matrices in the FlowJo workspace")

    channels = _with_positions(
        dict(zip(_labels(fcs), (columns[label] for label in fcs.pnn_labels), strict=True))
    )
    for title, formula in entry.derived:
        try:
            values = _derived(formula, raw, len(events))
        except ValueError as error:
            notes.append(f"{name}: left out the derived parameter {title}. {error}")
            continue
        raw[title] = values
        channels[title if title not in channels else f"{title} (derived)"] = values

    gates = {}
    try:
        workspace.analyze_samples(sample_id=fcs.id, use_mp=False)
    except Exception as error:  # FlowKit raises many kinds for gates that it does not support.
        notes.append(f"{name}: its cell types could not be worked out ({error})")
    else:
        for gate, path in workspace.get_gate_ids(fcs.id):
            member = workspace.get_gate_membership(fcs.id, gate, gate_path=path)
            gates[(*path[1:], gate)] = np.asarray(member, dtype=np.bool_)
    return Sample(name=name, channels=channels, gates=gates)


def _derived(formula: str, columns: dict[str, np.ndarray], length: int) -> np.ndarray:
    """FlowJo writes parameters inside formulas as ``<Param name="CD3"/>``."""
    text = re.sub(r"<Param\s+name\s*=\s*[\"'](.*?)[\"']\s*/?>(?:</Param>)?", r"[\1]", formula)
    used = {name for name in re.findall(r"\[(.*?)\]", text) if name not in columns}
    if used:
        raise ValueError(f"It uses {', '.join(sorted(used))}, which the .fcs file does not have")
    if not text.strip():
        raise ValueError("It has no formula")
    try:
        # FlowJo's log and ln are base 10 and natural, and CytoMAP's log is natural.
        text = re.sub(r"\blog\s*\(", "log10(", text)
        return evaluate(re.sub(r"\bln\s*\(", "log(", text), columns, length)
    except ValueError:
        raise ValueError(f"CytoMAP cannot work out {formula!r}") from None


def _with_positions(channels: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Rename the position channels to X, Y and Z."""
    found = {axis: guess_position(channels, axis) for axis in AXES}
    if found["X"] is None or found["Y"] is None:
        raise ValueError("The .fcs files have no X and Y position channels")
    positions = {axis: channels[name] for axis, name in found.items() if name is not None}
    positions.setdefault("Z", np.zeros_like(positions["X"]))
    return positions | {k: v for k, v in channels.items() if k not in found.values()}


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
