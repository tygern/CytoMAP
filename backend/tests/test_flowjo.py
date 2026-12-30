"""Compare imported gates with the counts FlowJo itself saved in the workspace."""

import shutil
from pathlib import Path
from xml.etree import ElementTree

import flowkit as fk
import numpy as np
import pytest

from cytomap.io.flowjo import load_workspace

DATA = Path(__file__).parents[2] / "legacy/Tests/test_data/3D/wsp"
WSP = DATA / "20190617_Settings2_LN1_9.wsp"
FCS = sorted(DATA.glob("*.fcs"))


def saved_gates(fcs_name: str) -> dict[tuple[str, ...], tuple[int, bool]]:
    """Map gate path to (count, whether it or an ancestor is a polygon)."""
    found = {}

    def visit(node: ElementTree.Element, path: tuple[str, ...], polygon: bool) -> None:
        for population in node.findall("Subpopulations/Population"):
            gate = population.find("Gate")
            assert gate is not None
            is_polygon = polygon or gate[0].tag.endswith("PolygonGate")
            child = (*path, population.attrib["name"])
            found[child] = (int(population.attrib["count"]), is_polygon)
            visit(population, child, is_polygon)

    for node in ElementTree.parse(WSP).iter("SampleNode"):
        if node.get("name") == fcs_name:
            visit(node, (), False)
    return found


def test_all_sample_files_present() -> None:
    assert len(FCS) == 9


@pytest.mark.parametrize("fcs", FCS, ids=lambda p: p.stem)
def test_gate_counts_match_flowjo(fcs: Path, tmp_path: Path) -> None:
    shutil.copy(WSP, tmp_path)
    (tmp_path / fcs.name).symlink_to(fcs)
    [sample], notes = load_workspace(tmp_path / WSP.name)
    assert len(notes) == 1 and notes[0].count(".fcs") >= 8  # The others are missing.

    expected = saved_gates(fcs.name)
    assert len(expected) == 22
    assert sample.gates.keys() == expected.keys()
    for path, (count, polygon) in expected.items():
        # FlowJo and FlowKit disagree slightly on polygon edges.
        tolerance = max(5, 0.02 * count) if polygon else 1
        assert abs(int(sample.gates[path].sum()) - count) <= tolerance, path


def test_missing_fcs_files_is_an_error(tmp_path: Path) -> None:
    shutil.copy(WSP, tmp_path)
    with pytest.raises(ValueError, match="No .fcs files"):
        load_workspace(tmp_path / WSP.name)


SPILL = np.array([[1, 0.2], [0.05, 1]])


def edited(folder: Path, fcs: Path, sample_extra: str, groups: str = "") -> Path:
    """The workspace with more details for one of its samples."""
    text = WSP.read_text(encoding="utf-8")
    start = text.index("<Sample>", text.rindex("<SampleList>", 0, text.index(f"/{fcs.name}")))
    while f"/{fcs.name}" not in text[start : text.index("</Sample>", start)]:
        start = text.index("<Sample>", start + 1)
    at = text.index("<Transformations>", start)
    text = text[:at] + sample_extra + text[at:]
    text = text.replace("</Groups>", f"{groups}</Groups>", 1)
    (folder / WSP.name).write_text(text, encoding="utf-8")
    return folder / WSP.name


def matrix(names: list[str]) -> str:
    listed = "".join(f'<data-type:parameter data-type:name="{n}"/>' for n in names)
    rows = "".join(
        f'<transforms:spillover data-type:parameter="{row}">'
        + "".join(
            f'<transforms:coefficient data-type:parameter="{n}" transforms:value="{v}"/>'
            for n, v in zip(names, values, strict=True)
        )
        + "</transforms:spillover>"
        for row, values in zip(names, SPILL, strict=True)
    )
    return (
        '<transforms:spilloverMatrix name="M" prefix="Comp-" suffix="">'
        f"<data-type:parameters>{listed}</data-type:parameters>{rows}"
        "</transforms:spilloverMatrix>"
    )


def test_compensation_derived_parameters_groups_and_folders(tmp_path: Path) -> None:
    fcs = FCS[0]
    before = fk.Sample(fcs, ignore_offset_error=True, use_flowjo_labels=True)
    fluorescent = [before.pnn_labels[i] for i in before.fluoro_indices][:2]
    raw = np.column_stack([before.get_channel_events(n, "raw") for n in fluorescent])
    formula = f"&lt;Param name=&quot;Comp-{fluorescent[0]}&quot;/&gt; / 2 + log(100)"
    derived = (
        f'<DerivedParameters><DerivedParameter name="Half" formula="{formula}"/>'
        '<DerivedParameter name="Odd" formula="magic(3)"/></DerivedParameters>'
    )
    groups = "".join(
        f'<GroupNode name="{name}"><Group name="{name}"><SampleRefs>'
        f'<SampleRef sampleID="{number}"/></SampleRefs></Group></GroupNode>'
        for number, name in enumerate(("Treated", "Control"), 1)
    )
    path = edited(tmp_path, fcs, matrix(fluorescent) + derived, groups)
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / fcs.with_suffix(".FCS").name).symlink_to(fcs)
    [sample], notes = load_workspace(path)

    # What was measured is what was really there, spread over the detectors by the matrix.
    labels = [
        before.pns_labels[i] or before.pnn_labels[i]
        for i in (before.pnn_labels.index(n) for n in fluorescent)
    ]
    real = np.column_stack([sample.channels[label] for label in labels])
    np.testing.assert_allclose(real @ SPILL, raw, atol=1e-3)
    assert np.abs(real - raw).max() > 1
    np.testing.assert_allclose(sample.channels["Half"], real[:, 0] / 2 + 2, atol=1e-3)
    text = " ".join(notes)
    assert "compensated" in text and "left out the derived parameter Odd" in text
    assert "No .fcs file was found" in text
