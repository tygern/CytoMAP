"""Compare imported gates with the counts FlowJo itself saved in the workspace."""

import shutil
from pathlib import Path
from xml.etree import ElementTree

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
    [sample] = load_workspace(tmp_path / WSP.name)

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
