"""Whether cells gather, spread out or attract each other, compared with chance."""

from typing import Any

import numpy as np
import pytest
from helpers import App, B, T, overlapping_tissue, run_titled, tissue

from cytomap.analyses import spatial
from cytomap.core.sample import Sample
from cytomap.project import Project


def test_mixed_samples_do_not_look_like_attraction() -> None:
    app = App(tissue("A", 3000, 0.9), tissue("BB", 3000, 0.1))
    pooled = {"handling": "All samples together", "cell_types": [T, B]}
    for row in app.ok("spatial.nearest_neighbours", **pooled)["tables"][0]["rows"]:
        assert np.abs(row[1:]).max() < 0.06


def test_rare_cells_are_not_biased_against_each_other() -> None:
    found = []
    for seed in range(150):
        random = np.random.default_rng(seed)
        few = np.arange(200) < 5
        channels = {a: random.uniform(0, 100, 200) for a in "XY"} | {"Z": np.zeros(200)}
        app = App(Sample(name="S", channels=channels, gates={("T",): few, ("B",): ~few}))
        result = app.ok("spatial.nearest_neighbours", cell_types=[T, B])
        assert "fewer than 20 T" in result["notes"][0]
        found.append(result["tables"][0]["rows"][0][1])
    assert np.mean(found) == pytest.approx(0, abs=0.2)


def test_one_rare_cell_is_not_attracted_to_itself() -> None:
    sample = overlapping_tissue(2000)
    sample.gates = {("Rare",): np.arange(2000) < 40, ("Rest",): np.arange(2000) >= 40}
    result = run_titled(
        Project([sample]),
        "Nearest neighbours",
        cell_types=[{"path": ["Rare"]}, {"path": ["Rest"]}],
        include_itself=True,
        scale="Fold change - 1",
    )
    fold = next(t for t in result.tables if t.title.endswith("fold"))
    assert abs(fold.rows[0][1]) < 0.25


@pytest.mark.parametrize("n", [10, 200])
def test_dispersion_is_one_for_random_cells(n: int) -> None:
    scores = []
    for seed in range(40):
        random = np.random.default_rng(seed)
        channels = {a: random.uniform(0, 1000, 3000) for a in "XY"} | {"Z": np.zeros(3000)}
        gate = {("T",): np.arange(3000) < n}
        app = App(Sample(name="S", channels=channels, gates=gate))
        scores.append(app.ok("spatial.dispersion", cell_types=[T])["tables"][0]["rows"][0][4])
    assert np.mean(scores) == pytest.approx(1, abs=0.06)


def test_random_cells_are_blank_elsewhere_and_clear_neighbourhoods() -> None:
    app = App(tissue())
    s = app.project.samples[0]
    app.ok("spatial.distances", cell_types=[T])
    app.ok("neighbourhoods.neighbourhoods", radius=40)
    result = app.ok("spatial.random_cells", name="Made", number=500)
    assert "cleared" in result["notes"][0] and not s.neighbourhoods
    assert np.isnan(s.channels["Distance to T"][s.gates[("Made",)]]).all()


def test_ripley_compares_with_the_tissue_itself() -> None:
    # Cells fill only a ring, so even random ones look clustered next to an even spread.
    random = np.random.default_rng(0)
    xy = random.uniform(-500, 500, (20_000, 2))
    away = np.linalg.norm(xy, axis=1)
    xy = xy[(away > 350) & (away < 500)]
    n = len(xy)
    channels = {"X": xy[:, 0], "Y": xy[:, 1], "Z": np.zeros(n)}
    app = App(Sample(name="S", channels=channels, gates={("T",): random.random(n) < 0.2}))
    rows = app.ok("spatial.ripley", cell_types=[T], stop=200, steps=8)["tables"][0]["rows"]
    assert rows[-1][5] > 1.05 * rows[-1][3]
    assert all(low * 0.93 < value < high * 1.07 for *_, value, low, high in rows[2:])


def ripley(sample: Sample, **options: Any) -> Any:
    given = {"start": 5, "stop": 20, "steps": 3, "cell_types": [{"path": ["T"]}]} | options
    return run_titled(Project([sample]), "Ripley's clustering", **given)


def test_random_selections_come_from_the_same_rectangle() -> None:
    sample = overlapping_tissue(1000)
    # Everything is this type inside its rectangle, so every selection there is the same.
    result = ripley(sample, window="Rectangle around each cell type")
    for row in result.tables[0].rows:
        assert row[6] == pytest.approx(row[5]) and row[7] == pytest.approx(row[5])


def test_each_type_has_its_own_band_and_averages_are_compared_with_averages() -> None:
    samples = [overlapping_tissue(1000, name="A"), overlapping_tissue(1000, seed=1, name="B")]
    kinds = [{"path": ["T"]}, {"path": ["B"]}]
    given = {"start": 5, "stop": 20, "steps": 3, "cell_types": kinds}
    result = run_titled(Project(samples), "Ripley's clustering", **given)
    bands = [t for t in result.figures[0]["data"] if "at random" in t.get("name", "")]
    assert [t["name"] for t in bands] == ["B, chosen at random", "T, chosen at random"]
    rows = [r for r in result.tables[0].rows if r[2] == "T" and r[3] == 5]
    highest = np.mean([r[7] for r in rows])
    assert np.asarray(bands[1]["y"])[0] <= highest


def test_no_band_is_drawn_from_fewer_cells(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("cytomap.analyses.spatial.MOST_RANDOM", 50)
    result = ripley(overlapping_tissue())
    assert any("no random band for T in S" in note for note in result.notes)
    assert all(not np.isfinite(row[6]) for row in result.tables[0].rows)


def test_selecting_every_cell_gives_the_same_curve() -> None:
    sample = overlapping_tissue()
    sample.gates[("T",)][:] = True
    for row in ripley(sample).tables[0].rows:
        assert row[5] == row[6] == row[7]


def test_no_group_band_if_a_sample_lacks_one(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(spatial, "MOST_RANDOM", 500)
    app = App(tissue("Few", n=600), tissue("Many", n=3000))
    done = app.ok("spatial.ripley", cell_types=[T], start=5, stop=20, steps=2)
    assert not any("random" in t.get("name", "") for f in done["figures"] for t in f["data"])
    assert any("not every sample" in note for note in done["notes"])
