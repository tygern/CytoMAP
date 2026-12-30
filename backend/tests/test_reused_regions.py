"""Regions are only reused where they mean the same, and bands describe what they are drawn with."""

from typing import Any

import numpy as np
import pytest
from test_out_of_date import App, T, tissue

from cytomap.analyses import spatial
from cytomap.core.sample import Sample
from cytomap.core.surfaces import alpha_shape, inside


def test_every_face_of_a_cube_counts_as_inside() -> None:
    corners = np.array([[x, y, z] for x in (0, 10) for y in (0, 10) for z in (0, 10)], dtype=float)
    middles = np.array([[5, 5, 0], [5, 5, 10], [5, 0, 5], [5, 10, 5], [0, 5, 5], [10, 5, 5]])
    shape = alpha_shape(corners, 20, axes=("X", "Y", "Z"))
    assert inside(shape, middles.astype(float)).all()
    assert not inside(shape, middles + (middles - 5) * 0.01).any()


def test_regions_from_areas_are_not_used_on_volumes() -> None:
    thin, thick = tissue("Thin"), tissue("Thick", depth=20)
    app = App(thin, thick)
    app.ok("neighbourhoods.neighbourhoods", radius=50)
    settings: dict[str, Any] = {"cell_types": [T], "number": "Choose myself", "n_clusters": 2}
    settings |= {"algorithm": "k-means", "samples": [0]}
    app.ok("neighbourhoods.cluster", name="D", counts="Density", **settings)
    job = app.run("neighbourhoods.apply_model", model="D", samples=[1])
    assert "areas" in job["message"]
    app.ok("neighbourhoods.cluster", name="C", counts="Composition", **settings)
    app.ok("neighbourhoods.apply_model", model="C", samples=[1])
    app.project.models["C"].outdated = "it is old"
    assert "it is old" in app.run("neighbourhoods.apply_model", model="C", samples=[1])["message"]


def test_regions_are_numbered_by_known_values_only() -> None:
    m = np.repeat([1.0, 10], 5)
    d = np.array([0.5, 0.5, 0.5, 1, 1, 0, 0, 0, 1, 1])
    cells = {"X": np.arange(10.0), "Y": np.zeros(10), "Z": np.zeros(10), "M": m, "D": d}
    app = App(Sample(name="S", channels=cells))
    app.ok(
        "neighbourhoods.cluster",
        samples=[0],
        data="cells",
        channels=[{"name": "M"}, {"name": "D"}],
        intensities="Sum",
        algorithm="k-means",
        number="Choose myself",
        n_clusters=2,
        order_by="An equation",
        order_equation="[M]/[D]>1",
    )
    # 3 of 5 above in the first group, and both of the 2 that are known in the second.
    np.testing.assert_array_equal(app.project.samples[0].labels["Regions"], m // 10 + 1)


def test_blank_windows_of_matlab_scans_can_be_clustered() -> None:
    cells = {"X": np.array([0.0, 1, 2, 50]), "Y": np.zeros(4), "Z": np.zeros(4)}
    app = App(Sample(name="S", channels=cells | {"M": np.array([2, np.nan, 6, np.nan])}))
    app.ok(
        "neighbourhoods.neighbourhoods",
        radius=5,
        method="Centred on cells",
        calculation="MATLAB slow",
    )
    app.ok(
        "neighbourhoods.cluster",
        data="cell",
        channels=[{"name": "M"}],
        algorithm="k-means",
        number="Choose myself",
        n_clusters=1,
    )


def test_no_group_band_if_a_sample_lacks_one(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(spatial, "MOST_RANDOM", 500)
    app = App(tissue("Few", n=600), tissue("Many", n=3000))
    done = app.ok("spatial.ripley", cell_types=[T], start=5, stop=20, steps=2)
    assert not any("random" in t.get("name", "") for f in done["figures"] for t in f["data"])
    assert any("not every sample" in note for note in done["notes"])


def test_changed_regions_are_not_mistaken_for_the_earlier_ones() -> None:
    app = App(tissue())
    app.ok("neighbourhoods.neighbourhoods", radius=50)
    app.ok(
        "neighbourhoods.cluster",
        cell_types=[T],
        algorithm="k-means",
        number="Choose myself",
        n_clusters=2,
    )
    group = {"name": "Low", "regions": "1", "colour": "#000000"}
    options = {"model": "Regions", "groups": [group]}
    job = app.run(
        "neighbourhoods.cell_types_from_clusters", names=["B", "A"], samples=None, **options
    )
    assert "have changed" in job["message"]
    seen = app.project.models["Regions"].names
    app.ok("neighbourhoods.cell_types_from_clusters", names=seen, samples=None, **options)
