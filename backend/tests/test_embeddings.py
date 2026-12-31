"""Placing rows on a map, where rows that are alike are close together."""

from typing import Any

import numpy as np
import pytest
from helpers import BLOBS, TRUTH, App, cells, mixed_tissue, named, run
from scipy import stats

from cytomap.core import embedding
from cytomap.core.density import density_rank
from cytomap.core.neighbourhoods import raster_scan
from cytomap.core.progress import silent
from cytomap.core.sample import Sample


def separation(placed: np.ndarray) -> float:
    """How far apart the groups are, relative to their own size."""
    middles = np.array([placed[i == TRUTH].mean(axis=0) for i in range(3)])
    within = max(placed[i == TRUTH].std(axis=0).max() for i in range(3))
    return float(np.linalg.norm(middles - np.roll(middles, 1, axis=0), axis=1).min() / within)


def test_embeddings_keep_groups_apart() -> None:
    placed = {
        "pca": embedding.pca(BLOBS)[0][:, :2],
        "tsne": embedding.tsne(BLOBS, 30, 4, "euclidean", False, 0),
        "umap": embedding.umap(BLOBS, 15, 0.3, "euclidean", 0),
        "phate": embedding.phate(BLOBS, 5, 40, 20, 0),
        "tscan": embedding.tscan(BLOBS, 3, 0)[0],
    }
    assert {name: separation(p) > 2 for name, p in placed.items()} == dict.fromkeys(placed, True)


random = np.random.default_rng(1)


def test_phate_with_landmarks() -> None:
    line = np.linspace(0, 1, 3000)[:, None] * [1, 2, 3] + random.normal(0, 0.005, (3000, 3))
    placed = embedding.phate(line, 5, 40, None, 0)
    few = placed[::30]
    apart = np.linalg.norm(few[:, None] - few[None], axis=2) + np.diag(np.full(100, np.inf))
    steps = np.abs(apart.argmin(axis=1) - np.arange(100))
    assert np.quantile(steps, 0.9) <= 2


@pytest.mark.parametrize("hessian", [False, True])
def test_lle(hessian: bool) -> None:
    sheet = random.uniform(0, 1, (400, 2))
    bent = np.column_stack([np.cos(2 * sheet[:, 0]), np.sin(2 * sheet[:, 0]), sheet[:, 1]])
    placed = embedding.lle(bent, 12, hessian, 0)
    fitted = np.linalg.lstsq(np.column_stack([placed, np.ones(400)]), sheet, rcond=None)[0]
    left_over = sheet - np.column_stack([placed, np.ones(400)]) @ fitted
    assert left_over.std() < 0.15


def test_hessian_works_with_repeated_rows_and_many_rows() -> None:
    random = np.random.default_rng(0)
    flat = random.uniform(-1, 1, (3000, 2))
    sheet = np.column_stack([flat, flat[:, 0] ** 2, flat @ [1, 1]]).round(1)
    assert len(np.unique(sheet, axis=0)) < 2000
    placed = embedding.lle(sheet, 15, True, 0)
    # The sheet should be flattened: its own two directions explain the result.
    fit = np.linalg.lstsq(np.c_[flat, np.ones(3000)], placed, rcond=None)[0]
    left = placed - np.c_[flat, np.ones(3000)] @ fit
    assert (left.var(axis=0) / placed.var(axis=0) < 0.2).all()
    with pytest.raises(ValueError, match="at least 7"):
        embedding.lle(sheet[:5], 15, True, 0)


@pytest.mark.parametrize("n", [8, 12, 20])
def test_phate_keeps_groups_apart_in_tiny_data(n: int) -> None:
    group = np.arange(n) >= n // 2
    rows = np.random.default_rng(0).normal(size=(n, 3)) + 9 * group[:, None]
    placed = embedding.phate(rows, 15, 40, None, 0)[:, 0]
    gap = abs(placed[group].mean() - placed[~group].mean())
    assert gap > 5 * max(placed[group].std(), placed[~group].std())


def test_embeddings_replace_channels_and_counts() -> None:
    sample = mixed_tissue()
    options = {
        "data": "cells",
        "channels": named("CD3", "Size", "Distance"),
        "method": "Principal components",
        "name": "PC",
    }
    run("embeddings.reduce", [sample], **options)
    sample.neighbourhoods["raster"] = raster_scan(sample, 30, silent)
    table = sample.neighbourhoods["raster"]
    assert "PC 1" in table.channels
    options["channels"] = named("Size", "Distance")
    run("embeddings.reduce", [sample], **options)
    assert "PC 1" not in table.channels


@pytest.mark.parametrize(
    "more",
    [
        {"method": "TSCAN", "shape": "tied"},
        {"method": "PHATE", "compare": "Square root", "limit": 200},
        {"method": "Hessian locally linear embedding"},
    ],
)
def test_embedding_choices(more: dict[str, Any]) -> None:
    given = {"data": "cells", "channels": named("CD3", "Size", "Distance"), **more}
    sample = mixed_tissue()
    run("embeddings.reduce", [sample], **given)
    placed = sample.channels[f"{more['method']} 1"]
    assert np.nanstd(placed) > 0


def test_one_distant_point_does_not_flatten_the_density_colours() -> None:
    points = np.random.default_rng(0).normal(size=(5000, 2))
    alone = density_rank(points)
    far = density_rank(np.vstack([points, [1e6, 1e6]]))[:-1]
    assert stats.spearmanr(alone, far)[0] > 0.98
    middle = np.hypot(*points.T) < 0.3
    assert far[middle].mean() > 85


def embedded() -> tuple[App, Sample, dict[str, Any]]:
    random = np.random.default_rng(0)
    x, y, a, b = random.random((4, 150)) * 40
    sample = cells(X=x, Y=y, A=a, B=b)
    app = App(sample)
    app.ok("neighbourhoods.neighbourhoods", radius=10)
    app.ok("neighbourhoods.neighbourhoods", radius=10, method="Centred on cells")
    return app, sample, {"channels": named("A", "B"), "method": "Principal components", "name": "P"}


@pytest.mark.parametrize(
    ("first", "second", "clash"),
    [
        ("cells", "raster", "channel of the cells"),
        ("raster", "cells", "neighbourhoods"),
        ("raster", "cell", "neighbourhoods"),
    ],
)
def test_embeddings_do_not_share_a_name(first: str, second: str, clash: str) -> None:
    app, sample, options = embedded()
    app.ok("embeddings.reduce", data=first, **options)
    kept = sample.table(first).channels["P 1"].copy()  # type: ignore[arg-type]
    refused = app.run("embeddings.reduce", data=second, **options)
    assert refused["status"] == "failed"
    assert "P 1" in refused["message"] and clash in refused["message"]
    np.testing.assert_array_equal(sample.table(first).channels["P 1"], kept)  # type: ignore[arg-type]
    app.ok("embeddings.reduce", data=first, **options)  # The same analysis can run again.


@pytest.mark.parametrize("data", ["cells", "raster"])
def test_embeddings_check_both_names_before_saving_either(data: Any) -> None:
    app, sample, options = embedded()
    sample.neighbourhoods["cell"].labels["P 2"] = np.ones(150, dtype=np.int32)
    refused = app.run("embeddings.reduce", data=data, **options)
    assert refused["status"] == "failed" and "P 2 for regions" in refused["message"]
    assert "P 1" not in sample.table(data).channels
