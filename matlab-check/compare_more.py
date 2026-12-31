"""Compare the rest with what reference_more.m saved from the original.

Run from backend/: uv run python ../matlab-check/compare_more.py DATA OUT IMAGE.ims
"""

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from compare import report, result
from scipy.spatial import procrustes
from sklearn.neighbors import NearestNeighbors

from cytomap.analyses import statistics
from cytomap.analyses.base import REGISTRY, Context
from cytomap.core import clustering, embedding, images, surfaces
from cytomap.core.neighbourhoods import raster_scan
from cytomap.core.progress import silent
from cytomap.io import csv_import


def neighbours(points: np.ndarray, k: int = 15) -> np.ndarray:
    near = NearestNeighbors(n_neighbors=k + 1).fit(points).kneighbors(points)[1]
    found = np.zeros((len(points),) * 2, dtype=bool)
    found[np.repeat(np.arange(len(points)), k + 1), near.ravel()] = True
    np.fill_diagonal(found, False)
    return found


TRIED = [
    [10, 0, 0, 0], [20, 0, 0, 0], [60, 0, 0, 0], [10, 500, 0, 0], [10, 0, 500, 0],
    [10, 300, 300, 0], [15, 0, 0, 1], [30, 0, 0, 1], [60, 0, 0, 1], [15, 2000, 0, 1],
    [15, 0, 2000, 1], [15, 1000, 1000, 1],
]  # fmt: skip
"""The surfaces in reference_more.m: radius, smallest piece, largest hole, and whether 3D."""


def main(data: Path, out: Path, image: Path) -> None:
    def read(name: str) -> np.ndarray:
        return pd.read_csv(out / f"{name}.csv", header=None).to_numpy()

    found = csv_import.inspect(data)
    options = found.default_options()
    samples = [csv_import.load_sample(s, options)[0] for s in found.samples]
    gates = [{"path": list(g)} for g in samples[0].gates]
    names = [c for c in samples[0].channels if c not in ("X", "Y", "Z")]
    everything = dict(enumerate(samples))

    def run(title: str, **chosen: Any) -> Any:
        analysis = next(a for a in REGISTRY.values() if a.title == title)
        made = analysis.options.model_validate({"samples": list(everything)} | chosen)
        return analysis.run(Context(everything, {}, silent, {}), made)

    print("Pseudospace")
    for sample in samples:
        table = raster_scan(sample, 50, silent, "MATLAB fast")
        # Ties keep the order of the rows, so use MATLAB's order.
        rows = np.lexsort((table.channels["Y"], table.channels["X"], table.channels["Z"]))
        for part in (table.channels, table.gates):
            part.update({k: v[rows] for k, v in part.items()})
        table.counts = table.counts[rows]
        sample.neighbourhoods["raster"] = table
    for name, counts, intensities in (
        ("composition", "Composition", "Average per cell"),
        ("raw", "Number of cells", "Sum"),
    ):
        statistics.POINTS = 10**9  # Compare every position, not just those that are shown.
        done = run(
            "Pseudospace", cell_types=gates, channels=[{"name": n} for n in names],
            sort_types=[gates[0] | {"weight": 1}, gates[1] | {"weight": -0.5}],
            counts=counts, intensities=intensities, smoothing=30, layout="All samples together",
        )  # fmt: skip
        mine = np.array(done.tables[0].rows, float)
        theirs = read(f"pseudospace-{name}")
        report(f"every line, {name}", theirs, mine[:, 1:])

    print("Surfaces")
    cells, points = samples[0].positions(), read("surface-points")
    inside, tried = read("surfaces-inside"), read("surfaces")
    report("surfaces: settings tried", tried[:, :4], np.array(TRIED))
    report("surfaces: points for each", [len(TRIED)], [inside.shape[1]])
    for i, (radius, piece, hole, deep, size, edge) in enumerate(tried):
        n = 3 if deep else 2
        what = f"{n}D, radius {radius:g}, pieces over {piece:g}, holes up to {hole:g}"
        try:
            shape = surfaces.alpha_shape(cells[:, :n], radius, piece, hole)
        except ValueError:
            report(what, [size], [0])
            continue
        report(f"{what}: size and edge", [size, edge], [shape.size, shape.edge])
        report(f"{what}: points inside", inside[:, i], surfaces.inside(shape, points[:, :n]))

    grid = np.stack(np.meshgrid(range(9), range(9), indexing="ij"), -1).reshape(-1, 2)
    gone = np.isin(grid[:, 0], [3, 5]) & (grid[:, 1] == 4)
    hollow = grid[(abs(grid - 4) > 2).any(axis=1)]
    mine = [surfaces.alpha_shape(5 * grid[~gone], 4.5, 0, limit).size for limit in (99, 100, 101)]
    mine += [surfaces.alpha_shape(np.vstack([hollow, grid + 14]), 0.9, 50, 50).size]
    grid = np.stack(np.meshgrid(*[range(9)] * 3, indexing="ij"), -1).reshape(-1, 3)
    gone = np.isin(grid[:, 0], [3, 5]) & (grid[:, 1:] == 4).all(axis=1)
    mine += [surfaces.alpha_shape(3 * grid[~gone], 2.7, 0, limit).size for limit in (71, 72, 73)]
    report("holes at the limit, then small pieces", read("surface-limits")[:, 0], mine)

    print("Ripley's clustering, with the cells flattened")
    for sample in samples:
        sample.channels["Z"] = np.zeros(len(sample))
        sample.surfaces["Tissue"] = surfaces.alpha_shape(sample.positions()[:, :2], 60)
    for area, window in (("none", "Rectangle around each cell type"), ("Tissue", "Surface")):
        done = run("Ripley's clustering", cell_types=gates, start=5, stop=105, steps=25, repeats=0,
                   window=window, surface="Tissue" if area == "Tissue" else "")  # fmt: skip
        table = pd.DataFrame(done.tables[0].rows, columns=done.tables[0].columns)
        # Each type should have every sample, in order, with the same distances.
        for path, own in table.groupby("Cell type"):
            wanted = np.repeat([s.name for s in samples], len(own) // len(samples))
            right = np.array_equal(own["Sample"].to_numpy(), wanted)
            report(f"{path}, {window.lower()}: every sample in order", [1], [right])
        lines = pd.read_csv(out / f"ripley-{area}.csv", header=None)
        # It writes the type from Type1CD3.csv as All/1CD3. Its window loses the last type if there
        # are as many as samples.
        types = [g["path"][-1].removeprefix("Type") for g in gates]
        if len(types) >= len(samples):
            print(f"  The original cannot choose {types.pop()}")
        offered = [name.split("/")[-1] for name in lines[0]]
        report(f"{window}: every type once", [offered.count(t) for t in types], [1] * len(types))
        report(f"{window}: number of lines", [len(offered)], [len(types)])
        # Each line has the samples one after another, in their order.
        for name, distances, values in lines.to_numpy():
            own = table[table["Cell type"].str.removeprefix("Type") == name.split("/")[-1]]
            theirs = [np.array(v.split(), float) for v in (distances, values)]
            report(f"{name}, {window.lower()}: distances", theirs[0], own["Distance"])
            report(f"{name}, {window.lower()}: L", theirs[1], own["L"])

    print("Image")
    picture = read("image")
    left, right, bottom, top = read("image-place")[0]
    # MATLAB lists the furthest pixels first, and divides by the brightest.
    picture = picture[::-1, ::-1] if left > right else picture
    info = images.inspect(image)
    layer = images._load(image, 0)[::-1]
    report("brightness of every pixel", picture, layer / layer.max(), "Kept to 7 digits", 1e-6)
    print(f"  place, left to right and bottom to top: MATLAB {right:g} to {left:g}, {top:g} to "
          f"{bottom:g}; ours {info.extent[0]:g} to {info.extent[2]:g}, {info.extent[1]:g} to "
          f"{info.extent[3]:g}")  # fmt: skip

    print("Gap statistic, compared with random points that differ")
    x, theirs = read("cluster-input"), read("gap")
    numbers = np.arange(1, 9)
    random = np.random.default_rng(0)
    mine, error = clustering._gap(
        x, clustering.Algorithm.KMEANS, numbers, random, 0, lambda step: None
    )
    for k, a, ea, b, eb in zip(numbers, theirs[:, 0], theirs[:, 1], mine, error, strict=True):
        print(f"  {k}: MATLAB {a:.3f} (error {ea:.3f}), ours {b:.3f} (error {eb:.3f})")
    chosen = numbers[np.flatnonzero(mine >= mine.max() - error[mine.argmax()])[0]]
    print(f"  best: MATLAB {read('gap-best')[0, 0]}, ours {chosen}")

    print("Dimensionality reduction")
    z = read("values-Sample-standardised")
    scores = embedding.pca(z)[0][:, :2]
    theirs = read("map-pca")
    report("principal components", theirs, scores * np.sign((theirs * scores).sum(axis=0)))
    placed, _ = embedding.tscan(z, 2, 0)
    theirs = read("map-tscan")
    report("TSCAN", theirs, placed * np.sign((theirs * placed).sum(axis=0)))
    kept = neighbours(z)
    chance = kept.mean()
    print(
        f"  Share of each row's 15 nearest that stay nearest in the picture (chance {chance:.1%}),"
    )
    print(
        "  and how far apart the two pictures are after turning them to match (0 same, 1 unrelated)"
    )
    ours = {
        "tsne": lambda: embedding.tsne(z, 30, 4, "euclidean", False, 0),
        "umap": lambda: embedding.umap(z, 30, 0.3, "euclidean", 0),
        "phate": lambda: embedding.phate(z, 5, 40, 20, 0),
        "phate-root": lambda: embedding.phate(z, 5, 40, 20, 0, True),
        # The original does not steady the answer if there are as many columns as neighbours.
        "lle": lambda: embedding.lle(z, 15, False, 0),
    }
    for name, work in ours.items():
        theirs, mine = read(f"map-{name}"), np.asarray(work(), float)
        one, two = neighbours(theirs), neighbours(mine)
        far = procrustes(theirs, mine)[2]
        print(f"  {name:11} MATLAB {(one & kept).sum() / kept.sum():.0%}, ours "
              f"{(two & kept).sum() / kept.sum():.0%}, apart {far:.3f}")  # fmt: skip


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
    sys.exit(result())
