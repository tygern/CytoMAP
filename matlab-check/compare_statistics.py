"""Compare clustering and statistics with what reference_statistics.m saved from the original.

Run from backend/: uv run python ../matlab-check/compare_statistics.py DATA OUT [RADIUS]
"""

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from compare import order, report, result
from scipy.stats import norm
from sklearn.metrics import adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score

from cytomap.analyses.base import REGISTRY, Context
from cytomap.analyses.statistics import _relate
from cytomap.core import clustering, surfaces
from cytomap.core.model import Model
from cytomap.core.neighbourhoods import labels_for_cells, raster_scan
from cytomap.core.prepare import IntensityNormalisation, Normalisation, prepare
from cytomap.core.progress import silent
from cytomap.io import csv_import

WAYS = {
    "composition": (Normalisation.COMPOSITION, IntensityNormalisation.AVERAGE),
    "maximum": (Normalisation.MAXIMUM, IntensityNormalisation.MAXIMUM),
    "fold": (Normalisation.FOLD_CHANGE, IntensityNormalisation.FOLD_CHANGE),
    "standardised": (Normalisation.STANDARDISED, IntensityNormalisation.STANDARDISED),
}


def spread(values: np.ndarray, labels: np.ndarray) -> float:
    """How far rows are from the middle of their own cluster. Lower is better."""
    return sum(
        float(((values[labels == i] - values[labels == i].mean(axis=0)) ** 2).sum())
        for i in np.unique(labels)
    )


def firsts(labels: np.ndarray) -> np.ndarray:
    """The first row in the same group as each row, which does not depend on their numbers."""
    return np.array([np.flatnonzero(labels == label)[0] if label >= 0 else -1 for label in labels])


def continuity(x: np.ndarray, y: np.ndarray) -> float:
    """Kendall's p-value with a continuity correction, from the usual formula with ties."""
    n = len(x)
    across, down = (np.sign(np.subtract.outer(v, v)) for v in (x, y))
    a, b = (np.unique(v, return_counts=True)[1].astype(float) for v in (x, y))
    pairs, triples = (lambda t: t * (t - 1)), (lambda t: t * (t - 1) * (t - 2))
    variance = n * (n - 1) * (2 * n + 5) / 18
    variance -= sum((pairs(t) * (2 * t + 5)).sum() for t in (a, b)) / 18
    variance += triples(a).sum() * triples(b).sum() / (9 * n * (n - 1) * (n - 2))
    variance += pairs(a).sum() * pairs(b).sum() / (2 * n * (n - 1))
    strength = abs((across * down).sum() / 2) - 1
    return min(1.0, float(2 * norm.sf(strength / np.sqrt(variance))))


def main(data: Path, out: Path, radius: float) -> None:
    def read(name: str) -> np.ndarray:
        return pd.read_csv(out / f"{name}.csv", header=None).to_numpy()

    found = csv_import.inspect(data)
    options = found.default_options()
    samples = [csv_import.load_sample(s, options)[0] for s in found.samples]
    gates = list(samples[0].gates)
    names = [c for c in samples[0].channels if c not in ("X", "Y", "Z")]
    print(f"{len(samples)} samples, {len(gates)} cell types, {len(names)} channels")
    models: dict[str, Model] = {}
    ours_first, theirs_first, cells = [], [], []
    for i, sample in enumerate(samples):
        sample.group = 1 + i // 2
        table = raster_scan(sample, radius, silent, "MATLAB fast")
        sample.neighbourhoods["raster"] = table
        scan = pd.read_csv(out / f"scan-{sample.name}.csv")
        theirs = order(*scan[["X", "Y", "Z"]].to_numpy().T)
        to_ours = np.empty(len(theirs), dtype=int)
        to_ours[theirs] = order(*table.positions().T)  # Their row to our row.
        used = (scan.filter(like="type:") != 0).any(axis=1).to_numpy()
        ours_first.append((to_ours, used))
        cell = pd.read_csv(out / f"cells-{sample.name}.csv")
        both = [*sample.channels.values(), *sample.gates.values()]
        first = [c for c in cell if not c.startswith("Other")]
        kinds = [c for c in first if not c.startswith("type:")] + [
            c for c in first if c.startswith("type:")
        ]
        one, two = order(*np.asarray(both, float)), order(*cell[kinds].to_numpy(float).T)
        report(f"import of {sample.name}", cell[kinds].to_numpy()[two], np.column_stack(both)[one])
        cells.append((one, two))
        for name, title in (("som", "SOM"), ("kmeans", "k-means"), ("mixture", "Mixture")):
            labels = np.zeros(len(table), dtype=np.int32)
            labels[to_ours] = scan[f"Other{name}"]
            table.labels[name] = labels
            sample.labels[name] = labels_for_cells(sample, table, labels)
            models[name] = Model(name, title, "raster", {}, 4)
            theirs_first.append((sample.name, name, cell[f"Other{name}"].to_numpy()[two], one))

    def rows_in_their_order(prepared: Any, drop: bool) -> np.ndarray:
        parts = []
        for i, (to_ours, _) in enumerate(ours_first):
            own = prepared.sample_of_row == i
            full = np.full((len(to_ours), prepared.values.shape[1]), np.nan)
            full[prepared.row_in_sample[own]] = prepared.values[own]
            part = full[to_ours]
            parts.append(part[~np.isnan(part).all(axis=1)] if drop else part)
        return np.concatenate(parts)

    types, channels = dict.fromkeys(gates, 1.0), dict.fromkeys(names, 1.0)
    print("Normalising several samples")
    for per in ("Sample", "Dataset"):
        for name, (counts, intensities) in WAYS.items():
            prepared = prepare(
                samples, "raster", types, channels, counts=counts, intensities=intensities,
                per_sample=per == "Sample",
            )  # fmt: skip
            report(
                f"{name}, per {per.lower()}",
                read(f"values-{per}-{name}"),
                rows_in_their_order(prepared, True),
            )

    print("Regions")
    for sample_name, name, theirs, one in theirs_first:
        sample = next(s for s in samples if s.name == sample_name)
        report(f"region of each cell, {name}, {sample_name}", theirs, sample.labels[name][one])
    x = read("cluster-input")
    prepared = prepare(samples, "raster", types, {}, counts=Normalisation.COMPOSITION)
    report("values to cluster", x, rows_in_their_order(prepared, True))
    predicted = read("predicted")
    som = Model("som", "", "raster", {}, 4, centres=read("som-centres"))
    report("applying MATLAB's map", predicted[:, 0], clustering.predict(som, x))
    parts = read("mixture-centres")
    mixture = {
        "weights": parts[:, 0],
        "means": parts[:, 1:],
        "covariances": read("mixture-spread").reshape(x.shape[1], x.shape[1], 4, order="F").T,
    }
    model = Model("mixture", "", "raster", {}, 4, mixture=mixture)
    report("applying MATLAB's mixture", predicted[:, 1], clustering.predict(model, x))
    tried, criteria = read("tried"), read("criteria")
    report("Davies-Bouldin", criteria[:, 0], [davies_bouldin_score(x, t) for t in tried.T])
    report("Calinski-Harabasz", criteria[:, 1], [calinski_harabasz_score(x, t) for t in tried.T])
    for reach, theirs in zip((0.05, 0.1, 0.2), read("dbscan").T, strict=True):
        what = f"DBSCAN within {reach}, {theirs.max():g} groups"
        try:
            mine = clustering.dbscan(x, reach, 10).labels
        except ValueError as error:
            if "found no clusters" not in str(error):
                raise
            mine = np.full(len(x), -1)
        report(f"{what}: rows in no group", theirs == -1, mine == -1)
        report(f"{what}: which rows are together", *(firsts(own) for own in (theirs, mine)))
    print("  Each finds its own regions here, from its own starting points")
    for name, how in (
        ("som", clustering.Algorithm.SOM),
        ("kmeans", clustering.Algorithm.KMEANS),
        ("mixture", clustering.Algorithm.GAUSSIAN),
    ):
        theirs = np.concatenate(
            [
                t.neighbourhoods["raster"].labels[name][m][u]
                for t, (m, u) in zip(samples, ours_first, strict=True)
            ]
        )
        mine = clustering.fit(x, how, 4).labels
        print(
            f"  {name}: agreement {adjusted_rand_score(theirs, mine):.3f}, spread within clusters "
            f"{spread(x, theirs):.5g} in MATLAB and {spread(x, mine):.5g} in ours"
        )

    everything = {i: s for i, s in enumerate(samples)}

    def run(title: str, **chosen: Any) -> dict[str, pd.DataFrame]:
        analysis = next(a for a in REGISTRY.values() if a.title == title)
        made = analysis.options.model_validate({"samples": list(everything)} | chosen)
        done = analysis.run(Context(everything, models, silent, {}), made)
        return {t.title: pd.DataFrame(t.rows, columns=t.columns) for t in done.tables}

    print("Statistics, using MATLAB's k-means regions in both")
    done = run("Region interactions", model="kmeans", include_unassigned=True)
    for sample in samples:
        theirs = pd.read_csv(out / f"borders-{sample.name}.csv").iloc[:, 1:]
        mine = done[f"{sample.name} (%)"].iloc[:, 1:].to_numpy(float)
        present = [int(c[1:]) for c in theirs.columns]
        report(f"region interactions, {sample.name}", theirs, mine[np.ix_(present, present)] / 100)

    chosen: dict[str, Any] = {
        "model": "kmeans",
        "cell_types": [{"path": list(g)} for g in gates],
        "channels": [{"name": name} for name in names],
    }
    extra = {"difference_from_mean": True, "fold_change": True, "fraction_of_maximum": True}
    done = run("Region statistics", counts="Number of cells", intensities="Sum", **chosen, **extra)
    lines = pd.read_csv(
        out / "regions-lines.csv", header=None, names=["figure", "title", "line", "values"]
    )
    for theirs_name, mine_name in (
        ("Difference from mean", "Difference from mean"),
        ("Fold Change", "Fold change from mean"),
        ("Normalized to Max", "Fraction of maximum"),
    ):
        own = lines[lines.title == theirs_name]
        theirs = {
            r.line: np.array(r["values"].split(), float) for _, r in own.iterrows() if "#" in r.line
        }
        theirs_table = np.column_stack([theirs[f"Region #{i}"] for i in range(1, 5)])
        report(f"region statistics, {mine_name.lower()}", theirs_table,
               done[mine_name].iloc[:, 1:].to_numpy(float))  # fmt: skip
    each = done["Mean of each region in each sample"]
    for region in range(1, 5):
        own = lines[lines.title == f"Region #{region}"]
        for sample in samples:
            theirs_line = own[own.line == sample.name]["values"].iloc[0]
            mine = each[(each.Sample == sample.name) & (each.Region == f"Region {region}")]
            report(f"mean of region {region}, {sample.name}", np.array(theirs_line.split(), float),
                   mine.iloc[0, 2:].to_numpy(float))  # fmt: skip
    share = next(t for title, t in done.items() if title.startswith("Prevalence"))
    own = lines[lines.title == "Region Prevalence"]
    for sample in samples:
        theirs_line = own[own.line == sample.name]["values"].iloc[0]
        report(f"prevalence, {sample.name}", np.array(theirs_line.split(), float),
               share[share.Sample == sample.name].iloc[0, 1:5].to_numpy(float))  # fmt: skip

    exact = read("correlation-values")
    owner, exact = exact[:, 0], exact[:, 1:]
    lower = np.tril_indices(exact.shape[1], -1)
    print("Correlations of the same rounded values, so that ties are the same in both")
    for method in ("Pearson", "Spearman", "Kendall"):
        for i in range(len(samples) + 1):
            rows = exact[(owner == i) | (i == 0)]
            r, p = np.split(read(f"corr-{method}-{i}"), 2)
            own_r, own_p, _, _ = _relate(rows, np.ones(len(rows)), [], [], method, [])
            assert own_p is not None
            where = samples[i - 1].name if i else "all"
            report(f"{method}, {where}", r[lower], own_r[lower])
            if method == "Kendall":  # Ours has no continuity correction, as in SciPy.
                own_p = np.array([[continuity(a, b) for b in rows.T] for a in rows.T])
                where += ", with MATLAB's continuity correction"
            report(f"{method} p-values, {where}", p[lower], own_p[lower])

    print("Correlations in the app")
    for method in ("Pearson", "Spearman", "Kendall", "Covariance", "Average in each region",
                   "Fold change weighted average"):  # fmt: skip
        for handling, label in (
            ("All samples together", "Combined"),
            ("Each sample", "Individual"),
        ):
            done = run("Correlation", counts="Composition", intensities="Standardised",
                       method=method, handling=handling, **chosen)  # fmt: skip
            # The rest of ours compare one sample with another, which MATLAB did not.
            expected = (1 + (method in ("Pearson", "Spearman", "Kendall"))) * (
                1 if label == "Combined" else len(samples)
            )
            saved = len(list(out.glob(f"correlation-{label}-{method}-map*.csv")))
            what = f"{method}, {label.lower()}"
            report(f"{what}: number of maps", [expected] * 2, [saved, min(len(done), expected)])
            chosen_maps = list(done.items())[:expected]
            if label == "Individual":  # Each sample has its own, in order.
                each = expected // len(samples)
                owners = [s.name for s in samples for _ in range(each)]
                right = [
                    title.startswith(f"{owner}, ") and " minus " not in title
                    for owner, (title, _) in zip(owners, chosen_maps, strict=False)
                ]
                report(f"{what}: whose maps", [1] * expected, right)
            for number, (title, table) in enumerate(chosen_maps, 1):
                theirs = read(f"correlation-{label}-{method}-map{number}")
                mine = table.iloc[:, 1:].to_numpy(float)
                known, within = "", np.inf
                if method == "Average in each region":  # MATLAB has blank rows for absent ones.
                    theirs = theirs[~np.isnan(theirs).all(axis=1)]
                elif method == "Fold change weighted average":
                    # Standardised channels average 0, and MATLAB divides by what rounding leaves.
                    theirs[len(gates) :] = np.nan
                elif method in ("Spearman", "Kendall"):
                    known = "Near ties are split by rounding"
                    within = 1e-3
                    if "p-values" in title:
                        known, within = "Another approximation, or near ties", 0.005
                if "p-values" in title:  # Ours leaves out each with itself, which is always 1.
                    np.fill_diagonal(theirs, np.nan)
                what = f"{method}, {label.lower()}, {title.split(':')[-1].strip()}"
                report(what, theirs, mine, known, within)
                if "p-values" in title:
                    report(f"{what}, below 0.05", theirs < 0.05, mine < 0.05)

    for name, options in {
        "number": {},
        "percentage": {"show": "Percentage of cells"},
        "by-mean": {"divide_by": "Mean of samples"},
        "by-median": {"divide_by": "Median of samples", "show": "Percentage of cells"},
        "by-volume": {"divide_by": "Imaged area or volume"},
    }.items():
        done = run("Cellularity", cell_types=chosen["cell_types"], **options)
        table = next(iter(done.values()))
        named = [list(table["Sample"]), [c.split("/")[-1] for c in table.columns[2:]]]
        wanted = [[s.name for s in samples], [g["path"][-1] for g in chosen["cell_types"]]]
        report(f"cellularity, {name}: every sample and type", [1], [named == wanted])
        theirs, mine = read(f"cellularity-{name}-map1").T, table.iloc[:, 2:].to_numpy(float)
        if name == "by-volume":  # Each divides the same numbers by its own size of the tissue.
            count = read("cellularity-number-map1").T
            outline = read("outline-sizes")[:, 0]
            own = np.array([surfaces.tissue_size(s.positions()) for s in samples])
            for whose, found, size in (("MATLAB", theirs, outline), ("ours", mine, own)):
                report(
                    f"cells in each cubic millimetre, {whose}", count / size[:, None] * 1e9, found
                )
            missed = ", ".join(f"{1 - a / b:.0%}" for a, b in zip(outline, own, strict=True))
            print(f"             MATLAB's outline is smaller than ours by {missed}")
            continue
        report(f"cellularity, {name}", theirs, mine)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]) if len(sys.argv) > 3 else 50)
    sys.exit(result())
