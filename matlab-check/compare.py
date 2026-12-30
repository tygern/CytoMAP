"""Compare CytoMAP with what reference.m saved from the original.

Run from backend/: uv run python ../matlab-check/compare.py DATA OUT [RADIUS]
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from cytomap.core import distances
from cytomap.core.neighbourhoods import cell_centred, effective_size, raster_scan
from cytomap.core.prepare import IntensityNormalisation, Normalisation, prepare
from cytomap.core.progress import silent
from cytomap.core.sample import Neighbourhoods, Sample
from cytomap.io import csv_import

CLOSE = 1e-9
WAYS = {
    "raw": (Normalisation.RAW, IntensityNormalisation.SUM),
    "density": (Normalisation.DENSITY, IntensityNormalisation.DENSITY),
    "composition": (Normalisation.COMPOSITION, IntensityNormalisation.AVERAGE),
    "maximum": (Normalisation.MAXIMUM, IntensityNormalisation.MAXIMUM),
    "fold": (Normalisation.FOLD_CHANGE, IntensityNormalisation.FOLD_CHANGE),
    "standardised": (Normalisation.STANDARDISED, IntensityNormalisation.STANDARDISED),
}
failed = False


def report(
    what: str, theirs: np.ndarray, ours: np.ndarray, known: str = "", within: float = np.inf
) -> None:
    """Every value must agree to about nine digits, and blanks must be in the same places.

    ``known`` explains a difference that is expected, if it is ``within`` this share of the largest
    value. Blanks must always be in the same places.
    """
    global failed
    theirs, ours = np.asarray(theirs, dtype=float), np.asarray(ours, dtype=float)
    if theirs.shape != ours.shape:
        failed = True
        print(f"  DIFFERENT  {what}: MATLAB has {theirs.shape}, ours {ours.shape}")
        return
    scale = np.nanmax(np.abs(theirs), initial=0)
    # Columns can be very different in size, such as positions beside a marker. But one that is
    # nothing next to the rest may only be what rounding leaves of 0.
    each = np.nanmax(np.abs(theirs), axis=0, initial=1e-4 * scale) if theirs.ndim == 2 else scale
    same = np.isclose(theirs, ours, rtol=CLOSE, atol=CLOSE * each, equal_nan=True)
    if same.all():
        print(f"  same       {what}: {same.size:,} values")
        return
    off = np.abs(theirs - ours)[~same]
    blanks = (np.isnan(theirs) != np.isnan(ours)).sum()
    if blanks:
        failed = True
        print(f"  DIFFERENT  {what}: {blanks:,} of {same.size:,} are blank in only one of them")
        return
    fine = bool(known) and np.nanmax(off, initial=0) <= within * scale
    failed |= not fine
    relative = np.nanmax(off / np.maximum(np.abs(theirs[~same]), 1e-300), initial=0)
    verdict = "known    " if fine else "DIFFERENT"
    print(
        f"  {verdict}  {what}: {(~same).sum():,} of {same.size:,}, by up to "
        f"{np.nanmax(off, initial=0):.4g} ({relative:.2%})" + (f". {known}" if fine else "")
    )


def result() -> bool:
    return failed


def order(*columns: np.ndarray) -> np.ndarray:
    return np.lexsort([np.round(c, 6) for c in columns])


def main(data: Path, out: Path, radius: float) -> None:
    found = csv_import.inspect(data)
    sample = csv_import.load_sample(found.samples[0], found.default_options())[0]
    gates = list(sample.gates)
    names = [c for c in sample.channels if c not in ("X", "Y", "Z")]
    print(f"{len(sample):,} cells, {len(gates)} cell types, {len(names)} channels")

    print("Import")
    cells = pd.read_csv(out / "cells.csv")
    types = [c for c in cells if c.startswith("type:")]
    print(
        "  matched   ", ", ".join(f"{t[5:]} = {g[-1]}" for t, g in zip(types, gates, strict=True))
    )
    channels = [f"Ch_{name}" if f"Ch_{name}" in cells else name for name in names]
    ours = np.column_stack([*sample.channels.values(), *sample.gates.values()]).astype(float)
    theirs = cells[["X", "Y", "Z", *channels, *types]].to_numpy()
    if len(ours) != len(theirs):
        report("cells", theirs, ours)
        return
    mine, matlab = order(*ours.T), order(*theirs.T)
    report("cells, channels and cell types", theirs[matlab], ours[mine])

    print("Distances between cell types")
    table = pd.read_csv(out / "distances.csv").iloc[matlab]
    points = sample.positions()
    for prefix, work in (
        ("OtherDistTo_", lambda m: distances.to_other_members(points, m)),
        ("OtherLocalDensityOf_", lambda m: distances.count_within(points, m, radius)),
    ):
        columns = [c for c in table if c.startswith(prefix)]
        for column, gate in zip(columns, gates, strict=True):
            report(column, table[column], work(sample.gates[gate])[mine])

    print("Neighbourhoods")
    scans = {
        "raster-slow": lambda: raster_scan(sample, radius, silent, "MATLAB slow"),
        "raster-fast": lambda: raster_scan(sample, radius, silent, "MATLAB fast"),
        "cell-1": lambda: cell_centred(sample, gates[:1], radius, silent, "MATLAB slow"),
    }
    made = {}
    for name, work in scans.items():
        made[name] = scan(name, pd.read_csv(out / f"{name}.csv"), sample, work(), names, channels)

    print("Cell centred, 100 at a time, which the original mixes up")
    good, mixed = (pd.read_csv(out / f"cell-{n}.csv") for n in (1, 100))
    start = list(good).index("NCells") + 1
    for what, columns in (
        ("channels", [c for c in list(good)[start:] if c not in types]),
        ("cells of each type", types),
    ):
        report(
            f"{what}, as they are",
            mixed[columns],
            good[columns],
            known="The original puts them in the wrong places",
        )
        undone = mixed[columns].to_numpy().copy()
        for i in range(0, len(undone), 100):
            batch = undone[i : i + 100]
            # Neighbourhoods with one cell are written separately, so only untangle the others.
            rows = mixed["NCells"].to_numpy()[i : i + 100] > 1
            batch[rows] = batch[rows].ravel(order="F").reshape(-1, len(columns))
        report(f"{what}, with the mix-up undone", undone, good[columns])

    print("Normalising, on the fast scan")
    fast, rows = made["raster-fast"]
    sample.neighbourhoods["raster"] = fast
    back = np.empty(len(rows[0]), dtype=int)
    back[rows[0]] = rows[1]  # Their row to our row.
    for name, (counts, intensities) in WAYS.items():
        theirs = pd.read_csv(out / f"normalised-{name}.csv", header=None).to_numpy()
        kept = back[pd.read_csv(out / f"kept-{name}.csv", header=None)[0].to_numpy() == 1]
        prepared = prepare(
            [sample], "raster", dict.fromkeys(gates, 1.0), dict.fromkeys(names, 1.0),
            counts=counts, intensities=intensities,
        )  # fmt: skip
        if set(kept) != set(prepared.row_in_sample):
            report(f"{name}, rows kept", kept, prepared.row_in_sample)
            continue
        place = np.argsort(prepared.row_in_sample)[np.argsort(np.argsort(kept))]
        report(name, theirs, prepared.values[place])


def scan(
    name: str,
    table: pd.DataFrame,
    sample: Sample,
    hoods: Neighbourhoods,
    names: list[str],
    channels: list[str],
) -> tuple[Neighbourhoods, tuple[np.ndarray, np.ndarray]]:
    from cytomap.core.neighbourhoods import fill_missing

    fill_missing(sample, hoods, list(sample.gates), names, silent)
    centres = table[["X", "Y", "Z"]].to_numpy()
    ours = hoods.positions()
    if centres.shape != ours.shape:
        report(f"{name}: centres", centres, ours)
        return hoods, (np.arange(len(ours)),) * 2
    theirs, mine = order(*centres.T), order(*ours.T)
    table = table.iloc[theirs]
    report(f"{name}: centres", centres[theirs], ours[mine])
    report(f"{name}: number of cells", table["NCells"], hoods.counts[mine])
    size = next(c for c in table if c.startswith("Neigh_"))
    report(f"{name}: size", table[size], np.full(len(table), hoods.size))
    if name != "raster-fast":  # The fast scan did not measure it.
        found = effective_size(sample, hoods, silent)[mine]
        report(f"{name}: size inside the tissue", table[f"Effective_{size}"], found)
    types = [c for c in table if c.startswith("type:")]
    counted = np.column_stack([hoods.gates[g] for g in sample.gates])
    report(f"{name}: cells of each type", table[types], counted[mine])
    values = np.column_stack([hoods.channels[c] for c in names])
    report(f"{name}: channels", table[channels], values[mine])
    return hoods, (theirs, mine)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]) if len(sys.argv) > 3 else 50)
    sys.exit(failed)
