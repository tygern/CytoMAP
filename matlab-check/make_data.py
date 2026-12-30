"""Cut a small piece from a real or made-up sample, small enough for MATLAB's slower methods.

Run from backend/: uv run python ../matlab-check/make_data.py OUT [SAMPLE_FOLDER]
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from cytomap.core.sample import Sample
from cytomap.io import csv_import


def made_up(n: int = 4000) -> Sample:
    random = np.random.default_rng(0)
    channels = {axis: random.uniform(0, 400, n).round(3) for axis in "XY"}
    channels["Z"] = random.uniform(0, 20, n).round(3)
    channels |= {name: random.gamma(2, 3, n).round(3) for name in ("CD3", "CD68", "Ki67")}
    sample = Sample(name="S", channels=channels)
    for name in ("CD3", "CD68"):
        sample.gates[(name,)] = channels[name] > 6
    sample.gates[("Rest",)] = ~np.any(list(sample.gates.values()), axis=0)
    return sample


def main(out: Path, source: Path | None = None, most: int = 4000) -> None:
    if source is None:
        sample = made_up()
    else:
        found = csv_import.inspect(source)
        sample = csv_import.load_sample(found.samples[0], found.default_options())[0]
    table = pd.DataFrame(sample.channels)
    # MATLAB drops channels that any file lacks, so keep only those that every cell has.
    table = table.loc[:, table.notna().all()]
    middle = table[["X", "Y"]].median()
    away = (table[["X", "Y"]] - middle).abs().max(axis=1)
    near = (away <= np.sort(away)[min(most, len(away)) - 1]).to_numpy()
    out.mkdir(parents=True, exist_ok=True)
    used = 0
    for path, member in sample.gates.items():
        rows = near & member.astype(bool)
        if rows.sum() > 20:
            used += 1
            table[rows].to_csv(out / f"Type{used}{path[-1].replace('_', '')}.csv", index=False)
    print(f"{int(near.sum()):,} cells, {used} cell types, {table.shape[1]} channels")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else None)
