"""Cut a small piece from each of several samples, with the same cell types and channels in all.

Run from backend/: uv run python ../matlab-check/make_samples.py OUT [FOLDER_OF_SAMPLES]
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from cytomap.core.sample import Sample
from cytomap.io import csv_import

HOW_MANY = 4


def made_up(seed: int, n: int = 2500) -> Sample:
    """Two kinds of zone, so that there are real regions to find."""
    random = np.random.default_rng(seed)
    x, y = random.uniform(0, 500, n), random.uniform(0, 500, n)
    zone = np.hypot(x - 250, y - 250) < 120 + 20 * seed
    channels = {"X": x, "Y": y, "Z": random.uniform(0, 15, n)}
    channels["CD3"] = random.gamma(2, np.where(zone, 5, 1.5))
    channels["CD68"] = random.gamma(2, np.where(zone, 1.5, 4))
    channels["Ki67"] = random.gamma(2, 2, n)
    sample = Sample(name=f"S{seed + 1}", channels={k: v.round(3) for k, v in channels.items()})
    for name in ("CD3", "CD68", "Ki67"):
        sample.gates[(name,)] = sample.channels[name] > 6
    return sample


def main(out: Path, source: Path | None = None, most: int = 2500) -> None:
    if source is None:
        samples = [made_up(i) for i in range(HOW_MANY)]
    else:
        found = csv_import.inspect(source)
        options = found.default_options()
        samples = [csv_import.load_sample(s, options)[0] for s in found.samples[:HOW_MANY]]
    tables, near = [], []
    for sample in samples:
        table = pd.DataFrame(sample.channels)
        away = (table[["X", "Y"]] - table[["X", "Y"]].median()).abs().max(axis=1)
        near.append((away <= np.sort(away)[min(most, len(away)) - 1]).to_numpy())
        tables.append(table)
    columns = [c for c in tables[0] if all(c in t and t[c].notna().all() for t in tables)]
    # MATLAB needs every sample to have every type.
    types = [
        g
        for g in samples[0].gates
        if all(
            g in s.gates and (s.gates[g] & n).sum() > 20 for s, n in zip(samples, near, strict=True)
        )
    ][:6]
    for i, (sample, table, chosen) in enumerate(zip(samples, tables, near, strict=True), 1):
        folder = out / f"S{i}"
        folder.mkdir(parents=True, exist_ok=True)
        for number, path in enumerate(types, 1):
            rows = chosen & sample.gates[path].astype(bool)
            name = f"Type{number}{path[-1].replace('_', '')}.csv"
            table.loc[rows, columns].to_csv(folder / name, index=False)
    print(f"{len(samples)} samples, {len(types)} cell types, {len(columns)} channels")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else None)
