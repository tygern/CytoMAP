"""Synthetic tissue for demos and performance checks."""

import numpy as np

from cytomap.core.sample import Sample


def synthetic_sample(n_cells: int, seed: int = 0) -> Sample:
    rng = np.random.default_rng(seed)
    centres = rng.uniform(500, 4500, size=(12, 2))
    which = rng.integers(len(centres), size=n_cells)
    xy = centres[which] + rng.normal(scale=350, size=(n_cells, 2))
    return Sample(
        name=f"Synthetic ({n_cells:,} cells)",
        channels={
            "X": xy[:, 0],
            "Y": xy[:, 1],
            "Z": np.zeros(n_cells),
            "CD3": rng.lognormal(mean=which % 3, sigma=0.6),
            "B220": rng.lognormal(mean=which % 4, sigma=0.6),
        },
        gates={("Cluster A",): which % 3 == 0, ("Cluster B",): which % 3 == 1},
    )
