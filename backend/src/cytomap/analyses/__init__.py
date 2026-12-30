"""Every analysis offered to the user. Importing this registers the built-in ones."""

from cytomap.analyses import (
    embeddings,
    manage,
    neighbourhoods,
    regions,
    simple_plots,
    spatial,
    statistics,
)

__all__ = [
    "embeddings",
    "manage",
    "neighbourhoods",
    "regions",
    "simple_plots",
    "spatial",
    "statistics",
]
