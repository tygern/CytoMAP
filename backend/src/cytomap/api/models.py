"""Shapes of the JSON exchanged with the interface."""

from typing import Literal

from pydantic import BaseModel


class GateInfo(BaseModel):
    path: list[str]
    count: int


class SampleInfo(BaseModel):
    id: int
    name: str
    group: int
    annotation: float
    n_cells: int
    channels: list[str]
    gates: list[GateInfo]


class ProjectInfo(BaseModel):
    path: str | None
    unsaved: bool
    samples: list[SampleInfo]
    warnings: list[str]


class FileEntry(BaseModel):
    name: str
    path: str
    kind: Literal["folder", "csv", "flowjo", "workspace"]


class FolderListing(BaseModel):
    path: str
    parent: str | None
    entries: list[FileEntry]


class PathRequest(BaseModel):
    path: str


class SaveRequest(BaseModel):
    folder: str
    name: str
    overwrite: bool = False


class PositionColumns(BaseModel):
    X: str | None
    Y: str | None
    Z: str | None


class CsvSampleInfo(BaseModel):
    path: str
    name: str
    n_files: int


class CsvInspectionInfo(BaseModel):
    path: str
    samples: list[CsvSampleInfo]
    cell_types: list[str]
    channels: list[str]
    positions: PositionColumns
    warnings: list[str]


class CsvSampleChoice(BaseModel):
    path: str
    name: str
    group: int = 1
    annotation: float = 0


class CsvImportRequest(BaseModel):
    """Names map original to imported; anything left out is not imported."""

    path: str
    samples: list[CsvSampleChoice]
    cell_types: dict[str, str]
    channels: dict[str, str]
    positions: PositionColumns
    missing_value: float | None = None


class PolygonGate(BaseModel):
    x: str
    y: str
    vertices: list[tuple[float, float]]
