"""Shapes of the JSON exchanged with the interface."""

from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field

from cytomap.core.sample import DataType


class ColumnRef(BaseModel):
    """Channels, results and cell types can share a name, so say which is meant."""

    kind: Literal["channel", "label", "gate", "density"] = "channel"
    name: str = ""
    path: list[str] = []
    """For cell types."""


class Edit(BaseModel):
    revision: int | None = None
    """The project's revision on screen. This is refused if anything has changed since."""


class GateInfo(BaseModel):
    path: list[str]
    count: int
    axes: list[str] | None
    """Set, along with the corners, for gates drawn in CytoMAP."""
    points: list[tuple[float, float]]
    log: tuple[bool, bool] = (False, False)
    """Whether each axis was logarithmic."""


class ScanInfo(BaseModel):
    count: int
    radius: float
    channels: list[str]
    labels: list[str]
    outdated: str
    """Why they must be made again before using them, or empty."""


class SurfaceInfo(BaseModel):
    name: str
    size: float
    axes: list[str]
    colour: str
    """Blank to choose one automatically."""
    opacity: float


class ModelInfo(BaseModel):
    name: str
    algorithm: str
    data: DataType
    n_clusters: int
    colours: list[str]
    names: list[str]
    settings: dict[str, Any]
    reusable: bool
    """Whether it can be applied to other samples."""
    outdated: str
    """Why it must be found or drawn again before relying on it, or empty."""
    version: str
    """Differs if a region number means other cells than before, whatever the regions are called."""


class DrawingInfo(BaseModel):
    kind: Literal["spots", "outlines"]
    parts: list[list[list[float]]]
    colour: str = ""


class SampleInfo(BaseModel):
    id: int
    name: str
    group: int
    annotation: float | None
    microns: float
    n_cells: int
    channels: list[str]
    gates: list[GateInfo]
    labels: list[str]
    raster: ScanInfo | None
    cell: ScanInfo | None
    surfaces: list[SurfaceInfo]
    warnings: list[str]
    """What to know before relying on its values."""
    unchecked: list[str]
    """The channels that some of those warnings are about."""
    always: list[str]
    """Those of the warnings that may matter whatever is used."""
    contents: int
    """Goes up when its cells, cell types, regions or surfaces change, which may not show in the
    rest, such as when cells move."""


class NoteInfo(BaseModel):
    id: str
    text: str


class ProjectInfo(BaseModel):
    path: str | None
    suggested: str | None
    """Where to offer to save it, if it came from a file but no longer holds the same."""
    instance: str
    """Changes when another workspace is opened in place of this one."""
    unsaved: bool
    samples: list[SampleInfo]
    warnings: list[str]
    """What to know about the change that was just made."""
    notes: list[NoteInfo]
    """What to know about the files that this came from, until somebody dismisses it."""
    models: list[ModelInfo]
    drawings: dict[str, DrawingInfo]
    revision: int
    """Goes up whenever anything changes, so that plots know to load again."""
    runs: dict[int, tuple[int, int]] = {}
    """The revision before and after the changes of recent analyses, with nobody else's between."""
    job: "JobInfo | None"
    """The analysis that is running, without its result."""


class FileEntry(BaseModel):
    name: str
    path: str
    kind: Literal["folder", "csv", "flowjo", "workspace", "image"]


class FolderListing(BaseModel):
    path: str
    parent: str | None
    entries: list[FileEntry]


class PathRequest(BaseModel):
    path: str


class AddRequest(PathRequest, Edit):
    pass


class NotesRequest(BaseModel):
    ids: list[str]
    """The ones that somebody has seen."""


class OpenRequest(PathRequest, Edit):
    discard: bool = False
    """Open it even though there are unsaved changes."""


class SaveRequest(BaseModel):
    folder: str
    name: str
    overwrite: bool = False
    revision: int | None = None
    """The project's revision on screen, so that nothing is saved without being seen."""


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
    annotation: float | None = None
    microns: Annotated[float, Field(gt=0, allow_inf_nan=False)] | None = None
    """Micrometres in one unit of the positions."""


class CsvImportRequest(Edit):
    """Names map original to imported; anything left out is not imported."""

    path: str
    samples: list[CsvSampleChoice]
    cell_types: dict[str, str]
    channels: dict[str, str]
    positions: PositionColumns
    missing_value: float | None = None


class RegionFilter(BaseModel):
    model: str
    regions: list[int]


class PolygonGate(Edit):
    x: ColumnRef
    y: ColumnRef
    log: tuple[bool, bool] = (False, False)
    vertices: list[tuple[float, float]]
    data: DataType = "cells"
    parents: list[list[str]] = []
    """Cell types to split. Leave empty to use every row."""
    region: RegionFilter | None = None
    """For neighbourhoods, only use those in these regions."""


class GateCount(BaseModel):
    inside: int
    total: int


class NewGate(PolygonGate):
    samples: list[int]
    name: str
    replace: bool = False


class GateRequest(Edit):
    samples: list[int]
    path: list[str]


class RenameGate(GateRequest):
    name: str


class ChannelRequest(Edit):
    samples: list[int]
    data: DataType = "cells"
    name: str
    new_name: str | None = None
    """Leave out to delete the channel."""


class SampleChange(Edit):
    name: str | None = None
    group: int | None = None
    annotation: float | None = None
    microns: Annotated[float, Field(gt=0, allow_inf_nan=False)] | None = None
    """Micrometres in one unit of the positions."""


class SurfaceChange(Edit):
    colour: str = Field(pattern="^(#[0-9a-fA-F]{6})?$")
    opacity: float = Field(ge=0, le=1)


class DrawingChange(DrawingInfo, Edit):
    pass


class PointsRequest(Edit):
    data: DataType = "cells"
    columns: list[ColumnRef]
    gate: list[str] | None = None
    region: RegionFilter | None = None


class SurfaceShape(BaseModel):
    points: list[list[float]]
    faces: list[list[int]]
    axes: list[str]


class AnalysisInfo(BaseModel):
    id: str
    title: str
    section: str
    description: str
    options: dict[str, Any]
    """JSON schema that the form is built from."""


class RunRequest(Edit):
    options: dict[str, Any]


class TableInfo(BaseModel):
    title: str
    columns: list[str]
    rows: list[list[Any]]
    n_rows: int
    """There may be more rows than are included here. Download the table to get them all."""


class ResultInfo(BaseModel):
    figures: list[dict[str, Any]]
    tables: list[TableInfo]
    notes: list[str]
    changed: bool


class SourceInfo(BaseModel):
    """The workspace that something was made from, as it was then."""

    instance: str
    path: str | None
    unsaved: bool
    """Whether the file did not have everything that was used."""


class JobInfo(BaseModel):
    id: int
    title: str
    status: Literal["running", "done", "failed", "cancelled"]
    fraction: float
    message: str
    result: ResultInfo | None
    source: SourceInfo


class ImageChannelInfo(BaseModel):
    name: str
    colour: str
    low: float
    high: float


class ImageInfo(BaseModel):
    channels: list[ImageChannelInfo]
    extent: tuple[float, float, float, float]


class ShownChannel(BaseModel):
    index: int = Field(ge=0)
    colour: str = Field(pattern="^#[0-9a-fA-F]{6}$")
    low: float
    high: float


class ImageRequest(BaseModel):
    path: str
    channels: list[ShownChannel]
