"""Read microscope images to show behind the cells."""

import io
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import tifffile
from lxml import etree
from PIL import Image

LARGEST = 4096
COLOURS = [
    "#ff0000",
    "#00ff00",
    "#0000ff",
    "#ffffff",
    "#00ffff",
    "#ff00ff",
    "#ffff00",
    "#ff8000",
]


@dataclass
class ImageChannel:
    name: str
    colour: str
    low: float
    high: float


@dataclass
class ImageInfo:
    channels: list[ImageChannel]
    extent: tuple[float, float, float, float]
    """Left, bottom, right and top, in the units of the cell positions."""


def inspect(path: Path) -> ImageInfo:
    if path.suffix.lower() != ".ims":
        return _inspect_plain(path)
    with _open(path) as file:
        details = file["DataSetInfo"]
        image = details["Image"]
        extent = tuple(
            float(_text(image, f"Ext{end}{axis}") or 0)
            for end, axis in (("Min", 0), ("Min", 1), ("Max", 0), ("Max", 1))
        )
        channels = []
        for number in range(_count(file)):
            about = details.get(f"Channel {number}")
            name = _text(about, "Name") if about else ""
            parts = (_text(about, "Color") if about else "").split()
            colour = "#ffffff"
            if len(parts) == 3:
                colour = "#" + "".join(f"{round(255 * min(float(p), 1)):02x}" for p in parts)
            small = _flatten(file, number, 512)
            channels.append(
                ImageChannel(
                    name or f"Channel {number + 1}",
                    colour,
                    float(np.quantile(small, 0.01)),
                    float(max(np.quantile(small, 0.998), small.min() + 1)),
                )
            )
    return ImageInfo(channels, (extent[0], extent[1], extent[2], extent[3]))


def render(path: Path, channels: dict[int, tuple[str, float, float]]) -> bytes:
    """A PNG adding together the given channels, each with a colour, lowest and highest value."""
    total: np.ndarray | None = None
    for number, (colour, low, high) in channels.items():
        layer = _load(path, number)
        shade = np.clip((layer - low) / max(high - low, 1e-9), 0, 1)
        rgb = np.array([int(colour[i : i + 2], 16) / 255 for i in (1, 3, 5)], dtype=np.float32)
        tinted = shade[:, :, None] * rgb
        total = tinted if total is None else total + tinted
    if total is None:
        raise ValueError("Choose at least one image channel")
    pixels = (np.clip(total, 0, 1) * 255).astype(np.uint8)
    out = io.BytesIO()
    Image.fromarray(pixels).save(out, "PNG", compress_level=1)
    return out.getvalue()


def _load(path: Path, number: int) -> np.ndarray:
    """Intensities with the first row at the top of the picture."""
    if path.suffix.lower() == ".ims":
        with _open(path) as file:
            # Imaris counts rows upwards from the lowest Y.
            return _flatten(file, number, LARGEST)[::-1]
    if _needs_tifffile(path):
        with _tiff(path) as tiff:
            return _tiff_channel(tiff, number, LARGEST)
    with _picture(path) as image:
        if image.mode in ("1", "L", "RGB"):
            image.thumbnail((LARGEST, LARGEST))
            pixels = np.asarray(image, dtype=np.float32)
        else:
            pixels = _shrink(np.asarray(image, dtype=np.float32), LARGEST)
    if number >= (1 if pixels.ndim == 2 else pixels.shape[2]):
        raise ValueError("The image has no such channel")
    return pixels if pixels.ndim == 2 else pixels[:, :, number]


def _inspect_plain(path: Path) -> ImageInfo:
    if _needs_tifffile(path):
        with _tiff(path) as tiff:
            return _inspect_tiff(tiff)
    with _picture(path) as image:
        width, height = image.size
        bands = len(image.getbands())
        wide = image.mode not in ("1", "L", "RGB")
        low, high = _range(np.asarray(image)) if wide else (0.0, 255.0)
    names = ["Red", "Green", "Blue"] if bands == 3 else ["Intensity"]
    colours = COLOURS[:3] if bands == 3 else ["#ffffff"]
    channels = [ImageChannel(n, c, low, high) for n, c in zip(names, colours, strict=True)]
    return ImageInfo(channels, (0, 0, width, height))


def _range(pixels: np.ndarray) -> tuple[float, float]:
    """Limits that show most of the detail, whatever units the numbers are in."""
    if pixels.dtype == np.uint8:
        return 0.0, 255.0
    known = pixels[np.isfinite(pixels)]
    if not len(known):
        return 0.0, 1.0
    low, top = min(float(known.min()), 0.0), float(known.max())
    # A few very bright spots should not make everything else black.
    high = float(np.quantile(known, 0.998))
    high = high if high > low else top
    return low, high if high > low else low + 1


def _shrink(pixels: np.ndarray, largest: int) -> np.ndarray:
    return _averaged(pixels, max(1, -(-max(pixels.shape[:2]) // largest)))


def _averaged(pixels: np.ndarray, every: int) -> np.ndarray:
    """Average squares of ``every`` pixels, so that small bright spots fade but never vanish."""
    if every == 1:
        return pixels.astype(np.float32)

    def added(values: np.ndarray) -> np.ndarray:
        for axis in (0, 1):
            starts = np.arange(0, values.shape[axis], every)
            values = np.add.reduceat(values, starts, axis=axis, dtype=np.float32)
        return values

    if pixels.dtype.kind == "f":
        known = np.isfinite(pixels)
        if not known.all():
            total, count = added(np.where(known, pixels, 0)), added(known)
            return np.where(count > 0, total / np.maximum(count, 1), np.nan).astype(np.float32)
    high, wide = (np.diff([*range(0, n, every), n]) for n in pixels.shape[:2])
    area = np.outer(high, wide).reshape(len(high), len(wide), *[1] * (pixels.ndim - 2))
    return added(pixels) / area.astype(np.float32)


def _picture(path: Path) -> Image.Image:
    # Whole-slide images are larger than Pillow normally allows. These are the user's own files.
    Image.MAX_IMAGE_PIXELS = 2_000_000_000
    try:
        image = Image.open(path)
        if image.mode == "1":
            return image.convert("L")
        # Palettes hold the numbers of colours, not how bright they are.
        plain = len(image.getbands()) == 1 and image.mode != "P"
        return image if plain else image.convert("RGB")
    except (OSError, ValueError, SyntaxError) as error:
        if isinstance(error, OSError) and error.errno:
            raise
        raise ValueError(f"{path.name} is not an image CytoMAP can read") from error


@contextmanager
def _tiff(path: Path) -> Iterator[tifffile.TiffFile]:
    try:
        with tifffile.TiffFile(path) as file:
            yield file
    except (tifffile.TiffFileError, IndexError, KeyError, RuntimeError) as error:
        raise ValueError(f"{path.name} is damaged or is not an image CytoMAP can read") from error
    except ValueError as error:
        if "imagecodecs" not in str(error):
            raise
        raise ValueError(
            f"{path.name} is compressed in a way that CytoMAP cannot read. "
            "Save it again without compression, such as from ImageJ"
        ) from error


def _needs_tifffile(path: Path) -> bool:
    """Pillow reads ordinary pictures, but only the first page and up to four channels."""
    if path.suffix.lower() not in (".tif", ".tiff"):
        return False
    try:
        with tifffile.TiffFile(path) as file:
            series = file.series[0]
            page = series.keyframe
            wide = max(page.imagewidth, page.imagelength) > LARGEST and len(series.levels) > 1
            colour = _photometric(page) in ("RGB", "PALETTE", "YCBCR", "CMYK", "CIELAB")
            single = series.size == page.size
            ordinary = page.dtype == np.uint8 if colour else page.samplesperpixel == 1
            return wide or not (single and ordinary)
    except (tifffile.TiffFileError, IndexError, ValueError, AttributeError):
        return False


def _photometric(page: Any) -> str:
    """How brightness is written, or blank if the file has its own way."""
    return str(getattr(page.photometric, "name", ""))


@dataclass
class _Planes:
    """Where each channel is within a TIFF, whose pages may be channels, depths or times."""

    level: Any
    others: list[tuple[int, int]]
    """The position and length of each axis that is not a direction in space or time."""

    @property
    def count(self) -> int:
        return int(np.prod([length for _, length in self.others], dtype=int))


def _planes(level: Any) -> _Planes:
    pairs = list(enumerate(zip(level.axes, level.shape, strict=True)))
    return _Planes(level, [(at, length) for at, (axis, length) in pairs if axis not in "YXZT"])


def _tiff_channel(tiff: tifffile.TiffFile, number: int, largest: int) -> np.ndarray:
    """Add up all depths of one channel at the first time."""
    levels = tiff.series[0].levels

    def widest(level: Any) -> int:
        return max(level.shape[level.axes.index(axis)] for axis in "YX")

    level = next((v for v in levels if widest(v) <= largest), levels[-1])
    planes = _planes(level)
    if not 0 <= number < planes.count:
        raise ValueError("The image has no such channel")
    chosen: list[Any] = [slice(None)] * len(level.shape)
    where = np.unravel_index(number, [length for _, length in planes.others] or [1])
    for (at, _), index in zip(planes.others, where, strict=False):
        chosen[at] = int(index)
    if "T" in level.axes:
        chosen[level.axes.index("T")] = 0
    axes = [axis for axis, use in zip(level.axes, chosen, strict=True) if isinstance(use, slice)]

    inner = len(level.keyframe.shape)
    lead = level.shape[: len(level.shape) - inner]
    every = max(1, -(-widest(level) // largest))
    by_page = (
        len(level.pages) == np.prod(lead, dtype=int)
        and level.axes.endswith(level.keyframe.axes)
        and "Z" not in level.keyframe.axes
    )
    if not by_page:
        pixels = level.asarray()[tuple(chosen)]
        if "Z" in axes:
            pixels = pixels.sum(axis=axes.index("Z"), dtype=np.float32)
            axes.remove("Z")
        pixels = pixels if axes == ["Y", "X"] else pixels.T
        return _averaged(pixels, every)
    # Reading one page at a time needs far less memory for large images.
    total: np.ndarray | None = None
    for i, place in enumerate(np.ndindex(*lead)):
        wanted = zip(place, chosen, strict=False)
        if any(isinstance(use, int) and use != index for index, use in wanted):
            continue
        page = level.pages[i]
        if page is None:
            continue
        part = _averaged(_page(tiff, page)[tuple(chosen[len(lead) :])], every)
        total = part if total is None else total + part
    if total is None:
        raise ValueError("The image has no such channel")
    return total


def _page(tiff: tifffile.TiffFile, page: Any) -> np.ndarray:
    try:
        return page.asarray()
    except ValueError as error:
        if "imagecodecs" not in str(error) or not isinstance(page.index, int):
            raise
        # Pillow knows some kinds of compression that tifffile does not, for simpler pages.
        try:
            with Image.open(tiff.filehandle.path) as image:
                image.seek(page.index)
                pixels = np.asarray(image)
        except (OSError, EOFError, ValueError, SyntaxError):
            raise error from None
        if pixels.shape != page.shape:
            raise
        return pixels


def _inspect_tiff(tiff: tifffile.TiffFile) -> ImageInfo:
    series = tiff.series[0]
    if not {"Y", "X"} <= set(series.axes):
        raise ValueError("This image is not a picture with rows and columns")
    planes = _planes(series)
    names = _channel_names(tiff)
    if len(names) != planes.count:
        names = [f"Channel {i + 1}" for i in range(planes.count)]
        if planes.count == 3 and _photometric(series.keyframe) == "RGB":
            names = ["Red", "Green", "Blue"]
    channels = []
    for i, name in enumerate(names):
        pixels = _tiff_channel(tiff, i, 1024)
        colour = "#ffffff" if len(names) == 1 else COLOURS[i % len(COLOURS)]
        low, high = _range(pixels)
        if series.dtype == np.uint8 and "Z" not in series.axes:
            low, high = 0.0, 255.0
        channels.append(ImageChannel(name, colour, low, high))
    height, width = (series.shape[series.axes.index(axis)] for axis in "YX")
    return ImageInfo(channels, (0, 0, width, height))


def _channel_names(tiff: tifffile.TiffFile) -> list[str]:
    if tiff.ome_metadata:
        try:
            image = etree.fromstring(tiff.ome_metadata.encode()).find("{*}Image")
        except etree.XMLSyntaxError:
            return []
        found = [] if image is None else image.findall("{*}Pixels/{*}Channel")
        return [c.get("Name") or f"Channel {i}" for i, c in enumerate(found, 1)]
    return []


def _open(path: Path) -> h5py.File:
    try:
        file = h5py.File(path, "r")
    except OSError as error:
        if error.errno:
            raise
        raise ValueError(f"{path.name} is damaged or is not an Imaris file") from error
    if "DataSet" not in file or "DataSetInfo" not in file:
        file.close()
        raise ValueError(f"{path.name} is damaged or is not an Imaris file")
    return file


def _count(file: h5py.File) -> int:
    return len([k for k in file["DataSet/ResolutionLevel 0/TimePoint 0"] if k[:7] == "Channel"])


def _flatten(file: h5py.File, number: int, largest: int) -> np.ndarray:
    """Add up all depths of one channel, using the most detailed copy that is small enough."""
    data = None
    size: tuple[int, ...] = (0, 0)
    for level in range(len(file["DataSet"])):
        place = file.get(f"DataSet/ResolutionLevel {level}/TimePoint 0/Channel {number}")
        if place is None:
            break
        data = place["Data"]
        # Stored blocks are padded, so the real size is recorded separately.
        size = tuple(
            int(_text(place, f"ImageSize{axis}") or data.shape[at])
            for axis, at in (("Y", 1), ("X", 2))
        )
        if max(size) <= largest:
            break
    if data is None:
        raise ValueError("The image has no such channel")
    every = max(1, -(-max(size) // largest))
    total = np.zeros((-(-size[0] // every), -(-size[1] // every)), dtype=np.float32)
    for depth in range(data.shape[0]):
        total += _averaged(data[depth, : size[0], : size[1]], every)
    return total


def _text(place: Any, name: str) -> str:
    """Imaris stores text as arrays of single characters."""
    value = place.attrs.get(name)
    if value is None:
        return ""
    if isinstance(value, bytes | str):
        return value.decode() if isinstance(value, bytes) else value
    return b"".join(np.asarray(value).astype("S1").tolist()).decode(errors="replace").strip("\0 ")
