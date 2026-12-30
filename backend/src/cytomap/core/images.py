"""Read microscope images to show behind the cells."""

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from PIL import Image

LARGEST = 4096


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
        width, height, bands, high = _plain_size(path)
        names = ["Red", "Green", "Blue"] if bands == 3 else ["Intensity"]
        colours = ["#ff0000", "#00ff00", "#0000ff"] if bands == 3 else ["#ffffff"]
        channels = [ImageChannel(n, c, 0, high) for n, c in zip(names, colours, strict=True)]
        return ImageInfo(channels, (0, 0, width, height))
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
    with _picture(path) as image:
        image.thumbnail((LARGEST, LARGEST))
        pixels = np.asarray(image, dtype=np.float32)
    return pixels if pixels.ndim == 2 else pixels[:, :, number]


def _plain_size(path: Path) -> tuple[int, int, int, float]:
    with _picture(path) as image:
        width, height = image.size
        bands = len(image.getbands())
        extrema: Any = image.getextrema()
    highest = extrema[1] if bands == 1 else max(high for _, high in extrema)
    return width, height, bands, float(255 if highest <= 255 else highest)


def _picture(path: Path) -> Image.Image:
    # Whole-slide images are larger than Pillow normally allows. These are the user's own files.
    Image.MAX_IMAGE_PIXELS = 2_000_000_000
    try:
        image = Image.open(path)
        return image if len(image.getbands()) == 1 else image.convert("RGB")
    except (OSError, ValueError, SyntaxError) as error:
        if isinstance(error, OSError) and error.errno:
            raise
        raise ValueError(f"{path.name} is not an image CytoMAP can read") from error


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
        total += data[depth, : size[0], : size[1]][::every, ::every]
    return total


def _text(place: Any, name: str) -> str:
    """Imaris stores text as arrays of single characters."""
    value = place.attrs.get(name)
    if value is None:
        return ""
    if isinstance(value, bytes | str):
        return value.decode() if isinstance(value, bytes) else value
    return b"".join(np.asarray(value).astype("S1").tolist()).decode(errors="replace").strip("\0 ")
