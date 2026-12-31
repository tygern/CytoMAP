"""Images behind the cells keep their channels, brightness and depth."""

import io
from pathlib import Path

import numpy as np
import pytest
import tifffile
from PIL import Image

from cytomap.core import images


def shades(path: Path, index: int, high: float) -> np.ndarray:
    png = images.render(path, {index: ("#ffffff", 0, high)})
    return np.asarray(Image.open(io.BytesIO(png)))[:, :, 0]


@pytest.fixture
def stack() -> np.ndarray:
    """Four channels, each brightest in its own row."""
    pixels = np.zeros((4, 20, 30), np.uint16)
    for i in range(4):
        pixels[i, i * 2, :] = 1000
    return pixels


@pytest.mark.parametrize("kind", ["pages", "OME", "ImageJ", "planar", "last", "LZW pages"])
def test_multichannel_tiffs(tmp_path: Path, stack: np.ndarray, kind: str) -> None:
    path = tmp_path / "a.tif"
    if kind == "pages":
        tifffile.imwrite(path, stack, photometric="minisblack")
    elif kind == "OME":
        named = {"axes": "CYX", "Channel": {"Name": ["DAPI", "CD3", "CD4", "CD8"]}}
        tifffile.imwrite(path, stack, ome=True, metadata=named, photometric="minisblack")
    elif kind == "ImageJ":
        tifffile.imwrite(path, stack, imagej=True, metadata={"axes": "CYX"})
    elif kind == "planar":
        tifffile.imwrite(path, stack, photometric="minisblack", planarconfig="separate")
    elif kind == "last":
        moved = np.moveaxis(stack, 0, -1)
        tifffile.imwrite(path, moved, photometric="minisblack", planarconfig="contig")
    else:
        first, *others = (Image.fromarray(page) for page in stack)
        first.save(path, save_all=True, append_images=others, compression="tiff_lzw")
    info = images.inspect(path)
    assert info.extent == (0, 0, 30, 20) and len(info.channels) == 4
    if kind == "OME":
        assert [c.name for c in info.channels] == ["DAPI", "CD3", "CD4", "CD8"]
    for i in range(4):
        drawn = shades(path, i, 1000)
        assert drawn.shape == (20, 30)
        assert np.flatnonzero(drawn[:, 0]).tolist() == [i * 2]


def test_depths_are_added_and_only_the_first_time_shown(tmp_path: Path) -> None:
    path = tmp_path / "a.tif"
    pixels = np.zeros((2, 3, 2, 8, 9), np.uint16)
    pixels[0, :, 1] = 10
    pixels[1] = 500
    tifffile.imwrite(path, pixels, imagej=True, metadata={"axes": "TZCYX"})
    assert len(images.inspect(path).channels) == 2
    assert (shades(path, 1, 30) == 255).all() and (shades(path, 0, 30) == 0).all()


def test_floating_point_images_are_visible(tmp_path: Path) -> None:
    path = tmp_path / "a.tif"
    tifffile.imwrite(path, np.linspace(0, 1, 600, dtype=np.float32).reshape(20, 30))
    [channel] = images.inspect(path).channels
    assert channel.low == 0 and 0.9 < channel.high <= 1
    assert shades(path, 0, channel.high).max() == 255


def test_palettes_give_colours(tmp_path: Path) -> None:
    picture = Image.new("RGB", (30, 20), "#ff0000").convert("P", palette=Image.Palette.ADAPTIVE)
    for name in ("a.png", "a.tif"):
        picture.save(tmp_path / name)
        assert len(images.inspect(tmp_path / name).channels) == 3
        assert (shades(tmp_path / name, 0, 255) == 255).all()
        assert (shades(tmp_path / name, 1, 255) == 0).all()


def test_large_images_use_the_smaller_copies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(images, "LARGEST", 64)
    path = tmp_path / "a.tif"
    whole = np.zeros((2, 256, 128), np.uint16)
    whole[1, :128] = 100
    with tifffile.TiffWriter(path) as file:
        file.write(whole, subifds=1, photometric="minisblack", metadata={"axes": "CYX"})
        file.write(whole[:, ::4, ::4], subfiletype=1, photometric="minisblack")
    assert images.inspect(path).extent == (0, 0, 128, 256)
    drawn = shades(path, 1, 100)
    assert drawn.shape == (64, 32) and (drawn[:32] == 255).all() and (drawn[32:] == 0).all()


def test_damaged_images_are_refused(tmp_path: Path) -> None:
    path = tmp_path / "a.tif"
    tifffile.imwrite(path, np.zeros((4, 50, 50), np.uint16), photometric="minisblack")
    for content in (b"II*\0hello", b"hello", b"", path.read_bytes()[:300]):
        path.write_bytes(content)
        with pytest.raises(ValueError):
            images.inspect(path)


@pytest.mark.parametrize("kind", ["u2", "f4"])
@pytest.mark.parametrize("stacked", [False, True])
def test_shrinking_an_image_keeps_single_bright_pixels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, stacked: bool
) -> None:
    monkeypatch.setattr(images, "LARGEST", 32)
    pixels = np.zeros((2, 50, 65), kind)
    spots = [(1, 1), (10, 21), (31, 40), (49, 64)]
    for y, x in spots:
        pixels[1, y, x] = 900
    path = tmp_path / "a.tif"
    if stacked:
        tifffile.imwrite(path, pixels, photometric="minisblack")
        channel = 1
    else:
        tifffile.imwrite(path, pixels[1])
        channel = 0
    png = images.render(path, {channel: ("#ffffff", 0, 100)})
    drawn = np.asarray(Image.open(io.BytesIO(png)))[:, :, 0]
    assert drawn.shape == (17, 22)
    assert np.argwhere(drawn).tolist() == [[y // 3, x // 3] for y, x in spots]
    even = images._averaged(np.full((5, 7), 8, kind), 3)
    np.testing.assert_allclose(even, 8)
