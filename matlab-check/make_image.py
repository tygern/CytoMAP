"""Make a small Imaris image, brighter towards one corner, for both programs to read.

Run from backend/: uv run python ../matlab-check/make_image.py OUT.ims
"""

import sys
from pathlib import Path

import h5py
import numpy as np

SIZE = 1024  # The original stretches every image to this, so nothing changes.


def letters(text: str) -> np.ndarray:
    return np.array(list(text), dtype="S1")


def main(path: Path) -> None:
    random = np.random.default_rng(0)
    y, x = np.mgrid[:SIZE, :SIZE] / SIZE
    with h5py.File(path, "w", track_order=True) as file:
        about = file.create_group("DataSetInfo/Image")
        facts = {"X": SIZE, "Y": SIZE, "Z": 3, "ExtMin0": 100, "ExtMin1": 300, "ExtMin2": 0}
        for key, value in (facts | {"ExtMax0": 612, "ExtMax1": 812, "ExtMax2": 9}).items():
            about.attrs[key] = letters(str(value))
        file.create_group("DataSetInfo/TimeInfo").attrs["TimePoint1"] = letters("2020-01-01")
        for number, colour in enumerate(("1.000 0.000 0.000", "0.000 1.000 0.000")):
            channel = file.create_group(f"DataSetInfo/Channel {number}", track_order=True)
            channel.attrs["Name"], channel.attrs["Color"] = letters(f"C{number}"), letters(colour)
            place = file.create_group(f"DataSet/ResolutionLevel 0/TimePoint 0/Channel {number}")
            for axis, length in zip("XYZ", (SIZE, SIZE, 3), strict=True):
                place.attrs[f"ImageSize{axis}"] = letters(str(length))
            bright = 200 * (x + 3 * y if number else 3 * x + y)
            layers = [bright * (z + 1) + random.uniform(0, 40, x.shape) for z in range(3)]
            place["Data"] = np.stack(layers).astype(np.uint16)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
