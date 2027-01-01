"""The original CytoMAP's own answers for made-up tissue, saved by running it in MATLAB.

matlab-check/README.md says how they were made, and how to do the same with real samples.
"""

import os
import re
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

CHECK = Path(__file__).parents[2] / "matlab-check"


@pytest.mark.parametrize(
    ("script", "data", "comparisons"),
    [
        ("compare", "one", 34),
        ("compare_statistics", "several", 181),
        ("compare_more", "several", 54),
    ],
)
def test_same_answers_as_matlab(script: str, data: str, comparisons: int, tmp_path: Path) -> None:
    with tarfile.open(CHECK / "made-up.tar.xz") as saved:
        saved.extractall(tmp_path, filter="data")
    given = [str(tmp_path / data), str(tmp_path / f"{data}-out")]
    if script == "compare_more":
        given.append(str(tmp_path / "image.ims"))
        subprocess.run([sys.executable, CHECK / "make_image.py", given[-1]], check=True)
    done = subprocess.run(
        [sys.executable, CHECK / f"{script}.py", *given],
        capture_output=True, text=True, encoding="utf-8",
        env=os.environ | {"PYTHONIOENCODING": "utf-8"},
    )  # fmt: skip
    assert done.returncode == 0, done.stdout[-5000:] + done.stderr[-5000:]
    # Each is the same to nine digits, or a difference that the script expects and limits.
    found = re.findall(r"^  (same|known|DIFFERENT) ", done.stdout, re.MULTILINE)
    assert "DIFFERENT" not in found and len(found) == comparisons
