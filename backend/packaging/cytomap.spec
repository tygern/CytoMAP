# Build a double-clickable app: uv run --group package pyinstaller packaging/cytomap.spec
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, copy_metadata

root = Path(SPECPATH).parents[1]
a = Analysis(
    [str(root / "backend/packaging/launch.py")],
    pathex=[str(root / "backend/src")],
    datas=[
        (str(root / "frontend/dist"), "cytomap/static"),
        *collect_data_files("flowkit"),
        *copy_metadata("cytomap"),
    ],
)
exe = EXE(PYZ(a.pure), a.scripts, exclude_binaries=True, name="CytoMAP", console=True)
coll = COLLECT(exe, a.binaries, a.datas, name="CytoMAP")
app = BUNDLE(coll, name="CytoMAP.app", bundle_identifier="org.cytomap.app")
