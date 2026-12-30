# Build a double-clickable app: uv run --group package pyinstaller packaging/cytomap.spec
from importlib.metadata import version
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules, copy_metadata

root = Path(SPECPATH).parents[1]
icon = str(root / "backend/packaging/icon.png")
a = Analysis(
    [str(root / "backend/packaging/launch.py")],
    pathex=[str(root / "backend/src")],
    datas=[
        (str(root / "frontend/dist"), "cytomap/static"),
        *collect_data_files("flowkit"),
        *copy_metadata("cytomap"),
        *copy_metadata("umap-learn"),
        *copy_metadata("pynndescent"),
    ],
    # Extensions may use parts of CytoMAP that nothing else does.
    hiddenimports=collect_submodules("cytomap"),
)
# This file records the folder that the app was built in, which is nobody else's business.
a.datas = [item for item in a.datas if not item[0].endswith("direct_url.json")]
exe = EXE(PYZ(a.pure), a.scripts, exclude_binaries=True, name="CytoMAP", console=False, icon=icon)
coll = COLLECT(exe, a.binaries, a.datas, name="CytoMAP")
app = BUNDLE(
    coll,
    name="CytoMAP.app",
    icon=icon,
    bundle_identifier="org.cytomap.app",
    version=version("cytomap"),
    # Some of the libraries need this version, so older Macs should say so clearly.
    info_plist={"NSHighResolutionCapable": True, "LSMinimumSystemVersion": "15.0"},
)
