"""An extension that does not work is explained, and stops nothing else."""

from pathlib import Path

from helpers import client_for, four_cells

from cytomap.analyses.base import REGISTRY
from cytomap.analyses.extensions import load_extensions
from cytomap.project import Project

EXTENSION = """
{first}
from cytomap.analyses.base import Context, Options, Result, SampleIds, analysis
{imports}
class MyOptions(Options):
    samples: SampleIds = []
    {field}

@analysis("Mine", "Mine")
def mine(context: Context, options: MyOptions) -> Result:
    {body}
"""


def test_broken_extensions_do_not_stop_anything_else(tmp_path: Path) -> None:
    def write(
        name: str, first: str = "", imports: str = "", field: str = "", body: str = ""
    ) -> None:
        text = EXTENSION.format(first=first, imports=imports, field=field, body=body or "pass")
        (tmp_path / name).write_text(text)

    write("leaves.py", imports="import sys; sys.exit()")
    write("form.py", imports="from typing import Callable", field="odd: Callable[[int], int]")
    write("future.py", first="from __future__ import annotations", body="return Result()")
    write("a.manage.py", body="sys.exit()", imports="import sys")
    write("nothing.py")
    write("odd.py", body="return Result(notes=[object()])")
    (tmp_path / "bare.py").write_text(
        "from cytomap.analyses.base import analysis\n@analysis('A', 'B')\ndef f(): pass\n"
    )
    before = set(REGISTRY)
    try:
        problems = load_extensions(tmp_path)
        assert sorted(p.split(":")[0] for p in problems) == [
            "Extension bare.py", "Extension form.py", "Extension leaves.py",
        ]  # fmt: skip
        client = client_for(Project([four_cells()]))
        assert client.get("/api/analyses").status_code == 200

        def run(name: str) -> tuple[str, str]:
            path = f"/api/analyses/cytomap_extension_{name}.mine/run"
            job = client.post(path, json={"options": {}}).json()
            while job["status"] == "running":
                job = client.get(f"/api/jobs/{job['id']}").json()
            return job["status"], job["message"]

        assert run("future")[0] == "done"
        assert "SystemExit" in run("a_manage")[1]
        assert "did not return a Result" in run("nothing")[1]
        assert "cannot be shown" in run("odd")[1]
    finally:
        for key in set(REGISTRY) - before:
            del REGISTRY[key]
