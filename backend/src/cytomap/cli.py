"""Start CytoMAP and open it in the browser."""

import argparse
import secrets
import socket
import sys
import threading
import webbrowser
from pathlib import Path

import uvicorn

from cytomap.analyses.extensions import load_extensions
from cytomap.api.app import create_app
from cytomap.core.synthetic import synthetic_sample
from cytomap.io import csv_import, flowjo
from cytomap.io.problems import explain
from cytomap.io.workspace import SUFFIX
from cytomap.launcher import show_window
from cytomap.project import Project, call_it


def static_dir() -> Path:
    bundled = Path(__file__).parent / "static"
    checkout = Path(__file__).parents[3] / "frontend" / "dist"
    for candidate in (bundled, checkout):
        if (candidate / "index.html").is_file():
            return candidate
    sys.exit("The interface has not been built. Run: npm --prefix frontend run build")


def open_path(project: Project, path: Path) -> list[str]:
    """Returns anything the user should know."""
    notes: list[str] = []
    if path.suffix.lower() == SUFFIX:
        notes = project.open(path)
    elif path.suffix.lower() == ".wsp":
        samples, notes = flowjo.load_workspace(path)
        project.add(samples)
        project.keep(notes)
    else:
        found = csv_import.inspect(path)
        for source in found.samples:
            sample, warnings = csv_import.load_sample(source, found.default_options())
            project.add([sample])
            notes += [
                call_it(sample.name, source.name, note) for note in source.warnings + warnings
            ]
        project.keep(notes)
    return notes


def main(window: bool = False, logged: bool = False) -> None:
    """With `window`, show a small window to reopen or quit CytoMAP, for use without a terminal.

    `logged` means that messages go to a file, which must not hold the key in the address.
    """
    parser = argparse.ArgumentParser(prog="cytomap", description=__doc__)
    parser.add_argument(
        "path",
        nargs="?",
        type=Path,
        help="a CytoMAP workspace, a FlowJo .wsp file, a .csv file, or a folder of them",
    )
    parser.add_argument("--demo", type=int, metavar="N", help="open N synthetic cells")
    parser.add_argument("--port", type=int, default=0, help="default: any free port")
    parser.add_argument("--no-browser", action="store_true", help="only print the address")
    parser.add_argument("--url-file", type=Path, help="also write the address to this file")
    args = parser.parse_args()

    static = static_dir()
    problems = load_extensions()
    project = Project()
    if args.demo:
        project.add([synthetic_sample(args.demo)])
    if args.path:
        try:
            notes = open_path(project, args.path.resolve())
        except (OSError, ValueError) as error:
            reason = explain(error) if isinstance(error, OSError) else error
            sys.exit(f"Could not open {args.path}: {reason}")
        for note in notes:
            print(f"Note: {note}")
    token = secrets.token_urlsafe(32)

    try:
        listener = socket.create_server(("127.0.0.1", args.port))
    except (OSError, OverflowError):
        sys.exit(f"Port {args.port} is not available. Leave out --port to use any free one")
    place = f"http://127.0.0.1:{listener.getsockname()[1]}"
    url = f"{place}/launch?key={token}"
    print(f"CytoMAP is running at {place if logged else url}", flush=True)
    if not logged:
        print("Press Ctrl+C to stop.", flush=True)
    if args.url_file:
        # Rename it into place, so that nobody reads half an address.
        partial = args.url_file.with_suffix(".partial")
        partial.unlink(missing_ok=True)
        partial.touch(0o600)  # Whoever has the address can use CytoMAP.
        partial.write_text(url)
        partial.replace(args.url_file)
    app = create_app(project, token, static, problems)
    config = uvicorn.Config(app, log_level="warning")
    server = uvicorn.Server(config)
    if args.no_browser or not window:
        if not args.no_browser:
            threading.Timer(0.5, webbrowser.open, [url]).start()
        server.run(sockets=[listener])
    else:
        # Windows and buttons only work in the main thread, so the server gets another one.
        threading.Thread(target=server.run, args=([listener],), daemon=True).start()
        show_window(url, project, lambda: app.state.jobs.running() is not None)


if __name__ == "__main__":
    main()
