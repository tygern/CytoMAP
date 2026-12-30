"""Start CytoMAP and open it in the browser."""

import argparse
import secrets
import socket
import sys
import threading
import webbrowser
from pathlib import Path

import uvicorn

from cytomap.api.app import create_app
from cytomap.core.synthetic import synthetic_sample
from cytomap.io.flowjo import load_workspace


def static_dir() -> Path:
    bundled = Path(__file__).parent / "static"
    checkout = Path(__file__).parents[3] / "frontend" / "dist"
    for candidate in (bundled, checkout):
        if (candidate / "index.html").is_file():
            return candidate
    sys.exit("The interface has not been built. Run: npm --prefix frontend run build")


def main() -> None:
    parser = argparse.ArgumentParser(prog="cytomap", description=__doc__)
    parser.add_argument("workspace", nargs="?", type=Path, help="FlowJo .wsp file to open")
    parser.add_argument("--demo", type=int, default=100_000, metavar="N", help="synthetic cells")
    parser.add_argument("--port", type=int, default=0, help="default: any free port")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    static = static_dir()
    samples = load_workspace(args.workspace) if args.workspace else [synthetic_sample(args.demo)]
    token = secrets.token_urlsafe(32)

    listener = socket.create_server(("127.0.0.1", args.port))
    url = f"http://127.0.0.1:{listener.getsockname()[1]}/launch?key={token}"
    print(f"CytoMAP is running at {url}\nPress Ctrl+C to stop.", flush=True)
    if not args.no_browser:
        threading.Timer(0.5, webbrowser.open, [url]).start()
    config = uvicorn.Config(create_app(samples, token, static), log_level="warning")
    uvicorn.Server(config).run(sockets=[listener])


if __name__ == "__main__":
    main()
