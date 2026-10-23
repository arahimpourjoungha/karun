"""The ``precisionwear`` command.

    precisionwear --version
    precisionwear gui [--port 8501] [--headless] [further streamlit options]
"""
from __future__ import annotations

import argparse
from typing import Sequence

from . import __version__


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="precisionwear", description="Dense-sampled multimodal wearable analysis.")
    p.add_argument("--version", action="version", version=f"precisionwear {__version__}")
    sub = p.add_subparsers(dest="command")
    g = sub.add_parser("gui", help="open the browser GUI (needs the 'gui' extra)",
                       description="Open the browser GUI. Unrecognised options are passed to streamlit.")
    g.add_argument("--port", type=int, default=None, help="port to serve on (streamlit's default: 8501)")
    g.add_argument("--headless", action="store_true", help="do not open a browser window")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    p = parser()
    args, extra = p.parse_known_args(argv)
    if args.command != "gui":
        if extra:
            p.error(f"unrecognized arguments: {' '.join(extra)}")
        p.print_help()
        return 0
    from .gui import launch
    opts = list(extra)
    if args.port is not None:
        opts += ["--server.port", str(args.port)]
    if args.headless:
        opts += ["--server.headless", "true"]
    return launch(opts)


if __name__ == "__main__":
    raise SystemExit(main())
