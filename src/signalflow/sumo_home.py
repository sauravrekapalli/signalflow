"""Locate the SUMO binaries shipped in the eclipse-sumo wheel.

The wheel does not install ``traci`` as a normal dependency. SUMO expects
``SUMO_HOME/tools`` on ``sys.path``. SignalFlow always points ``SUMO_HOME`` at
this wheel so a different SUMO on the machine cannot change the runs.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def load_sumo_tools() -> str:
    import sumo

    home = sumo.SUMO_HOME
    os.environ["SUMO_HOME"] = home
    tools = str(Path(home) / "tools")
    if tools not in sys.path:
        sys.path.insert(0, tools)
    return home


def binary(name: str) -> str:
    home = load_sumo_tools()
    path = Path(home) / "bin" / name
    if not path.is_file():
        raise RuntimeError(f"SUMO binary is missing: {path}")
    return str(path)
