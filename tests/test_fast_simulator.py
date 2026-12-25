import platform
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SIMULATOR = Path(__file__).parents[1] / "simulator"

pytestmark = pytest.mark.skipif(
    shutil.which("gcc") is None or (platform.system(), platform.machine()) != ("Linux", "x86_64"),
    reason="the fast simulator is built with gcc on 64-bit Linux",
)


@pytest.mark.parametrize(
    "check", [("straight", "check.py"), ("turning", "pipcheck.py", "2")], ids=lambda c: c[0]
)
def test_fast_simulator_agrees_with_sumo(check: tuple[str, ...], tmp_path: Path) -> None:
    folder, script, *arguments = check
    built = shutil.copytree(SIMULATOR / folder, tmp_path / folder)
    subprocess.run(["sh", "build.sh"], cwd=built, check=True)
    # Each script compares the copy with SUMO and fails when they differ.
    subprocess.run([sys.executable, script, *arguments], cwd=built, check=True)
