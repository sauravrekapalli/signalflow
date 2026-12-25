# SPDX-License-Identifier: EPL-2.0
# Copyright (c) 2026 Saurav Rekapalli
"""Networks of nx x ny lights with 200 m streets, as SUMO builds them for the project, and the dump the fast simulator reads.
SF_SUMO is a SUMO 1.29 built from source after dump_patch.py. The dumps are in nets/, so this is only needed to make them again."""
import os, subprocess, sys; from pathlib import Path; from signalflow.sumo_home import binary
SUMO = os.environ["SF_SUMO"]
for nx in (2, 3, 4):
    for ny in (2, 3, 4):
        x = Path(f"nets/{nx}x{ny}.net.xml"); ids = ",".join(f"{chr(65 + c)}{r}" for c in range(nx) for r in range(ny))
        subprocess.run([binary("netgenerate"), "--grid", "--grid.x-number", str(nx), "--grid.y-number", str(ny), "--grid.length", "200", "--grid.attach-length", "200", "--default.lanenumber", "1", "--tls.set", ids, "--tls.green.time", "30", "--tls.yellow.time", "4", "--no-turnarounds", "true", "--output-file", str(x)], check=True, capture_output=True)
        r = subprocess.run([SUMO, "-n", str(x), "--end", "1", "--no-step-log", "true", "--xml-validation", "never"], env=dict(os.environ, SF_DUMP=f"nets/{nx}x{ny}.dump"), capture_output=True, text=True); print(nx, ny, len(Path(f"nets/{nx}x{ny}.dump").read_text().splitlines()), r.stderr[-200:])
