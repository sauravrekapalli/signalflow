# SPDX-License-Identifier: EPL-2.0
# Copyright (c) 2026 Saurav Rekapalli
"""A trained checkpoint of this folder as a network file for the repository's StreetPolicy: export_repo.py CKPT OUT"""
import sys
from pathlib import Path

from net import load, mask_of

from signalflow.street_policy import StreetNet, StreetPolicy

trained = load(sys.argv[1])
assert trained.mask == mask_of(("split", "dist", "bins", "outfar", "sig2", "flow", "habit")), "StreetPolicy has other inputs"
net = StreetNet(trained.e, trained.h)
net.load_state_dict(trained.state_dict())
StreetPolicy(net).save(Path(sys.argv[2]))
print("saved", sys.argv[2])
