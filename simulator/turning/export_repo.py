# SPDX-License-Identifier: EPL-2.0
# Copyright (c) 2026 Saurav Rekapalli
"""A trained checkpoint of this folder as a network file for the repository's ApproachPolicy: export_repo.py CKPT OUT"""
import sys; from pathlib import Path; from env import *; from signalflow.approach_policy import ApproachNet, ApproachPolicy
old, cfg = load(sys.argv[1]); names = dict(e1="e1", e2="e2", g="served", s="facing", x="crossing", l="change", o="score"); net = ApproachNet(*old.hidden, hold=old.hold)
net.load_state_dict({f"{names[k.split('.')[0]]}.{k.split('.')[1]}": v for k, v in old.a.state_dict().items()}); ApproachPolicy(net).save(Path(sys.argv[2])); print("saved", sys.argv[2], net.sizes, net.hold)
