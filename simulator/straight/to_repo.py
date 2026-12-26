# SPDX-License-Identifier: EPL-2.0
# Copyright (c) 2026 Saurav Rekapalli
"""Write a checkpoint trained on the fast copy as a checkpoint of the patched repo. to_repo.py IN.pt OUT_DIR SEED [final|best]"""
import sys, json, torch
from dataclasses import asdict
from pathlib import Path
from signalflow.approach_net import ApproachActorCritic
from signalflow.ppo_grid import GridOptions, GridPolicy
from signalflow.scenarios import junction_ids, scenario_by_name
def convert(src, out, seed, which="final"):
    d = torch.load(src, weights_only=False); c = d["cfg"]; assert c["net"] == "repo" and c["act"] == "tanh"; nb = c["mode"] == 5; sp = bool(c.get("speeds", 0)); assert c.get("speeds", 0) < 2, "the patch has one speed channel"
    net = ApproachActorCritic(tuple(c["hidden"]), neighbor_cells=nb, lane_speeds=sp); net.load_state_dict({k[2:]: v for k, v in d[which].items()}); agents = junction_ids(scenario_by_name("grid_2x2-balanced").layout)
    p = GridPolicy(dict.fromkeys(agents, net), shared=True, neighbors=True, neighbor_phase=True, lane_cells=True, neighbor_cells=nb, lane_speeds=sp); out = Path(out); out.mkdir(parents=True, exist_ok=True); p.save(out / f"seed-{seed}.pt")
    side = dict(algorithm="ppo_neighbors", algorithm_seed=seed, decision_interval_s=1, demand_pool=[], hyperparameters=dict(neighbors=True, shared=True, net_arch=list(c["hidden"]), reward="time_loss"), neighbors=True, observation_dim=net.obs_dim,
        options=asdict(GridOptions(neighbor_phase=True, skip_forced=True, neighbor_reward=.5, lane_cells=True, neighbor_cells=nb, lane_speeds=sp, approach_net=True)), scenario="grid_2x2-balanced", schema=1, shared=True, total_timesteps=0,
        trained_on="fast copy, balanced, rush and shifting demand", source=Path(src).name, comparison_training=c.get("exact"))
    (out / f"seed-{seed}.json").write_text(json.dumps(side, indent=2, sort_keys=True) + "\n"); return out / f"seed-{seed}.pt"
if __name__ == "__main__": print(convert(sys.argv[1], sys.argv[2], int(sys.argv[3]), *sys.argv[4:]))
