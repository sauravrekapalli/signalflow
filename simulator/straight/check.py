# SPDX-License-Identifier: EPL-2.0
# Copyright (c) 2026 Saurav Rekapalli
"""The repo's environment in SUMO against the C copy, step by step, under random choices: inputs, network answer and reward."""
import os; os.environ["VECLIB"] = "roll9.so"
import sys, tempfile, ctypes as C, numpy as np, torch
from pathlib import Path
from vecenv2 import Vec, lib, departures
from signalflow.approach_net import ApproachActorCritic
from signalflow.domain import TrainSeed
from signalflow.grid_env import GridEnv
from signalflow.observe import can_switch
from signalflow.scenarios import scenario_by_name
GREEN = int(os.environ.get("GREEN", "10")); P = C.c_void_p; lib.net5_set.argtypes = [C.c_int] * 3 + [P] * 7; lib.inputs_vec.argtypes = [P, C.c_int, C.c_int, P]; lib.answers_vec.argtypes = [P, C.c_int, P]
def go(N, dem, seed, secs, speeds):
    torch.manual_seed(seed); net = ApproachActorCritic((64, 128), neighbor_cells=True, lane_speeds=speeds); f = lambda x: np.ascontiguousarray(x.detach().numpy(), np.float32); torch.nn.init.normal_(net.policy_head.weight); e, h, p = net.actor.encoder, net.actor.head, net.policy_head.weight
    w = [f(e[0].weight.T), f(e[0].bias), f(e[2].weight.T), f(e[2].bias), f(h[0].weight.T), f(h[0].bias), f(p[1] - p[0])]; lib.roll_mode(5); lib.roll_speeds(int(speeds)); lib.net5_set(0, 64, 128, *[x.ctypes.data for x in w])
    v = Vec(N, 1, 1, 5); v.reset(0, *departures(N, dem, seed), drivers=(0., 0.)); rng = np.random.default_rng(seed); worst = [0., 0., 0.]; mine = np.zeros((N * N, net.obs_dim), np.float32); z = np.zeros(N * N, np.float32); seen = 0
    with tempfile.TemporaryDirectory() as d:
        env = GridEnv(scenario_by_name(f"grid_{N}x{N}-{dem}" + ("" if GREEN == 10 else f"-green{GREEN}")), demand_pool=(TrainSeed(seed),), neighbors=True, neighbor_phase=True, lane_cells=True, neighbor_cells=True, lane_speeds=speeds, decision_interval_s=1, work_dir=Path(d)); obs, _ = env.reset()
        for _ in range(secs):
            for j in range(N * N): lib.inputs_vec(v.buf, 0, j, mine[j].ctypes.data)
            theirs = np.stack([obs[x] for x in env.agents]); worst[0] = max(worst[0], float(abs(mine - theirs).max())); lib.answers_vec(v.buf, 0, z.ctypes.data)
            with torch.no_grad(): lg = net.policy_head(net.actor(torch.from_numpy(theirs))); t = ((lg[:, 1] - lg[:, 0]) * torch.from_numpy(theirs[:, 0] - theirs[:, 1])).numpy()
            may = can_switch(theirs); seen += may.sum(); worst[1] = max(worst[1], float(abs(t - z)[may].max(initial=0.)))
            lib.fs_vec_phase(v.buf, 1, v.ph.ctypes.data); want = np.where(rng.random(N * N) < .12, 1 - v.ph, v.ph).astype(np.uint8)
            r, _ = v.step((want ^ v.ph).astype(np.uint8)); obs, rew, *_ = env.step({x: int(want[i]) for i, x in enumerate(env.agents)}); worst[2] = max(worst[2], max(abs(r[0][i] - rew[x]) for i, x in enumerate(env.agents)))
        env.close()
    print(f"check {N}x{N} {dem} speeds={speeds}: largest difference in inputs {worst[0]:.1e}, network answer {worst[1]:.1e} ({seen} answers), reward {worst[2]:.1e}", flush=True); assert worst[0] < 1e-5 and worst[1] < 1e-4 and worst[2] < 1e-9, "the copy does not match SUMO here"
if __name__ == "__main__": go(2, "rush_ew", 3, 400, True); go(3, "balanced", 4, 300, True); go(2, "balanced", 5, 200, False)
