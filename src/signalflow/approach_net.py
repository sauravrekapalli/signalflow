"""A grid actor-critic that reads every approach with the same weights.

``ActorCritic`` takes the observation as one flat list, so what it learns about
northbound cars does not carry over to eastbound cars. Here one encoder reads one
approach at a time: its cells, its density and queue, and the signals ahead of it and
behind it, written as "green for me" and "green for the cross street". With neighbor
cells it also reads the street ahead and the cross streets at both signals. The two directions
of a street are added, the green street goes before the red one, and the head sees those
two sums. Turning the grid by a quarter turns the answer with it and changes nothing else.
"""

from __future__ import annotations

import torch
from torch import nn

from signalflow.observe import (
    CELL_OBS_DIM,
    DENSITY_START,
    GREEN_ELAPSED,
    GRID_OBS_DIM,
    IN_TRANSITION,
    MIN_GREEN,
    N_APPROACHES,
    N_CELLS,
    N_STREET_CELLS,
    NEIGHBOR_CELL_OBS_DIM,
    PHASE_EW,
    PHASE_NS,
    PHASE_OBS_DIM,
    QUEUE_START,
    SIGNAL_DIM,
    grid_obs_dim,
)
from signalflow.ppo_scratch import ActorCritic, _mlp

_LIGHT = (MIN_GREEN, IN_TRANSITION, GREEN_ELAPSED)


class ApproachBody(nn.Module):
    """Hidden layers of ``ApproachActorCritic``. ``hidden`` is the encoder and the head width."""

    def __init__(
        self, hidden: tuple[int, int], *, signed: bool, neighbor_cells: bool, lane_speeds: bool
    ) -> None:
        super().__init__()
        encoder, head = hidden
        inputs = N_CELLS + 2 + 2 * SIGNAL_DIM + (3 * N_STREET_CELLS if neighbor_cells else 0)
        inputs += N_CELLS if lane_speeds else 0
        self.encoder, width = _mlp(inputs, (encoder, encoder))
        self.head, _width = _mlp(2 * width + len(_LIGHT), (head,))
        self.signed = signed
        self.neighbor_cells = neighbor_cells
        self.lane_speeds = lane_speeds

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        # Approaches and neighbors are in north, east, south, west order of travel.
        by_approach = (*obs.shape[:-1], N_APPROACHES, -1)
        cells = obs[..., PHASE_OBS_DIM:CELL_OBS_DIM].reshape(by_approach)
        density = obs[..., DENSITY_START:QUEUE_START].reshape(by_approach)
        queue = obs[..., QUEUE_START:GREEN_ELAPSED].reshape(by_approach)
        signal = obs[..., GRID_OBS_DIM:PHASE_OBS_DIM].reshape(by_approach)
        # A signal is (NS, EW, yellow, elapsed). East and west traffic reads EW as its own green.
        east_west = torch.arange(N_APPROACHES).remainder(2).bool().unsqueeze(-1)
        ahead = torch.where(east_west, signal[..., [1, 0, 2, 3]], signal)
        # The cars of an approach come from the neighbor opposite to their direction of travel.
        behind = ahead[..., [2, 3, 0, 1], :]
        inputs = [cells, density, queue, ahead, behind]
        if self.neighbor_cells:
            inputs += self._streets(obs[..., CELL_OBS_DIM:NEIGHBOR_CELL_OBS_DIM])
        if self.lane_speeds:
            inputs.append(obs[..., NEIGHBOR_CELL_OBS_DIM:].reshape(by_approach))
        read = self.encoder(torch.cat(inputs, dim=-1))
        ns_street = read[..., 0, :] + read[..., 2, :]
        ew_street = read[..., 1, :] + read[..., 3, :]
        ns, ew = obs[..., PHASE_NS : PHASE_NS + 1], obs[..., PHASE_EW : PHASE_EW + 1]
        green = ns * ns_street + ew * ew_street
        red = ns * ew_street + ew * ns_street
        latent = self.head(torch.cat([green, red, obs[..., _LIGHT]], dim=-1))
        # The actions name a phase. "Leave this green" is EW under NS and NS under EW.
        return latent * (ns - ew) if self.signed else latent

    @staticmethod
    def _streets(obs: torch.Tensor) -> list[torch.Tensor]:
        """Per approach: the street ahead, then the cross streets at the signal ahead and behind."""

        # First the neighbor, then its approach, both in north, east, south, west order.
        streets = obs.reshape(*obs.shape[:-1], N_APPROACHES, N_APPROACHES, N_STREET_CELLS)
        travel = torch.arange(N_APPROACHES)
        left, right = (travel + 3) % N_APPROACHES, (travel + 1) % N_APPROACHES
        back = (travel + 2) % N_APPROACHES
        return [
            streets[..., travel, travel, :],
            streets[..., travel, left, :] + streets[..., travel, right, :],
            streets[..., back, left, :] + streets[..., back, right, :],
        ]


class ApproachActorCritic(ActorCritic):
    """``ActorCritic`` with both bodies replaced. The observation needs the lane cells."""

    def __init__(
        self, hidden: tuple[int, int], *, neighbor_cells: bool = False, lane_speeds: bool = False
    ) -> None:
        super().__init__(grid_obs_dim(True, True, True, neighbor_cells, lane_speeds), 2, hidden)
        blocks = {"neighbor_cells": neighbor_cells, "lane_speeds": lane_speeds}
        self.actor = ApproachBody(hidden, signed=True, **blocks)
        self.critic = ApproachBody(hidden, signed=False, **blocks)
        # A bias would be a standing preference for one compass direction.
        self.policy_head.register_parameter("bias", None)
