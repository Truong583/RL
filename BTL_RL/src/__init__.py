"""Goi src: giai bai toan TSP Euclid bang baseline, hoc bat chuoc va hoc tang cuong.

Cac module:
- tsp:       ham co ban (khoang cach, do dai tour, kiem tra hop le, ve tour).
- data:      sinh instance ngau nhien va doc file TSPLIB.
- baseline:  Nearest Neighbor, multistart, 2-opt.
- model:     mang pointer-style dung chung cho imitation va RL.
- imitation: pipeline hoc bat chuoc (behavior cloning).
- rl_env:    moi truong TSP dang Gym (reset/step/mask) cho hoc tang cuong.
- rl_train:  huan luyen policy bang REINFORCE voi baseline greedy-rollout.
- evaluate:  danh gia va so sanh cac phuong phap, ve bang/bieu do.
"""

from __future__ import annotations

from .tsp import distance_matrix, tour_length, is_valid_tour, plot_tour
from .data import (
    generate_instance,
    generate_dataset,
    split_dataset,
    read_tsplib,
)
from .baseline import (
    nearest_neighbor,
    nearest_neighbor_multistart,
    two_opt,
    nearest_neighbor_2opt,
    solve_nearest_neighbor,
)

__all__ = [
    "distance_matrix",
    "tour_length",
    "is_valid_tour",
    "plot_tour",
    "generate_instance",
    "generate_dataset",
    "split_dataset",
    "read_tsplib",
    "nearest_neighbor",
    "nearest_neighbor_multistart",
    "two_opt",
    "nearest_neighbor_2opt",
    "solve_nearest_neighbor",
]
