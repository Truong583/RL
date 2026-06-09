"""Danh gia va so sanh cac phuong phap giai TSP Euclid.

Module nay cung cap cac tien ich dung chung cho phan thuc nghiem:
- Do do dai tour va thoi gian chay cua mot phuong phap bat ky.
- Tinh ty le chenh lech (gap) so voi mot moc tham chieu (baseline hoac best-known).
- Ve bieu do cot so sanh do dai tour theo so thanh pho.
- Ve bieu do duong so sanh gap.
- Ve luoi hinh tour mau cua nhieu phuong phap tren cung mot instance.
- Ghi bang ket qua ra file CSV.

Quy uoc: moi "phuong phap" duoc bieu dien bang mot ham `solver(coords) -> tour`,
nho vay cach do thoi gian va do dai la thong nhat cho ca baseline, imitation va RL.
"""

from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")  # backend khong can man hinh, hop voi chay script.
import matplotlib.pyplot as plt

from .tsp import tour_length, is_valid_tour, plot_tour


def solve_and_time(solver, coords: np.ndarray):
    """Chay mot phuong phap tren mot instance va do thoi gian.

    Tham so:
        solver: ham nhan `coords` (n, 2) va tra ve tour (danh sach chi so).
        coords: toa do instance (n, 2).

    Tra ve:
        Tuple (tour, do dai tour, thoi gian chay giay).
    """
    t0 = time.perf_counter()
    tour = solver(coords)
    elapsed = time.perf_counter() - t0
    length = tour_length(tour, coords=coords)
    return tour, length, elapsed


def evaluate_method(solver, dataset: np.ndarray) -> dict:
    """Danh gia mot phuong phap tren mot tap instance cung kich thuoc.

    Tham so:
        solver: ham `coords -> tour`.
        dataset: (m, n, 2) gom m instance, moi instance n thanh pho.

    Tra ve:
        Dict gom:
        - lengths: mang (m,) do dai tour tung instance.
        - times: mang (m,) thoi gian chay tung instance.
        - mean_length, std_length: trung binh va do lech chuan do dai.
        - mean_time: thoi gian chay trung binh.
        - valid_rate: ty le tour hop le (di qua moi thanh pho dung mot lan).
    """
    n = dataset.shape[1]
    lengths, times = [], []
    n_valid = 0
    for coords in dataset:
        tour, length, elapsed = solve_and_time(solver, coords)
        if is_valid_tour(tour, n):
            n_valid += 1
        lengths.append(length)
        times.append(elapsed)
    lengths = np.asarray(lengths, dtype=np.float64)
    times = np.asarray(times, dtype=np.float64)
    return {
        "lengths": lengths,
        "times": times,
        "mean_length": float(lengths.mean()),
        "std_length": float(lengths.std()),
        "mean_time": float(times.mean()),
        "valid_rate": n_valid / len(dataset),
    }


def compute_gap(length: float, reference: float) -> float:
    """Tinh ty le chenh lech phan tram so voi moc tham chieu.

    gap = (length - reference) / reference * 100.

    Tham so:
        length: do dai tour cua phuong phap dang xet.
        reference: do dai tham chieu (baseline hoac best-known).

    Tra ve:
        Gap tinh theo phan tram (co the am neu tot hon tham chieu).
    """
    if reference == 0:
        return float("nan")
    return (length - reference) / reference * 100.0


def save_results_csv(rows: list[dict], path: str | Path,
                     fieldnames: list[str] | None = None) -> None:
    """Ghi danh sach ban ghi ket qua ra file CSV.

    Tham so:
        rows: danh sach dict, moi dict la mot dong ket qua.
        path: duong dan file CSV dau ra.
        fieldnames: thu tu cot (tuy chon); mac dinh lay tu khoa cua dong dau.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def plot_length_comparison(n_values: list[int],
                           method_lengths: dict[str, list[float]],
                           save_path: str | Path,
                           title: str = "So sanh do dai tour trung binh") -> None:
    """Ve bieu do cot nhom so sanh do dai tour trung binh theo so thanh pho.

    Tham so:
        n_values: danh sach so thanh pho (truc x), vi du [20, 30, 40, 50].
        method_lengths: dict {ten phuong phap: [do dai trung binh theo tung n]}.
        save_path: noi luu hinh.
        title: tieu de bieu do.
    """
    methods = list(method_lengths.keys())
    x = np.arange(len(n_values))
    num_methods = len(methods)
    width = 0.8 / max(num_methods, 1)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    for i, method in enumerate(methods):
        offset = (i - (num_methods - 1) / 2) * width
        ax.bar(x + offset, method_lengths[method], width, label=method)

    ax.set_xlabel("So thanh pho (n)")
    ax.set_ylabel("Do dai tour trung binh")
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels([str(n) for n in n_values])
    ax.legend(loc="best")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    _save(fig, save_path)


def plot_gap_comparison(n_values: list[int],
                        method_gaps: dict[str, list[float]],
                        save_path: str | Path,
                        title: str = "Gap (%) so voi baseline theo so thanh pho"
                        ) -> None:
    """Ve bieu do duong so sanh gap (%) cua cac phuong phap theo so thanh pho.

    Tham so:
        n_values: danh sach so thanh pho (truc x).
        method_gaps: dict {ten phuong phap: [gap % theo tung n]}.
        save_path: noi luu hinh.
        title: tieu de bieu do.
    """
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for method, gaps in method_gaps.items():
        ax.plot(n_values, gaps, marker="o", label=method)

    ax.axhline(0.0, color="gray", linewidth=0.8, linestyle="--")
    ax.set_xlabel("So thanh pho (n)")
    ax.set_ylabel("Gap (%)")
    ax.set_title(title)
    ax.set_xticks(n_values)
    ax.legend(loc="best")
    ax.grid(linestyle="--", alpha=0.4)
    fig.tight_layout()
    _save(fig, save_path)


def plot_sample_tours(coords: np.ndarray, tours: dict[str, list[int]],
                      save_path: str | Path,
                      suptitle: str | None = None) -> None:
    """Ve luoi hinh tour cua nhieu phuong phap tren cung mot instance.

    Tham so:
        coords: (n, 2) toa do instance.
        tours: dict {ten phuong phap: tour}.
        save_path: noi luu hinh.
        suptitle: tieu de chung cho ca hinh (tuy chon).
    """
    methods = list(tours.keys())
    k = len(methods)
    cols = min(k, 3)
    rows = (k + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 5 * rows),
                             squeeze=False)

    for idx, method in enumerate(methods):
        r, c = divmod(idx, cols)
        plot_tour(coords, tours[method], title=method, ax=axes[r][c])

    # An cac o thua neu so phuong phap khong day luoi.
    for idx in range(k, rows * cols):
        r, c = divmod(idx, cols)
        axes[r][c].axis("off")

    if suptitle:
        fig.suptitle(suptitle, fontsize=14)
    fig.tight_layout()
    _save(fig, save_path)


def _save(fig, save_path: str | Path) -> None:
    """Luu hinh xuong dia va dong figure de giai phong bo nho."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
