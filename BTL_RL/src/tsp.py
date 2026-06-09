"""Cac ham co ban cho bai toan TSP Euclid.

Bao gom:
- Tinh ma tran khoang cach Euclid.
- Tinh tong do dai mot tour.
- Kiem tra tour co hop le hay khong.
- Ve tour bang matplotlib.

Quy uoc:
- `coords` la mang numpy hinh dang (n, 2), moi hang la toa do (x, y) cua mot thanh pho.
- `tour` la danh sach/mang chi so thanh pho theo thu tu tham, vi du [0, 3, 1, 2].
  Tour duoc hieu la chu trinh kin: sau thanh pho cuoi se quay ve thanh pho dau.
"""

from __future__ import annotations

import numpy as np


def distance_matrix(coords: np.ndarray) -> np.ndarray:
    """Tinh ma tran khoang cach Euclid giua moi cap thanh pho.

    Tham so:
        coords: mang (n, 2) chua toa do cac thanh pho.

    Tra ve:
        Mang (n, n) voi phan tu [i, j] la khoang cach Euclid tu i den j.
    """
    coords = np.asarray(coords, dtype=np.float64)
    # Dung broadcasting: hieu toa do theo tung chieu roi lay chuan L2.
    diff = coords[:, None, :] - coords[None, :, :]
    return np.sqrt((diff ** 2).sum(axis=-1))


def tour_length(tour, coords: np.ndarray | None = None,
                dist: np.ndarray | None = None) -> float:
    """Tinh tong do dai mot tour (chu trinh kin).

    Co the truyen vao `coords` de tu tinh khoang cach, hoac truyen san
    ma tran khoang cach `dist` de chay nhanh hon khi goi nhieu lan.

    Tham so:
        tour: danh sach chi so thanh pho theo thu tu tham.
        coords: mang (n, 2) toa do, dung neu khong co `dist`.
        dist: ma tran khoang cach (n, n) tinh san (uu tien dung neu co).

    Tra ve:
        Tong do dai cac canh, ke ca canh quay ve thanh pho dau.
    """
    tour = np.asarray(tour, dtype=np.int64)
    if dist is None:
        if coords is None:
            raise ValueError("Can truyen `coords` hoac `dist`.")
        dist = distance_matrix(coords)
    # Canh tu thanh pho hien tai sang thanh pho ke tiep, vong lai dau bang roll.
    nxt = np.roll(tour, -1)
    return float(dist[tour, nxt].sum())


def is_valid_tour(tour, n: int) -> bool:
    """Kiem tra tour co di qua moi thanh pho dung mot lan hay khong.

    Tham so:
        tour: danh sach chi so thanh pho.
        n: so thanh pho ky vong.

    Tra ve:
        True neu tour la mot hoan vi cua 0..n-1, nguoc lai False.
    """
    tour = np.asarray(tour, dtype=np.int64)
    if tour.shape[0] != n:
        return False
    # Moi thanh pho 0..n-1 phai xuat hien dung mot lan.
    return bool(np.array_equal(np.sort(tour), np.arange(n)))


def plot_tour(coords: np.ndarray, tour, title: str | None = None,
              ax=None, show: bool = False):
    """Ve mot tour TSP bang matplotlib.

    Tham so:
        coords: mang (n, 2) toa do thanh pho.
        tour: danh sach chi so thanh pho theo thu tu tham.
        title: tieu de cho hinh (tuy chon).
        ax: matplotlib Axes co san (tuy chon); neu None se tao moi.
        show: neu True se goi plt.show() ngay.

    Tra ve:
        Doi tuong Axes da ve.
    """
    import matplotlib.pyplot as plt

    coords = np.asarray(coords, dtype=np.float64)
    tour = np.asarray(tour, dtype=np.int64)

    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6))

    # Noi cac thanh pho theo thu tu tour, them lai diem dau de khep kin chu trinh.
    closed = np.concatenate([tour, tour[:1]])
    path = coords[closed]
    ax.plot(path[:, 0], path[:, 1], "-", color="tab:blue", linewidth=1.0, zorder=1)
    ax.scatter(coords[:, 0], coords[:, 1], color="tab:red", s=30, zorder=2)

    # Danh dau thanh pho bat dau cho de nhin.
    start = coords[tour[0]]
    ax.scatter([start[0]], [start[1]], color="tab:green", s=80,
               marker="*", zorder=3, label="bat dau")

    if title is not None:
        length = tour_length(tour, coords=coords)
        ax.set_title(f"{title} (do dai = {length:.4f})")
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="best")

    if show:
        plt.show()
    return ax
