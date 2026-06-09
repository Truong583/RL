"""Cac thuat toan baseline heuristic cho TSP Euclid.

Bao gom:
- Nearest Neighbor: moi buoc chon thanh pho chua tham gan nhat.
- Nearest Neighbor nhieu diem bat dau: thu nhieu diem bat dau, lay tour tot nhat.
- 2-opt: cai thien tour da co bang cach dao nguoc cac doan.

Cac ham deu nhan ma tran khoang cach `dist` (n, n) de chay nhanh.
"""

from __future__ import annotations

import numpy as np

from .tsp import distance_matrix, tour_length


def nearest_neighbor(dist: np.ndarray, start: int = 0) -> list[int]:
    """Xay tour bang heuristic Nearest Neighbor tu mot diem bat dau.

    Tham so:
        dist: ma tran khoang cach (n, n).
        start: chi so thanh pho bat dau.

    Tra ve:
        Danh sach chi so thanh pho theo thu tu tham.
    """
    n = dist.shape[0]
    visited = np.zeros(n, dtype=bool)
    tour = [start]
    visited[start] = True
    current = start
    for _ in range(n - 1):
        # Lay khoang cach tu thanh pho hien tai toi moi thanh pho.
        d = dist[current].copy()
        # Chan cac thanh pho da tham bang vo cung de khong duoc chon.
        d[visited] = np.inf
        nxt = int(np.argmin(d))
        tour.append(nxt)
        visited[nxt] = True
        current = nxt
    return tour


def nearest_neighbor_multistart(dist: np.ndarray,
                                starts=None) -> tuple[list[int], float]:
    """Chay Nearest Neighbor tu nhieu diem bat dau, lay tour ngan nhat.

    Tham so:
        dist: ma tran khoang cach (n, n).
        starts: danh sach diem bat dau can thu; mac dinh thu tat ca thanh pho.

    Tra ve:
        Tuple (tour tot nhat, do dai tour tot nhat).
    """
    n = dist.shape[0]
    if starts is None:
        starts = range(n)
    best_tour = None
    best_len = np.inf
    for s in starts:
        tour = nearest_neighbor(dist, start=s)
        length = tour_length(tour, dist=dist)
        if length < best_len:
            best_len = length
            best_tour = tour
    return best_tour, float(best_len)


def two_opt(tour, dist: np.ndarray, max_iter: int = 1000) -> list[int]:
    """Cai thien tour bang thuat toan 2-opt.

    Lap qua cac cap canh, neu dao nguoc doan giua hai canh lam giam do dai
    thi nhan thay doi. Dung lai khi khong con cai thien hoac het so vong lap.

    Tham so:
        tour: tour ban dau (danh sach chi so).
        dist: ma tran khoang cach (n, n).
        max_iter: so vong quet toi da.

    Tra ve:
        Tour da duoc cai thien.
    """
    tour = list(tour)
    n = len(tour)
    improved = True
    it = 0
    while improved and it < max_iter:
        improved = False
        it += 1
        for i in range(n - 1):
            a, b = tour[i], tour[i + 1]
            for j in range(i + 2, n):
                # Canh thu hai (c, d); neu j la dinh cuoi thi d quay ve dau tour.
                c = tour[j]
                d = tour[(j + 1) % n]
                if i == 0 and (j + 1) % n == 0:
                    # Hai canh trung nhau (canh dau va canh dong tour), bo qua.
                    continue
                # So sanh tong do dai truoc va sau khi dao doan [i+1 .. j].
                before = dist[a, b] + dist[c, d]
                after = dist[a, c] + dist[b, d]
                if after + 1e-12 < before:
                    tour[i + 1:j + 1] = tour[i + 1:j + 1][::-1]
                    improved = True
    return tour


def nearest_neighbor_2opt(dist: np.ndarray,
                          start: int = 0) -> tuple[list[int], float]:
    """Ket hop Nearest Neighbor roi tinh chinh bang 2-opt.

    Tham so:
        dist: ma tran khoang cach (n, n).
        start: diem bat dau cho Nearest Neighbor.

    Tra ve:
        Tuple (tour, do dai tour).
    """
    tour = nearest_neighbor(dist, start=start)
    tour = two_opt(tour, dist)
    return tour, tour_length(tour, dist=dist)


def solve_nearest_neighbor(coords: np.ndarray,
                           start: int = 0) -> tuple[list[int], float]:
    """Tien ich: nhan toa do, tu tinh khoang cach roi chay Nearest Neighbor.

    Tham so:
        coords: mang (n, 2) toa do.
        start: diem bat dau.

    Tra ve:
        Tuple (tour, do dai tour).
    """
    dist = distance_matrix(coords)
    tour = nearest_neighbor(dist, start=start)
    return tour, tour_length(tour, dist=dist)
