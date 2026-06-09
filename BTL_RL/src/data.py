"""Sinh du lieu cho bai toan TSP Euclid va doc file TSPLIB.

Bao gom:
- Sinh instance ngau nhien: toa do trong hinh vuong [0, 1] x [0, 1].
- Sinh nhieu instance cung luc (batch) cho train/test.
- Doc file TSPLIB dinh dang NODE_COORD_SECTION (vi du eil51, berlin52).

Quy uoc: moi instance la mang numpy (n, 2) toa do thanh pho.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def generate_instance(n: int, rng: np.random.Generator | None = None,
                      seed: int | None = None) -> np.ndarray:
    """Sinh mot instance TSP Euclid ngau nhien.

    Tham so:
        n: so thanh pho.
        rng: bo sinh so ngau nhien numpy (tuy chon).
        seed: seed de tao rng moi neu khong truyen `rng`.

    Tra ve:
        Mang (n, 2) toa do trong [0, 1] x [0, 1].
    """
    if rng is None:
        rng = np.random.default_rng(seed)
    return rng.random((n, 2))


def generate_dataset(num_instances: int, n: int,
                     rng: np.random.Generator | None = None,
                     seed: int | None = None) -> np.ndarray:
    """Sinh mot tap nhieu instance cung so thanh pho.

    Tham so:
        num_instances: so instance can sinh.
        n: so thanh pho moi instance.
        rng: bo sinh so ngau nhien (tuy chon).
        seed: seed tao rng moi neu khong truyen `rng`.

    Tra ve:
        Mang (num_instances, n, 2) toa do.
    """
    if rng is None:
        rng = np.random.default_rng(seed)
    return rng.random((num_instances, n, 2))


def split_dataset(data: np.ndarray, ratios=(0.8, 0.1, 0.1)):
    """Chia dataset thanh train/validation/test theo ty le.

    Tham so:
        data: mang (num_instances, n, 2).
        ratios: bo ba ty le (train, val, test), tong xap xi 1.0.

    Tra ve:
        Tuple (train, val, test) la cac mang con.
    """
    num = data.shape[0]
    r_train, r_val, _ = ratios
    n_train = int(num * r_train)
    n_val = int(num * r_val)
    train = data[:n_train]
    val = data[n_train:n_train + n_val]
    test = data[n_train + n_val:]
    return train, val, test


def read_tsplib(path: str | Path) -> np.ndarray:
    """Doc file TSPLIB co NODE_COORD_SECTION (vi du eil51, berlin52).

    Chi ho tro dinh dang toa do tuong minh (EUC_2D). Bo qua phan header
    va doc cac dong toa do cho den khi gap EOF hoac het section.

    Tham so:
        path: duong dan toi file .tsp.

    Tra ve:
        Mang (n, 2) toa do thanh pho theo dung thu tu node trong file.
    """
    path = Path(path)
    coords: list[list[float]] = []
    reading = False
    with path.open("r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            if line.startswith("NODE_COORD_SECTION"):
                reading = True
                continue
            if line in ("EOF", "DISPLAY_DATA_SECTION"):
                break
            if reading:
                parts = line.split()
                # Dinh dang: <index> <x> <y>; bo qua index, lay x va y.
                if len(parts) >= 3:
                    coords.append([float(parts[1]), float(parts[2])])
    if not coords:
        raise ValueError(
            f"Khong doc duoc toa do tu {path}. Kiem tra dinh dang TSPLIB.")
    return np.asarray(coords, dtype=np.float64)
