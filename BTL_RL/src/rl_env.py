"""Moi truong hoc tang cuong (RL) cho bai toan TSP Euclid.

Mo hinh hoa qua trinh xay tour thanh mot chuoi quyet dinh (MDP):
- State: toa do thanh pho, thanh pho hien tai, mask cac thanh pho da tham.
- Action: chon mot thanh pho chua tham lam diem ke tiep.
- Reward: am khoang cach moi buoc; o buoc cuoi tru them khoang cach quay ve
  thanh pho xuat phat. Vi vay toi da hoa tong reward tuong duong toi thieu hoa
  do dai tour.

Lop `TSPEnv` lam viec theo dang VECTOR (batch) de huan luyen RL nhanh tren CPU:
moi truong giu mot batch gom B instance cung so thanh pho n, va `step` nhan mot
batch B hanh dong cung luc. Truyen B = 1 se thanh moi truong single-instance.

Tat ca trang thai duoc giu duoi dang tensor torch de ghep truc tiep voi model.
Quy uoc mask: phan tu True nghia la thanh pho DA THAM (bi cam chon) - trung voi
quy uoc cua `model.TSPPointerNet`.
"""

from __future__ import annotations

import numpy as np
import torch


def batch_distance_matrix(coords: torch.Tensor) -> torch.Tensor:
    """Tinh ma tran khoang cach Euclid cho mot batch instance.

    Tham so:
        coords: tensor (B, n, 2) toa do.

    Tra ve:
        Tensor (B, n, n), phan tu [b, i, j] la khoang cach tu i den j o instance b.
    """
    # diff[b, i, j, :] = coords[b, i, :] - coords[b, j, :]
    diff = coords[:, :, None, :] - coords[:, None, :, :]
    return torch.sqrt((diff ** 2).sum(dim=-1) + 1e-12)


class TSPEnv:
    """Moi truong TSP dang vector cho hoc tang cuong.

    Cach dung dien hinh:
        env = TSPEnv(coords)            # coords: (B, n, 2)
        obs = env.reset(start=0)
        while not env.done:
            logits = policy(*obs ...)   # mask hanh dong khong hop le
            actions = chon_tu(logits)
            obs, reward, done = env.step(actions)
    """

    def __init__(self, coords, device: str = "cpu"):
        """Khoi tao moi truong tu toa do mot batch instance.

        Tham so:
            coords: mang/tensor (B, n, 2) hoac (n, 2). Neu la (n, 2) se tu them
                chieu batch B = 1.
            device: thiet bi tinh toan cho cac tensor trang thai.
        """
        coords_t = torch.as_tensor(coords, dtype=torch.float32, device=device)
        if coords_t.dim() == 2:
            coords_t = coords_t.unsqueeze(0)  # (n, 2) -> (1, n, 2)
        self.coords = coords_t
        self.device = device
        self.batch_size, self.n, _ = self.coords.shape
        # Tinh san ma tran khoang cach de tra reward nhanh.
        self.dist = batch_distance_matrix(self.coords)  # (B, n, n)

        # Cac truong trang thai duoc khoi tao trong reset().
        self.visited: torch.Tensor | None = None
        self.current: torch.Tensor | None = None
        self.start: torch.Tensor | None = None
        self.steps_taken: int = 0
        self._arange = torch.arange(self.batch_size, device=device)

    @property
    def done(self) -> bool:
        """True khi da chon du n thanh pho (con n-1 quyet dinh sau diem dau)."""
        return self.steps_taken >= self.n - 1

    def reset(self, start: int = 0):
        """Bat dau episode moi voi thanh pho xuat phat co dinh.

        Tham so:
            start: chi so thanh pho bat dau (chung cho ca batch).

        Tra ve:
            Observation: tuple (coords, current_idx, mask_visited) de dua vao policy.
        """
        self.visited = torch.zeros(
            (self.batch_size, self.n), dtype=torch.bool, device=self.device)
        self.current = torch.full(
            (self.batch_size,), start, dtype=torch.long, device=self.device)
        self.start = self.current.clone()
        self.visited[self._arange, self.current] = True
        self.steps_taken = 0
        return self._obs()

    def _obs(self):
        """Lay observation hien tai cho policy."""
        return self.coords, self.current, self.visited

    def action_mask(self) -> torch.Tensor:
        """Mask hanh dong: True = thanh pho da tham (khong duoc chon)."""
        return self.visited

    def step(self, actions: torch.Tensor):
        """Thuc hien mot buoc: ca batch chon thanh pho ke tiep.

        Tham so:
            actions: tensor (B,) chi so thanh pho duoc chon o moi instance.
                Gia su action hop le (chua tham); policy chiu trach nhiem mask.

        Tra ve:
            Tuple (obs, reward, done):
            - obs: observation moi.
            - reward: tensor (B,) phan thuong buoc nay (am khoang cach di chuyen,
              cong them am khoang cach quay ve start neu day la buoc cuoi).
            - done: bool, True neu episode ket thuc.
        """
        actions = torch.as_tensor(actions, dtype=torch.long, device=self.device)

        # Phan thuong = am khoang cach tu thanh pho hien tai toi thanh pho chon.
        step_dist = self.dist[self._arange, self.current, actions]
        reward = -step_dist

        # Cap nhat trang thai. Clone truoc khi sua de KHONG mutate in-place tensor
        # `visited` ma model da doc (masked_fill luu lai mask cho backward; sua
        # in-place se lam hong do thi gradient cua REINFORCE).
        self.visited = self.visited.clone()
        self.visited[self._arange, actions] = True
        self.current = actions
        self.steps_taken += 1

        # Neu da di het, them canh quay ve thanh pho xuat phat.
        if self.done:
            back = self.dist[self._arange, self.current, self.start]
            reward = reward - back

        return self._obs(), reward, self.done
