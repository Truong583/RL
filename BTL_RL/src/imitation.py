"""Pipeline imitation learning cho TSP Euclid.

Y tuong tong the:
1. Dung mot expert (Nearest Neighbor, hoac NN + 2-opt) de sinh tour mau.
2. Tu moi tour expert, tach thanh chuoi cac quyet dinh: o trang thai hien tai
   (thanh pho hien tai + tap thanh pho da tham), expert chon thanh pho nao tiep theo.
3. Train model du doan thanh pho tiep theo bang cross entropy (behavior cloning).
4. Khi suy dien, decode tour bang cach lap: tu thanh pho dau, lien tuc chon
   thanh pho theo model (greedy argmax hoac sampling) cho den khi du n thanh pho.

Cac ham chinh:
- build_expert_dataset: sinh du lieu (state -> action) tu expert.
- train: train model bang cross entropy.
- decode_tour: sinh tour tu model da train cho mot instance.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from .baseline import nearest_neighbor, nearest_neighbor_2opt
from .model import TSPPointerNet
from .tsp import distance_matrix, tour_length


@dataclass
class ExpertSample:
    """Mot mau hanh dong expert tai mot buoc xay tour.

    Thuoc tinh:
        coords: (n, 2) toa do cua instance.
        current: chi so thanh pho hien tai.
        visited: mang bool (n,) danh dau thanh pho da tham (truoc khi chon).
        action: chi so thanh pho expert chon tiep theo.
    """
    coords: np.ndarray
    current: int
    visited: np.ndarray
    action: int


def expert_tour(coords: np.ndarray, use_2opt: bool = False) -> list[int]:
    """Sinh tour expert cho mot instance.

    Tham so:
        coords: (n, 2) toa do.
        use_2opt: neu True dung Nearest Neighbor + 2-opt lam expert manh hon.

    Tra ve:
        Tour expert (danh sach chi so).
    """
    dist = distance_matrix(coords)
    if use_2opt:
        tour, _ = nearest_neighbor_2opt(dist, start=0)
        return tour
    return nearest_neighbor(dist, start=0)


def tour_to_samples(coords: np.ndarray, tour: list[int]) -> list[ExpertSample]:
    """Tach mot tour expert thanh cac mau (state -> action).

    Voi tour [t0, t1, ..., t_{n-1}], moi buoc i (tu 0 den n-2) tao mot mau:
    dang o thanh pho t_i, da tham {t0..t_i}, expert chon t_{i+1}.

    Tham so:
        coords: (n, 2) toa do.
        tour: tour expert.

    Tra ve:
        Danh sach ExpertSample.
    """
    n = len(tour)
    samples = []
    visited = np.zeros(n, dtype=bool)
    visited[tour[0]] = True
    for i in range(n - 1):
        current = tour[i]
        action = tour[i + 1]
        samples.append(ExpertSample(
            coords=coords,
            current=current,
            visited=visited.copy(),
            action=action,
        ))
        visited[action] = True
    return samples


def build_expert_dataset(dataset: np.ndarray,
                         use_2opt: bool = False) -> list[ExpertSample]:
    """Sinh toan bo mau expert tu mot tap instance cung kich thuoc.

    Tham so:
        dataset: (num_instances, n, 2) toa do.
        use_2opt: co dung 2-opt cho expert hay khong.

    Tra ve:
        Danh sach ExpertSample gop tu tat ca instance.
    """
    all_samples: list[ExpertSample] = []
    for coords in dataset:
        tour = expert_tour(coords, use_2opt=use_2opt)
        all_samples.extend(tour_to_samples(coords, tour))
    return all_samples


def _samples_to_tensors(samples: list[ExpertSample]):
    """Chuyen danh sach ExpertSample sang cac tensor de train.

    Gia dinh moi mau cung so thanh pho n (dataset sinh cung kich thuoc).

    Tra ve:
        Tuple tensor (coords, current, mask_visited, action).
    """
    coords = torch.tensor(
        np.stack([s.coords for s in samples]), dtype=torch.float32)
    current = torch.tensor(
        np.array([s.current for s in samples]), dtype=torch.long)
    mask = torch.tensor(
        np.stack([s.visited for s in samples]), dtype=torch.bool)
    action = torch.tensor(
        np.array([s.action for s in samples]), dtype=torch.long)
    return coords, current, mask, action


def train(samples: list[ExpertSample], hidden_dim: int = 128,
          num_layers: int = 2, epochs: int = 20, batch_size: int = 64,
          lr: float = 1e-3, device: str = "cpu",
          verbose: bool = True) -> TSPPointerNet:
    """Train model imitation learning bang cross entropy (behavior cloning).

    Tham so:
        samples: danh sach mau expert (state -> action).
        hidden_dim: so chieu an cua model.
        num_layers: so lop encoder.
        epochs: so epoch train.
        batch_size: kich thuoc batch.
        lr: learning rate.
        device: "cpu" hoac "cuda".
        verbose: in loss moi epoch hay khong.

    Tra ve:
        Model TSPPointerNet da train.
    """
    coords, current, mask, action = _samples_to_tensors(samples)
    loader = DataLoader(
        TensorDataset(coords, current, mask, action),
        batch_size=batch_size, shuffle=True)

    model = TSPPointerNet(hidden_dim=hidden_dim, num_layers=num_layers).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        total = 0
        for b_coords, b_current, b_mask, b_action in loader:
            b_coords = b_coords.to(device)
            b_current = b_current.to(device)
            b_mask = b_mask.to(device)
            b_action = b_action.to(device)

            logits = model(b_coords, b_current, b_mask)
            # Cross entropy giua phan bo du doan va hanh dong expert.
            loss = F.cross_entropy(logits, b_action)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * b_coords.shape[0]
            total += b_coords.shape[0]
        if verbose:
            print(f"Epoch {epoch + 1}/{epochs} - loss = {total_loss / total:.4f}")
    return model


@torch.no_grad()
def decode_tour(model: TSPPointerNet, coords: np.ndarray, start: int = 0,
                greedy: bool = True, device: str = "cpu") -> list[int]:
    """Sinh tour tu model da train cho mot instance.

    Lap tu thanh pho bat dau, moi buoc chon thanh pho tiep theo theo logit
    cua model (chi trong cac thanh pho chua tham), cho den khi du n thanh pho.

    Tham so:
        model: model da train.
        coords: (n, 2) toa do instance.
        start: thanh pho bat dau.
        greedy: True dung argmax, False dung sampling theo softmax.
        device: thiet bi tinh toan.

    Tra ve:
        Tour (danh sach chi so) di qua moi thanh pho dung mot lan.
    """
    model.eval()
    n = coords.shape[0]
    coords_t = torch.tensor(coords, dtype=torch.float32, device=device).unsqueeze(0)
    # Tinh san dac trung thanh pho de khong phai ma hoa lai moi buoc.
    node_embed = model.encode(coords_t)

    visited = np.zeros(n, dtype=bool)
    visited[start] = True
    tour = [start]
    current = start

    for _ in range(n - 1):
        mask = torch.tensor(visited, dtype=torch.bool, device=device).unsqueeze(0)
        current_t = torch.tensor([current], dtype=torch.long, device=device)
        logits = model(coords_t, current_t, mask, node_embed=node_embed)

        if greedy:
            nxt = int(torch.argmax(logits, dim=-1).item())
        else:
            probs = F.softmax(logits, dim=-1)
            nxt = int(torch.multinomial(probs, num_samples=1).item())

        tour.append(nxt)
        visited[nxt] = True
        current = nxt

    return tour


def evaluate_model(model: TSPPointerNet, dataset: np.ndarray,
                   greedy: bool = True, device: str = "cpu") -> float:
    """Tinh do dai tour trung binh cua model tren mot tap instance.

    Tham so:
        model: model da train.
        dataset: (num_instances, n, 2) toa do.
        greedy: cach decode (argmax hoac sampling).
        device: thiet bi tinh toan.

    Tra ve:
        Do dai tour trung binh.
    """
    lengths = []
    for coords in dataset:
        tour = decode_tour(model, coords, greedy=greedy, device=device)
        lengths.append(tour_length(tour, coords=coords))
    return float(np.mean(lengths))
