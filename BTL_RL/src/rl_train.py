"""Huan luyen policy cho TSP bang REINFORCE (policy gradient).

Y tuong:
1. Dung chung mang `TSPPointerNet` voi phan imitation learning, nho vay co the
   so sanh cong bang giua hai huong tiep can tren cung kien truc.
2. Voi moi batch instance ngau nhien, ta cho policy "lan" (rollout) xay tour
   bang cach lay mau hanh dong theo phan bo softmax, dong thoi ghi lai log-xac-suat
   cua tung hanh dong.
3. Tong reward cua mot tour (am do dai tour) la tin hieu hoc.
4. De giam phuong sai, dung BASELINE greedy-rollout (self-critical): chay lai
   chinh policy o che do tham (argmax) de lay mot tour "tham chieu". Loi the
   (advantage) = reward_mau - reward_tham.
5. Cap nhat tham so theo cong thuc REINFORCE:
       loss = - E[ advantage * sum(log pi(a_t | s_t)) ]
   Co the them mot luong nho entropy de khuyen khich kham pha.

Cac ham chinh:
- rollout:         chay mot episode (batch) tren moi truong, tra reward va log-prob.
- train_reinforce: vong huan luyen chinh, sinh instance ngau nhien moi batch.
- evaluate_policy: do dai tour trung binh khi decode tham (argmax) tren tap test.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .data import generate_dataset
from .model import TSPPointerNet
from .rl_env import TSPEnv
from .tsp import tour_length


def rollout(model: TSPPointerNet, env: TSPEnv, start: int = 0,
            greedy: bool = False):
    """Chay mot episode (theo batch) tren moi truong TSP bang policy.

    Tham so:
        model: mang policy (TSPPointerNet).
        env: moi truong TSPEnv da khoi tao voi mot batch instance.
        start: thanh pho bat dau.
        greedy: True = chon argmax (dung cho baseline/danh gia);
            False = lay mau theo softmax (dung khi huan luyen).

    Tra ve:
        Tuple (tours, total_reward, sum_logp, entropy):
        - tours: tensor (B, n) thu tu thanh pho da chon.
        - total_reward: tensor (B,) tong reward = am do dai tour.
        - sum_logp: tensor (B,) tong log-xac-suat cac hanh dong da chon.
        - entropy: tensor (B,) tong entropy cac buoc (de khuyen khich kham pha).
    """
    coords, current, visited = env.reset(start=start)
    # Tinh san dac trung thanh pho: toa do co dinh trong suot episode.
    node_embed = model.encode(coords)

    batch = env.batch_size
    arange = torch.arange(batch, device=env.device)

    tours = [current.clone()]
    total_reward = torch.zeros(batch, device=env.device)
    sum_logp = torch.zeros(batch, device=env.device)
    entropy = torch.zeros(batch, device=env.device)

    for _ in range(env.n - 1):
        logits = model(coords, current, visited, node_embed=node_embed)
        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()

        if greedy:
            action = torch.argmax(logits, dim=-1)
        else:
            action = torch.multinomial(probs, num_samples=1).squeeze(1)

        # Log-xac-suat va entropy cua buoc nay.
        step_logp = log_probs[arange, action]
        # Tinh entropy AN TOAN: thanh pho da tham co log_prob = -inf va prob = 0.
        # Neu nhan truc tiep prob * log_prob se ra 0 * (-inf) = NaN, va NaN nay
        # lan nguoc qua backward lam hong trong so. Vi vay che log_prob ve 0 o
        # cac vi tri khong huu han truoc khi nhan (prob da bang 0 nen tich = 0).
        logp_safe = log_probs.masked_fill(~torch.isfinite(log_probs), 0.0)
        step_entropy = -(probs * logp_safe).sum(dim=-1)

        sum_logp = sum_logp + step_logp
        entropy = entropy + step_entropy

        (coords, current, visited), reward, _ = env.step(action)
        total_reward = total_reward + reward
        tours.append(current.clone())

    tours_t = torch.stack(tours, dim=1)  # (B, n)
    return tours_t, total_reward, sum_logp, entropy


def train_reinforce(n: int, hidden_dim: int = 128, num_layers: int = 2,
                    num_batches: int = 200, batch_size: int = 128,
                    lr: float = 1e-4, entropy_coef: float = 0.0,
                    start: int = 0, device: str = "cpu",
                    seed: int | None = 0, verbose: bool = True,
                    log_every: int = 20,
                    model: TSPPointerNet | None = None) -> TSPPointerNet:
    """Huan luyen policy TSP bang REINFORCE voi baseline greedy-rollout.

    Moi batch sinh `batch_size` instance ngau nhien moi (n thanh pho), giup policy
    hoc tong quat thay vi nho mot tap co dinh.

    Tham so:
        n: so thanh pho moi instance.
        hidden_dim, num_layers: cau hinh mang (neu tu tao model moi).
        num_batches: so batch huan luyen.
        batch_size: so instance moi batch.
        lr: learning rate.
        entropy_coef: he so entropy (0 = tat). Gia tri nho (vd 0.01) giup kham pha.
        start: thanh pho bat dau.
        device: "cpu" hoac "cuda".
        seed: seed sinh du lieu de tai lap.
        verbose: in tien do hay khong.
        log_every: in log moi bao nhieu batch.
        model: model co san de huan luyen tiep (tuy chon). Neu None se tao moi.

    Tra ve:
        Model da huan luyen.
    """
    if model is None:
        model = TSPPointerNet(hidden_dim=hidden_dim, num_layers=num_layers)
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    rng = np.random.default_rng(seed)

    model.train()
    for batch_idx in range(num_batches):
        coords = generate_dataset(batch_size, n, rng=rng)
        env = TSPEnv(coords, device=device)

        # Tour lay mau (co gradient) va tour tham chieu greedy (khong gradient).
        _, reward_sample, sum_logp, entropy = rollout(
            model, env, start=start, greedy=False)

        with torch.no_grad():
            env_b = TSPEnv(coords, device=device)
            _, reward_greedy, _, _ = rollout(
                model, env_b, start=start, greedy=True)

        # Advantage = reward_mau - reward_baseline (ca hai la am do dai tour).
        advantage = (reward_sample - reward_greedy).detach()

        # REINFORCE: tang xac suat tour tot hon tham chieu, giam neu te hon.
        policy_loss = -(advantage * sum_logp).mean()
        loss = policy_loss - entropy_coef * entropy.mean()

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        if verbose and (batch_idx % log_every == 0 or batch_idx == num_batches - 1):
            mean_len = (-reward_sample).mean().item()
            greedy_len = (-reward_greedy).mean().item()
            print(f"Batch {batch_idx + 1}/{num_batches} - "
                  f"len(mau) = {mean_len:.4f}, len(greedy) = {greedy_len:.4f}, "
                  f"loss = {loss.item():.4f}")
    return model


@torch.no_grad()
def decode_tour_rl(model: TSPPointerNet, coords: np.ndarray, start: int = 0,
                   greedy: bool = True, device: str = "cpu") -> list[int]:
    """Decode mot tour cho mot instance bang policy da train (qua moi truong).

    Tham so:
        model: policy da train.
        coords: (n, 2) toa do instance.
        start: thanh pho bat dau.
        greedy: True dung argmax, False lay mau.
        device: thiet bi tinh toan.

    Tra ve:
        Tour (danh sach chi so).
    """
    model.eval()
    env = TSPEnv(coords, device=device)
    tours, _, _, _ = rollout(model, env, start=start, greedy=greedy)
    return tours[0].tolist()


@torch.no_grad()
def evaluate_policy(model: TSPPointerNet, dataset: np.ndarray, start: int = 0,
                    greedy: bool = True, device: str = "cpu") -> float:
    """Tinh do dai tour trung binh cua policy tren mot tap instance.

    Danh gia theo batch de chay nhanh tren toan bo dataset cung kich thuoc.

    Tham so:
        model: policy da train.
        dataset: (num_instances, n, 2) toa do.
        start: thanh pho bat dau.
        greedy: cach decode (argmax hoac sampling).
        device: thiet bi tinh toan.

    Tra ve:
        Do dai tour trung binh.
    """
    model.eval()
    env = TSPEnv(dataset, device=device)
    tours, total_reward, _, _ = rollout(model, env, start=start, greedy=greedy)
    # total_reward = -do dai tour; lay trung binh tren batch.
    return float((-total_reward).mean().item())
