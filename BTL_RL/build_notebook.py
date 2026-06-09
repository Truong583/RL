"""Dung notebook demo (notebooks/demo.ipynb) bang nbformat.

Notebook demo nay trinh bay toan bo quy trinh tren MOT instance nho de de theo
doi va de demo truc tiep: sinh instance, chay cac baseline, train nhanh mo hinh
hoc bat chuoc va hoc tang cuong, roi ve cac tour canh nhau ngay trong notebook.

Chay:
    py build_notebook.py
sau do thuc thi de nhung ket qua:
    py -m nbconvert --to notebook --execute --inplace notebooks/demo.ipynb
"""

from __future__ import annotations

import nbformat as nbf
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

nb = new_notebook()
cells = []


def md(text: str):
    cells.append(new_markdown_cell(text))


def code(text: str):
    cells.append(new_code_cell(text))


# --------------------------------------------------------------------------- #
md("""# Demo: Giai TSP Euclid bang baseline, hoc bat chuoc va hoc tang cuong

Notebook nay demo nhanh tren **mot instance nho** de de theo doi tung buoc:

1. Sinh mot instance TSP Euclid ngau nhien.
2. Chay cac baseline: Nearest Neighbor, NN nhieu diem bat dau, NN + 2-opt.
3. Train nhanh mo hinh **hoc bat chuoc** (expert = Nearest Neighbor) va decode tour.
4. Train nhanh policy **hoc tang cuong** (REINFORCE) va decode tour.
5. Ve cac tour canh nhau va so sanh do dai.

> Day la ban demo gon (n nho, it epoch/batch) de chay nhanh. Ket qua thuc nghiem
> day du tren n = 20..50 va benchmark TSPLIB nam trong `run_experiments.py` va
> thu muc `results/`.""")

code("""# Thiet lap: dam bao chay tu thu muc goc du an va bat che do ve hinh inline.
import os, sys

# Notebook nam trong notebooks/, chuyen ve thu muc goc de import src va doc data/.
if os.path.basename(os.getcwd()) == "notebooks":
    os.chdir("..")
sys.path.insert(0, os.getcwd())

%matplotlib inline
import numpy as np
import matplotlib.pyplot as plt
import torch

# Co dinh seed de ket qua tai lap duoc.
np.random.seed(0)
torch.manual_seed(0)

print("Thu muc lam viec:", os.getcwd())
print("torch", torch.__version__)""")

# --------------------------------------------------------------------------- #
md("""## 1. Sinh mot instance TSP Euclid

Moi instance la mang `(n, 2)` toa do trong hinh vuong don vi `[0, 1] x [0, 1]`.""")

code("""from src.data import generate_instance
from src.tsp import distance_matrix, tour_length, is_valid_tour, plot_tour

n = 20
coords = generate_instance(n, seed=42)
dist = distance_matrix(coords)

print(f"So thanh pho: {n}")
print(f"Toa do 5 thanh pho dau:\\n{coords[:5]}")

# Ve vi tri cac thanh pho.
fig, ax = plt.subplots(figsize=(5, 5))
ax.scatter(coords[:, 0], coords[:, 1], color="tab:red", s=40)
for i, (x, y) in enumerate(coords):
    ax.annotate(str(i), (x, y), fontsize=8, xytext=(3, 3),
                textcoords="offset points")
ax.set_title(f"Vi tri {n} thanh pho")
ax.set_aspect("equal", adjustable="box")
plt.show()""")

# --------------------------------------------------------------------------- #
md("""## 2. Cac baseline heuristic

- **NN**: tu thanh pho 0, moi buoc chon thanh pho chua tham gan nhat.
- **NN-multistart**: chay NN tu moi diem bat dau, lay tour ngan nhat.
- **NN + 2-opt**: tinh chinh tour NN bang 2-opt (dao nguoc doan de bo cac canh cat cheo).""")

code("""from src.baseline import (
    nearest_neighbor,
    nearest_neighbor_multistart,
    nearest_neighbor_2opt,
)

tour_nn = nearest_neighbor(dist, start=0)
tour_multi, len_multi = nearest_neighbor_multistart(dist)
tour_2opt, len_2opt = nearest_neighbor_2opt(dist, start=0)

print(f"NN            : do dai = {tour_length(tour_nn, dist=dist):.4f}  hop le = {is_valid_tour(tour_nn, n)}")
print(f"NN-multistart : do dai = {len_multi:.4f}")
print(f"NN + 2-opt    : do dai = {len_2opt:.4f}")""")

code("""# Ve ba tour baseline canh nhau.
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
plot_tour(coords, tour_nn, title="NN", ax=axes[0])
plot_tour(coords, tour_multi, title="NN-multistart", ax=axes[1])
plot_tour(coords, tour_2opt, title="NN + 2-opt", ax=axes[2])
plt.tight_layout()
plt.show()""")

# --------------------------------------------------------------------------- #
md("""## 3. Hoc bat chuoc (Imitation Learning)

Train nhanh mot mo hinh pointer-style bat chuoc expert (Nearest Neighbor). Tu moi
tour expert ta tach thanh cac cap (trang thai -> hanh dong) va train bang cross
entropy. Day la cau hinh demo gon nen chi can vai epoch.""")

code("""from src.data import generate_dataset
from src.imitation import build_expert_dataset, train as train_imitation, decode_tour

# Tap train nho gom nhieu instance cung kich thuoc n.
train_set = generate_dataset(num_instances=200, n=n, seed=123)

# Sinh du lieu expert (state -> action) va train.
samples = build_expert_dataset(train_set, use_2opt=False)
print(f"So mau expert: {len(samples)}")

im_model = train_imitation(samples, hidden_dim=128, num_layers=2,
                           epochs=8, batch_size=64, lr=1e-3, verbose=True)""")

code("""# Decode tour cho instance demo bang mo hinh da train (greedy).
tour_im = decode_tour(im_model, coords, start=0, greedy=True)
len_im = tour_length(tour_im, dist=dist)
print(f"Imitation: do dai = {len_im:.4f}  hop le = {is_valid_tour(tour_im, n)}")

fig, ax = plt.subplots(figsize=(5, 5))
plot_tour(coords, tour_im, title="Imitation Learning", ax=ax)
plt.show()""")

# --------------------------------------------------------------------------- #
md("""## 4. Hoc tang cuong (Reinforcement Learning)

Train nhanh policy bang **REINFORCE** voi baseline greedy-rollout. Moi batch sinh
instance ngau nhien moi; reward la am do dai tour. Day la cau hinh demo (it batch),
nen ket qua chua bang ban train day du trong `run_experiments.py`.""")

code("""from src.rl_train import train_reinforce, decode_tour_rl

rl_model = train_reinforce(n=n, hidden_dim=128, num_layers=2,
                           num_batches=80, batch_size=128, lr=1e-3,
                           entropy_coef=0.01, seed=7, verbose=True,
                           log_every=20)""")

code("""# Decode tour cho instance demo bang policy da train (greedy).
tour_rl = decode_tour_rl(rl_model, coords, start=0, greedy=True)
len_rl = tour_length(tour_rl, dist=dist)
print(f"RL: do dai = {len_rl:.4f}  hop le = {is_valid_tour(tour_rl, n)}")

fig, ax = plt.subplots(figsize=(5, 5))
plot_tour(coords, tour_rl, title="Reinforcement Learning", ax=ax)
plt.show()""")

# --------------------------------------------------------------------------- #
md("""## 5. So sanh tat ca phuong phap

Ve nam tour canh nhau tren cung instance va in bang do dai de so sanh truc tiep.""")

code("""tours = {
    "NN": tour_nn,
    "NN-multistart": tour_multi,
    "NN + 2-opt": tour_2opt,
    "Imitation": tour_im,
    "RL": tour_rl,
}

# Luoi 2 x 3 (o cuoi de trong).
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
flat = axes.ravel()
for ax, (name, tour) in zip(flat, tours.items()):
    plot_tour(coords, tour, title=name, ax=ax)
flat[-1].axis("off")
plt.tight_layout()
plt.show()""")

code("""# Bang so sanh do dai tour (sap xep tu ngan den dai).
print(f"{'Phuong phap':<16}{'Do dai':>10}")
print("-" * 26)
for name, tour in sorted(tours.items(), key=lambda kv: tour_length(kv[1], dist=dist)):
    print(f"{name:<16}{tour_length(tour, dist=dist):>10.4f}")""")

# --------------------------------------------------------------------------- #
md("""## 6. Nhan xet

- **NN + 2-opt** thuong cho tour ngan nhat nho buoc tinh chinh cuc bo.
- **Imitation** bat chuoc tot hanh vi cua expert (NN) nen do dai xap xi NN.
- **RL** o cau hinh demo (it batch) co the chua on dinh; train lau hon (xem
  `run_experiments.py`) se cai thien dang ke.
- Tat ca tour deu **hop le** nho co che mask thanh pho da tham.

De chay thuc nghiem day du tren n = 20, 30, 40, 50 va benchmark TSPLIB:

```bash
py run_experiments.py
py make_report.py
```""")

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python",
                   "name": "python3"},
    "language_info": {"name": "python"},
}

with open("notebooks/demo.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print(f"Da tao notebooks/demo.ipynb voi {len(cells)} cell")
