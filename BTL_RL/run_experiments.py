"""Script chay toan bo thuc nghiem cho do an TSP Euclid.

Cac buoc:
1. Voi moi so thanh pho n trong {20, 30, 40, 50}:
   - Sinh tap test instance ngau nhien (seed co dinh de tai lap).
   - Huan luyen mo hinh hoc bat chuoc (expert = Nearest Neighbor).
   - Huan luyen policy hoc tang cuong bang REINFORCE.
   - Danh gia 5 phuong phap: NN, NN-multistart, NN+2opt, Imitation, RL.
   - Ghi do dai tour trung binh, thoi gian chay, gap (%) so voi NN.
2. Chay them tren benchmark TSPLIB (eil51, berlin52) va so sanh best-known.
3. Xuat bang ket qua CSV, bieu do cot/duong va hinh tour mau vao thu muc results/.

Cach chay:
    py run_experiments.py            # cau hinh day du
    py run_experiments.py --quick    # cau hinh nhanh de kiem thu

Luu y ve TSPLIB: toa do TSPLIB khong nam trong [0, 1] nen truoc khi dua vao
mo hinh hoc may, ta chuan hoa toa do ve [0, 1] (min-max). Do dai tour van duoc
tinh tren toa do goc. Ngoai ra do dai o day dung khoang cach Euclid thuc (so
thuc), trong khi best-known cua TSPLIB tinh theo khoang cach lam tron so nguyen;
vi vay gia tri best-known chi mang tinh tham chieu.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from src.data import generate_dataset, read_tsplib
from src.tsp import distance_matrix
from src.baseline import (
    nearest_neighbor,
    nearest_neighbor_multistart,
    nearest_neighbor_2opt,
)
from src.imitation import build_expert_dataset, train as train_imitation, decode_tour
from src.rl_train import train_reinforce, decode_tour_rl
from src.evaluate import (
    evaluate_method,
    compute_gap,
    save_results_csv,
    plot_length_comparison,
    plot_gap_comparison,
    plot_sample_tours,
)

# Best-known length (theo khoang cach lam tron so nguyen cua TSPLIB) - tham chieu.
TSPLIB_BEST_KNOWN = {"eil51": 426.0, "berlin52": 7542.0}

RESULTS_DIR = Path("results")


def normalize_coords(coords: np.ndarray) -> np.ndarray:
    """Chuan hoa toa do ve hinh vuong [0, 1] x [0, 1] bang min-max.

    Dung cho instance TSPLIB de phu hop phan bo ma mo hinh hoc may da train.
    Thu tu tour khong doi khi chia ti le deu, nen co the tinh do dai tren toa
    do goc sau khi co tour.

    Tham so:
        coords: (n, 2) toa do goc.

    Tra ve:
        (n, 2) toa do trong [0, 1].
    """
    mn = coords.min(axis=0)
    mx = coords.max(axis=0)
    span = np.where((mx - mn) > 0, mx - mn, 1.0)
    return (coords - mn) / span


def build_baseline_solvers():
    """Tao dict cac phuong phap baseline dang `coords -> tour`."""
    def nn_solver(coords):
        return nearest_neighbor(distance_matrix(coords), start=0)

    def nn_multi_solver(coords):
        tour, _ = nearest_neighbor_multistart(distance_matrix(coords))
        return tour

    def nn_2opt_solver(coords):
        tour, _ = nearest_neighbor_2opt(distance_matrix(coords), start=0)
        return tour

    return {
        "NN": nn_solver,
        "NN-multistart": nn_multi_solver,
        "NN+2opt": nn_2opt_solver,
    }


def run_size_experiment(n: int, args, device: str):
    """Chay thuc nghiem cho mot kich thuoc n: train va danh gia moi phuong phap.

    Tra ve:
        - results: dict {ten phuong phap: dict ket qua tu evaluate_method}.
        - test_set: tap test (m, n, 2) de ve hinh tour mau.
        - solvers: dict {ten phuong phap: solver} de ve tour mau.
        - im_model: model imitation da train (dung lai cho TSPLIB).
        - rl_model: policy RL da train (dung lai cho TSPLIB).
    """
    print(f"\n{'=' * 60}\n  THUC NGHIEM n = {n}\n{'=' * 60}")

    # --- Du lieu ---
    train_set = generate_dataset(args.train_instances, n, seed=100 + n)
    test_set = generate_dataset(args.test_instances, n, seed=900 + n)

    # --- Imitation learning (expert = Nearest Neighbor) ---
    print(f"[n={n}] Sinh du lieu expert va train imitation learning...")
    samples = build_expert_dataset(train_set, use_2opt=args.imitation_2opt)
    im_model = train_imitation(
        samples, hidden_dim=args.hidden_dim, num_layers=args.num_layers,
        epochs=args.im_epochs, batch_size=64, lr=1e-3, device=device,
        verbose=args.verbose)

    # --- Reinforcement learning (REINFORCE) ---
    print(f"[n={n}] Train RL bang REINFORCE...")
    rl_model = train_reinforce(
        n=n, hidden_dim=args.hidden_dim, num_layers=args.num_layers,
        num_batches=args.rl_batches, batch_size=args.rl_batch_size,
        lr=args.rl_lr, entropy_coef=args.entropy_coef, device=device,
        seed=500 + n, verbose=args.verbose, log_every=max(args.rl_batches // 5, 1))

    # --- Bo phuong phap ---
    solvers = build_baseline_solvers()
    solvers["Imitation"] = lambda coords: decode_tour(
        im_model, coords, start=0, greedy=True, device=device)
    solvers["RL"] = lambda coords: decode_tour_rl(
        rl_model, coords, start=0, greedy=True, device=device)

    # --- Danh gia ---
    print(f"[n={n}] Danh gia tren {args.test_instances} instance test...")
    results = {}
    for name, solver in solvers.items():
        results[name] = evaluate_method(solver, test_set)
        r = results[name]
        print(f"   {name:<14} len={r['mean_length']:.4f}  "
              f"time={r['mean_time'] * 1e3:.2f}ms  valid={r['valid_rate'] * 100:.0f}%")

    return results, test_set, solvers, im_model, rl_model


def run_tsplib_experiment(name: str, im_model, rl_model, device: str) -> list[dict]:
    """Chay cac phuong phap tren mot instance TSPLIB va so sanh best-known.

    Tham so:
        name: ten instance ("eil51" hoac "berlin52").
        im_model, rl_model: model da train tren n lon nhat (dung lai cho TSPLIB).
        device: thiet bi tinh toan.

    Tra ve:
        Danh sach dong ket qua cho instance nay.
    """
    coords = read_tsplib(f"data/{name}.tsp")
    n = coords.shape[0]
    dist = distance_matrix(coords)
    norm = normalize_coords(coords)
    best = TSPLIB_BEST_KNOWN.get(name, float("nan"))

    from src.tsp import tour_length

    def timed(fn):
        t0 = time.perf_counter()
        tour = fn()
        dt = time.perf_counter() - t0
        return tour, tour_length(tour, dist=dist), dt

    methods = {
        "NN": lambda: nearest_neighbor(dist, start=0),
        "NN-multistart": lambda: nearest_neighbor_multistart(dist)[0],
        "NN+2opt": lambda: nearest_neighbor_2opt(dist, start=0)[0],
        # Model nhan toa do da chuan hoa ve [0, 1].
        "Imitation": lambda: decode_tour(im_model, norm, start=0, greedy=True,
                                         device=device),
        "RL": lambda: decode_tour_rl(rl_model, norm, start=0, greedy=True,
                                     device=device),
    }

    rows = []
    print(f"\n--- TSPLIB {name} (n={n}, best-known={best:.0f}) ---")
    for mname, fn in methods.items():
        tour, length, dt = timed(fn)
        gap = compute_gap(length, best)
        rows.append({
            "instance": name, "n": n, "method": mname,
            "length": round(length, 4), "time_ms": round(dt * 1e3, 3),
            "best_known": best, "gap_vs_best_%": round(gap, 2),
        })
        print(f"   {mname:<14} len={length:.2f}  gap_vs_best={gap:+.2f}%  "
              f"time={dt * 1e3:.2f}ms")
    return rows, coords, methods


def main():
    parser = argparse.ArgumentParser(description="Thuc nghiem TSP Euclid")
    parser.add_argument("--quick", action="store_true",
                        help="Cau hinh nhanh de kiem thu pipeline.")
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--train-instances", type=int, default=800)
    parser.add_argument("--test-instances", type=int, default=64)
    parser.add_argument("--im-epochs", type=int, default=15)
    parser.add_argument("--rl-batches", type=int, default=300)
    parser.add_argument("--rl-batch-size", type=int, default=128)
    parser.add_argument("--rl-lr", type=float, default=1e-3)
    parser.add_argument("--entropy-coef", type=float, default=0.01)
    parser.add_argument("--imitation-2opt", action="store_true",
                        help="Dung NN+2opt lam expert thay vi NN.")
    parser.add_argument("--no-tsplib", action="store_true",
                        help="Bo qua phan benchmark TSPLIB.")
    parser.add_argument("--quiet", dest="verbose", action="store_false")
    parser.set_defaults(verbose=True)
    args = parser.parse_args()

    if args.quick:
        args.train_instances = 100
        args.test_instances = 16
        args.im_epochs = 5
        args.rl_batches = 20
        args.rl_batch_size = 64
        args.n_values = [20, 30]
    if not hasattr(args, "n_values"):
        args.n_values = [20, 30, 40, 50]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    np.random.seed(0)
    print(f"Thiet bi: {device}")
    print(f"Cau hinh: n={args.n_values}, train={args.train_instances}, "
          f"test={args.test_instances}, im_epochs={args.im_epochs}, "
          f"rl_batches={args.rl_batches}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    method_order = ["NN", "NN-multistart", "NN+2opt", "Imitation", "RL"]

    # --- Thuc nghiem theo tung kich thuoc ---
    all_rows = []
    method_lengths = {m: [] for m in method_order}
    method_gaps = {m: [] for m in method_order}
    last_models = {"im": None, "rl": None}
    sample_cache = {}

    t_start = time.perf_counter()
    for n in args.n_values:
        results, test_set, solvers, im_model, rl_model = run_size_experiment(
            n, args, device)
        baseline_len = results["NN"]["mean_length"]  # moc tham chieu = NN.

        for m in method_order:
            r = results[m]
            gap = compute_gap(r["mean_length"], baseline_len)
            method_lengths[m].append(round(r["mean_length"], 4))
            method_gaps[m].append(round(gap, 2))
            all_rows.append({
                "n": n, "method": m,
                "mean_length": round(r["mean_length"], 4),
                "std_length": round(r["std_length"], 4),
                "mean_time_ms": round(r["mean_time"] * 1e3, 3),
                "valid_rate": round(r["valid_rate"], 3),
                "gap_vs_NN_%": round(gap, 2),
            })

        # Luu mot instance mau de ve hinh tour (instance dau cua test set).
        sample_coords = test_set[0]
        sample_tours = {m: solvers[m](sample_coords) for m in method_order}
        sample_cache[n] = (sample_coords, sample_tours)

        # Giu lai model cua n lon nhat de chay TSPLIB (n=51,52 gan voi nhom nay).
        if n == args.n_values[-1]:
            last_models["im"] = im_model
            last_models["rl"] = rl_model

    # --- Ghi bang ket qua chinh ---
    csv_path = RESULTS_DIR / "results_random.csv"
    save_results_csv(all_rows, csv_path,
                     fieldnames=["n", "method", "mean_length", "std_length",
                                 "mean_time_ms", "valid_rate", "gap_vs_NN_%"])
    print(f"\nDa ghi bang ket qua: {csv_path}")

    # --- Bieu do ---
    plot_length_comparison(args.n_values, method_lengths,
                           RESULTS_DIR / "length_comparison.png")
    plot_gap_comparison(args.n_values, method_gaps,
                        RESULTS_DIR / "gap_comparison.png")
    print(f"Da ve: length_comparison.png, gap_comparison.png")

    # --- Hinh tour mau cho n nho nhat va n lon nhat ---
    for n in {args.n_values[0], args.n_values[-1]}:
        coords, tours = sample_cache[n]
        plot_sample_tours(coords, tours,
                          RESULTS_DIR / f"sample_tours_n{n}.png",
                          suptitle=f"Tour mau cho instance n = {n}")
        print(f"Da ve: sample_tours_n{n}.png")

    # --- Benchmark TSPLIB ---
    if not args.no_tsplib:
        im_model = last_models["im"]
        rl_model = last_models["rl"]
        tsplib_rows = []
        for name in ("eil51", "berlin52"):
            tsp_path = Path("data") / f"{name}.tsp"
            if not tsp_path.exists():
                print(f"Bo qua TSPLIB {name}: khong tim thay {tsp_path}")
                continue
            rows, coords, methods = run_tsplib_experiment(
                name, im_model, rl_model, device)
            tsplib_rows.extend(rows)
            # Ve hinh tour mau cho instance TSPLIB.
            tours = {m: fn() for m, fn in methods.items()}
            plot_sample_tours(coords, tours,
                              RESULTS_DIR / f"sample_tours_{name}.png",
                              suptitle=f"Tour tren benchmark {name}")
            print(f"Da ve: sample_tours_{name}.png")
        if tsplib_rows:
            tsplib_csv = RESULTS_DIR / "results_tsplib.csv"
            save_results_csv(
                tsplib_rows, tsplib_csv,
                fieldnames=["instance", "n", "method", "length", "time_ms",
                            "best_known", "gap_vs_best_%"])
            print(f"Da ghi bang TSPLIB: {tsplib_csv}")

    print(f"\nTong thoi gian chay: {time.perf_counter() - t_start:.1f}s")


if __name__ == "__main__":
    main()
