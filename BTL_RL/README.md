# Giải bài toán người du lịch Euclid bằng học tăng cường và học bắt chước

Đề tài 7 - Bài tập lớn. Dự án xây dựng quy trình thực nghiệm hoàn chỉnh cho bài
toán người du lịch (TSP) Euclid trên các instance nhỏ (n = 20..50), so sánh ba
nhóm phương pháp:

- **Baseline heuristic:** Nearest Neighbor, Nearest Neighbor nhiều điểm bắt đầu,
  Nearest Neighbor + 2-opt.
- **Học bắt chước (Imitation Learning):** train một mạng pointer-style bắt chước
  hành động của expert (Nearest Neighbor) bằng cross entropy.
- **Học tăng cường (Reinforcement Learning):** train cùng kiến trúc mạng bằng
  REINFORCE với baseline greedy-rollout (self-critical).

## Cài đặt

Yêu cầu Python 3.10+.

```bash
py -m pip install -r requirements.txt
```

Thư viện chính: `numpy`, `torch` (CPU là đủ), `matplotlib`, `python-docx`.

## Cách chạy

Chạy toàn bộ thực nghiệm (train imitation + RL cho n = 20, 30, 40, 50, đánh giá
mọi phương pháp, chạy benchmark TSPLIB, sinh bảng và biểu đồ vào `results/`):

```bash
py run_experiments.py
```

Chạy nhanh để kiểm thử pipeline (ít instance, ít epoch, chỉ n = 20, 30):

```bash
py run_experiments.py --quick
```

Một số tùy chọn hữu ích:

| Tùy chọn | Ý nghĩa | Mặc định |
|---|---|---|
| `--im-epochs N` | Số epoch train imitation | 15 |
| `--rl-batches N` | Số batch train REINFORCE | 300 |
| `--rl-lr F` | Learning rate cho RL | 1e-3 |
| `--imitation-2opt` | Dùng NN+2opt làm expert thay vì NN | tắt |
| `--no-tsplib` | Bỏ qua benchmark TSPLIB | tắt |
| `--quiet` | Không in log train từng epoch/batch | tắt |

## Notebook demo

`notebooks/demo.ipynb` demo nhanh toàn bộ quy trình trên một instance nhỏ: sinh
instance, chạy các baseline, train nhanh imitation + RL, rồi vẽ năm tour cạnh nhau
ngay trong notebook. File đã được chạy sẵn nên mở ra là thấy kết quả và hình.

Mở bằng Jupyter (cần cài thêm, xem mục cài đặt):

```bash
py -m pip install jupyter
py -m jupyter notebook notebooks/demo.ipynb
```

Dựng lại và chạy lại notebook từ đầu:

```bash
py build_notebook.py
py -m nbconvert --to notebook --execute --inplace notebooks/demo.ipynb
```

## Cấu trúc dự án

```
BTL_RL/
├── src/
│   ├── __init__.py        # Khai báo package, re-export các hàm chính
│   ├── tsp.py             # Khoảng cách, độ dài tour, kiểm tra hợp lệ, vẽ tour
│   ├── data.py            # Sinh instance ngẫu nhiên, đọc file TSPLIB
│   ├── baseline.py        # Nearest Neighbor, multistart, 2-opt
│   ├── model.py           # Mạng pointer-style (dùng chung imitation + RL)
│   ├── imitation.py       # Pipeline học bắt chước (behavior cloning)
│   ├── rl_env.py          # Môi trường TSP dạng Gym (reset/step/mask)
│   ├── rl_train.py        # Train policy bằng REINFORCE
│   └── evaluate.py        # Đánh giá, tính gap, vẽ bảng/biểu đồ
├── data/                  # File TSPLIB (eil51.tsp, berlin52.tsp)
├── results/               # Bảng CSV, biểu đồ, hình tour (sinh tự động)
├── run_experiments.py     # Script chạy toàn bộ thực nghiệm
├── requirements.txt
├── CHECKLIST_CAN_LAM.md
└── *.docx                 # Báo cáo (Phần 0, 1 và phần tổng hợp 2-5)
```

## Kết quả sinh ra

Sau khi chạy `run_experiments.py`, thư mục `results/` sẽ chứa:

- `results_random.csv` - bảng độ dài tour trung bình, thời gian chạy, gap so với
  NN cho từng n và từng phương pháp.
- `results_tsplib.csv` - kết quả trên eil51, berlin52 và gap so với best-known.
- `length_comparison.png` - biểu đồ cột so sánh độ dài tour theo n.
- `gap_comparison.png` - biểu đồ đường so sánh gap (%) theo n.
- `sample_tours_n*.png`, `sample_tours_*.png` - hình tour mẫu của các phương pháp.

## Mô hình hóa

**Học bắt chước.** Từ mỗi tour expert, ta tách thành chuỗi quyết định: tại trạng
thái (thành phố hiện tại + tập đã thăm), expert chọn thành phố nào tiếp theo. Mô
hình dự đoán phân phối xác suất trên các thành phố chưa thăm, train bằng cross
entropy với hành động expert.

**Học tăng cường.** Quá trình xây tour là một MDP:
- *State:* tọa độ thành phố, thành phố hiện tại, mask đã thăm.
- *Action:* chọn một thành phố chưa thăm.
- *Reward:* âm khoảng cách mỗi bước, bước cuối trừ thêm khoảng cách quay về điểm
  xuất phát. Tối đa hóa tổng reward tương đương tối thiểu hóa độ dài tour.
- *Thuật toán:* REINFORCE, dùng tour greedy của chính policy làm baseline để giảm
  phương sai (advantage = reward_mẫu - reward_greedy).

## Ghi chú về TSPLIB

Tọa độ TSPLIB không nằm trong `[0, 1]` nên trước khi đưa vào mô hình học máy,
tọa độ được chuẩn hóa min-max về `[0, 1]`; độ dài tour vẫn tính trên tọa độ gốc.
Best-known của TSPLIB tính theo khoảng cách làm tròn số nguyên, còn dự án dùng
khoảng cách Euclid thực, nên giá trị best-known chỉ mang tính tham chiếu.

Nguồn dữ liệu: bộ TSPLIB (Reinelt), bản mirror công khai trên GitHub.
Best-known: eil51 = 426, berlin52 = 7542.
