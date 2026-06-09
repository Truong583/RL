# Checklist BTL: Giai bai toan nguoi du lich Euclid bang hoc tang cuong va hoc bat chuoc

## 0. Muc tieu chung

- [x] Hieu bai toan TSP Euclid: dau vao, dau ra, ham muc tieu, rang buoc chu trinh Hamilton.
- [x] Cai dat baseline tham lam lang gieng gan nhat: Nearest Neighbor.
- [x] Mo hinh hoa qua trinh xay dung tour thanh bai toan hoc tang cuong hoac hoc bat chuoc.
- [x] Sinh instance ngau nhien 20-50 thanh pho de thuc nghiem chinh.
- [x] Co the dung them instance benchmark TSPLIB nhu `eil51` hoac `berlin52` de so sanh.
- [x] Tao bang/ve bieu do so sanh do dai tour, thoi gian chay, ty le chenhlech so voi baseline/benchmark.
- [x] Viet bao cao giai thich ly thuyet, mo hinh, thuc nghiem, nhan xet.

## 1. Kien thuc can tim hieu

### 1.1. Bai toan TSP Euclid

- [x] TSP la gi, vi sao la bai toan toi uu to hop kho.
- [x] TSP Euclid khac TSP tong quat o diem nao.
- [x] Cach tinh khoang cach Euclid giua hai thanh pho.
- [x] Cach bieu dien mot tour: danh sach thu tu thanh pho va can quay ve thanh pho bat dau.
- [x] Ham muc tieu: tong do dai cac canh trong chu trinh.

### 1.2. Baseline heuristic

- [x] Tim hieu Nearest Neighbor: moi buoc chon thanh pho chua tham gan nhat.
- [x] Uu diem: don gian, nhanh, de lam chinh sach chuyen gia.
- [x] Nhuoc diem: tham lam cuc bo, ket qua phu thuoc diem bat dau.
- [x] Tim hieu 2-opt de cai tien tour sau khi co loi giai ban dau.
- [x] Quyet dinh co dung 2-opt lam expert nang cao hay chi de so sanh phu.

### 1.3. Hoc bat chuoc cho TSP

- [x] Hieu y tuong imitation learning: hoc bat chuoc hanh dong cua expert.
- [x] Expert co the la Nearest Neighbor hoac Nearest Neighbor + 2-opt.
- [x] Dau vao cua model: toa do cac thanh pho, mask thanh pho da tham, thanh pho hien tai.
- [x] Dau ra cua model: xac suat chon thanh pho tiep theo.
- [x] Loss co ban: cross entropy giua du doan va hanh dong expert.
- [x] Cach decode khi suy dien: chon argmax hoac sampling trong cac thanh pho chua tham.

### 1.4. Hoc tang cuong cho TSP

- [x] Xac dinh state: tap thanh pho, tour tung phan, thanh pho hien tai, mask da tham.
- [x] Xac dinh action: chon mot thanh pho chua tham.
- [x] Xac dinh reward: am khoang cach moi buoc, va tru them khoang cach quay ve dau o buoc cuoi.
- [x] Tim hieu policy gradient / REINFORCE o muc co ban.
- [x] Can nhac RL la phan mo rong neu imitation learning da hoan thanh.

### 1.5. Dataset va benchmark

- [x] Sinh du lieu ngau nhien: toa do trong hinh vuong `[0, 1] x [0, 1]`.
- [x] Tao train/validation/test voi so thanh pho 20, 30, 40, 50.
- [x] Tim dinh dang TSPLIB de doc `eil51` hoac `berlin52`.
- [x] Neu dung benchmark, ghi ro nguon du lieu va optimum/best-known neu co.

## 2. Viec can cai dat

### 2.1. Cau truc project du kien

- [x] `README.md`: mo ta de tai, cach cai dat, cach chay.
- [x] `requirements.txt`: cac thu vien Python can dung.
- [x] `src/data.py`: sinh instance TSP Euclid va doc TSPLIB neu can.
- [x] `src/tsp.py`: ham tinh khoang cach, do dai tour, ve tour.
- [x] `src/baseline.py`: Nearest Neighbor va co the them 2-opt.
- [x] `src/imitation.py`: tao du lieu expert, train model bat chuoc.
- [x] `src/rl_env.py`: moi truong RL tuy chinh neu lam phan RL.
- [x] `src/rl_train.py`: train policy gradient neu lam phan RL.
- [x] `src/evaluate.py`: danh gia va so sanh cac phuong phap.
- [x] `notebooks/`: notebook demo thuc nghiem va ve hinh neu can. (notebooks/demo.ipynb da chay san, nhung hinh inline.)
- [x] `results/`: luu bang ket qua, anh tour, bieu do.
- [x] `report/`: noi dung bao cao, hinh anh, bang bieu. (Da viet duoi dang .docx o thu muc goc: PHAN_0, PHAN_1, PHAN_2_5.)

### 2.2. Module tinh toan TSP

- [x] Viet ham tinh ma tran khoang cach Euclid.
- [x] Viet ham tinh tong do dai tour.
- [x] Viet ham kiem tra tour hop le: di qua moi thanh pho dung mot lan.
- [x] Viet ham ve tour bang matplotlib.

### 2.3. Baseline Nearest Neighbor

- [x] Cai dat chon thanh pho gan nhat chua tham.
- [x] Cho phep chay voi mot diem bat dau co dinh.
- [x] Cho phep chay voi nhieu diem bat dau va lay tour tot nhat.
- [x] Luu ket qua: tour, do dai, thoi gian chay.

### 2.4. Expert/heuristic nang cao

- [x] Cai dat 2-opt de cai thien tour.
- [x] So sanh Nearest Neighbor voi Nearest Neighbor + 2-opt.
- [x] Chon expert cho imitation learning. (Mac dinh: Nearest Neighbor; co tuy chon --imitation-2opt.)

### 2.5. Imitation Learning

- [x] Tao dataset hanh dong expert: moi mau gom state va thanh pho expert chon tiep theo.
- [x] Thiet ke model don gian truoc: MLP hoac pointer-style network nho.
- [x] Xu ly mask de model khong chon thanh pho da tham.
- [x] Train bang cross entropy.
- [x] Danh gia model bang do dai tour sinh ra.
- [x] So sanh model voi Nearest Neighbor va expert.

### 2.6. Reinforcement Learning tuy chon

- [x] Viet moi truong TSP co `reset()` va `step(action)`.
- [x] Dam bao action khong hop le bi mask hoac bi phat.
- [x] Train policy bang REINFORCE.
- [x] So sanh RL voi imitation learning va baseline.
- [x] Neu thoi gian it, de RL o muc demo va tap trung bao cao vao imitation learning. (Da lam RL day du voi baseline greedy-rollout.)

## 3. Thuc nghiem can chay

- [x] Test nhanh voi instance 20 thanh pho.
- [x] Chay nhieu instance ngau nhien cho n = 20, 30, 40, 50.
- [x] Tinh trung binh do dai tour cua tung phuong phap.
- [x] Tinh thoi gian chay trung binh.
- [x] Ve bieu do cot/duong so sanh do dai tour.
- [x] Ve it nhat 1-2 hinh tour mau cua cac phuong phap.
- [x] Neu co TSPLIB, chay `eil51` hoac `berlin52` va so sanh voi best-known.

## 4. Noi dung bao cao

- [x] Gioi thieu bai toan va ung dung.
- [x] Phat bieu toan hoc cua TSP Euclid.
- [x] Trinh bay Nearest Neighbor va 2-opt neu dung.
- [x] Trinh bay cach mo hinh hoa imitation learning.
- [x] Trinh bay cach mo hinh hoa reinforcement learning neu co.
- [x] Mo ta dataset: so thanh pho, cach sinh, train/test split.
- [x] Mo ta cau hinh thuc nghiem: model, epoch, learning rate, so instance.
- [x] Bang ket qua va bieu do.
- [x] Nhan xet: phuong phap nao tot hon, khi nao model hoc duoc/khong hoc duoc.
- [x] Ket luan va huong phat trien.

## 5. Tieu chi hoan thanh toi thieu

- [x] Co code sinh du lieu TSP Euclid.
- [x] Co code Nearest Neighbor baseline.
- [x] Co it nhat mot mo hinh hoc bat chuoc hoat dong duoc.
- [x] Co ket qua thuc nghiem tren instance ngau nhien 20-50 thanh pho.
- [x] Co bieu do/bang so sanh.
- [x] Co bao cao giai thich ro cach lam.

## 6. Tieu chi nang cao neu con thoi gian

- [x] Them 2-opt lam expert manh hon. (Co tuy chon --imitation-2opt trong run_experiments.py.)
- [x] Them RL policy gradient.
- [x] Them TSPLIB benchmark.
- [x] Them giao dien/notebook truc quan hoa tour. (notebooks/demo.ipynb.)
- [x] Dong goi project co lenh chay ro rang. (README + run_experiments.py + make_report.py.)

## 7. Thu tu lam viec de xuat

- [x] Buoc 1: Doc lai de bai, chot pham vi: imitation learning la chinh, RL la mo rong hay nguoc lai. (Chot: lam ca hai day du.)
- [x] Buoc 2: Tao project Python va README.
- [x] Buoc 3: Cai dat ham TSP co ban va test bang instance nho.
- [x] Buoc 4: Cai dat Nearest Neighbor baseline.
- [x] Buoc 5: Sinh dataset expert tu baseline.
- [x] Buoc 6: Train model imitation learning don gian.
- [x] Buoc 7: Viet evaluate va ve bieu do.
- [x] Buoc 8: Them 2-opt/RL/TSPLIB neu kip.
- [x] Buoc 9: Tong hop ket qua vao bao cao.
- [x] Buoc 10: Don dep code, viet huong dan chay, kiem tra lai toan bo.

## 8. Cau hoi can chot voi nhom/giang vien

- [ ] Bat buoc phai co ca RL va imitation learning, hay chi can mot trong hai?
- [ ] Co yeu cau dung framework cu the nhu PyTorch, TensorFlow, Gymnasium khong?
- [ ] Bao cao can dai bao nhieu trang?
- [ ] Co can thuyet trinh/demo truc tiep khong?
- [ ] Benchmark TSPLIB la bat buoc hay tuy chon?
- [ ] Co can so sanh voi loi giai toi uu/best-known khong?

## 9. Ghi chu huong lam khuyen nghi

Huong nen lam truoc la imitation learning, vi de kiem soat ket qua hon RL thuan tuy. Ta co the dung Nearest Neighbor hoac Nearest Neighbor + 2-opt lam expert, train model du doan thanh pho tiep theo, sau do danh gia bang do dai tour. Neu con thoi gian, them moi truong RL va REINFORCE de co phan hoc tang cuong dung voi de bai.

## 10. Tinh trang hoan thanh (cap nhat)

Da hoan thanh ca code va bao cao:

- Code: `src/` day du (tsp, data, baseline, model, imitation, rl_env, rl_train, evaluate, __init__), `run_experiments.py`, `make_report.py`, `requirements.txt`, `README.md`.
- Du lieu TSPLIB: `data/eil51.tsp`, `data/berlin52.tsp`.
- Ket qua: `results/` gom `results_random.csv`, `results_tsplib.csv`, `length_comparison.png`, `gap_comparison.png`, va cac hinh `sample_tours_*.png`.
- Bao cao: `PHAN_0_MUC_TIEU_CHUNG.docx`, `PHAN_1_KIEN_THUC_CAN_TIM_HIEU.docx`, `PHAN_2_5_PHUONG_PHAP_KET_QUA.docx` (sinh tu so lieu thuc nghiem that, co bang + bieu do nhung).

Cac muc con bo trong: cac cau hoi can chot voi giang vien (muc 8) - day la cau hoi danh cho nhom/giang vien, khong phai viec cai dat.
