import re

with open(r'd:\BTL_RL\presentation\index.html', 'r', encoding='utf-8') as f:
    html = f.read()

# Extract styles and scripts
head_start = html.find('<head>')
head_end = html.find('</head>')
head_content = html[head_start:head_end+7]

# Extract styles specifically
style_start = html.find('<style>')
style_end = html.find('</style>')
styles = html[style_start:style_end+8]

script_start = html.find('<script>')
script_end = html.find('</script>')
scripts = html[script_start:script_end+9]

new_html = f"""<!DOCTYPE html>
<html lang="vi">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Giải Bài Toán Người Du Lịch Euclid Bằng Học Tăng Cường và Học Bắt Chước</title>
    <link href="https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@300;400;500;600;700;800;900&family=JetBrains+Mono:wght@400;500;700&display=swap" rel="stylesheet">
    {styles}
</head>
<body>

<!-- Ambient Background -->
<div class="ambient-bg">
    <div class="blob blob-1"></div>
    <div class="blob blob-2"></div>
</div>

<div class="minimap" id="minimap"></div>

<div class="presentation" id="presentation">

<!-- ==================== SLIDE 1: COVER ==================== -->
<div class="slide cover-slide active" data-slide="0">
    <div class="content flex-center">
        <!-- CHÈN LOGO TRƯỜNG TẠI ĐÂY -->
        <img src="pnk.jpg" alt="Phenikaa University" class="cover-logo anim">
        
        <div class="cover-badge anim anim-d1">BÁO CÁO ĐỒ ÁN CƠ SỞ</div>
        <div class="cover-title anim anim-d2">Giải Bài Toán Người Du Lịch Euclid<br>Bằng Học Tăng Cường và Học Bắt Chước</div>
        <div class="cover-subtitle anim anim-d3">Euclidean Traveling Salesperson Problem</div>
        
        <div class="cover-meta anim anim-d4">
            <div class="meta-col">
                <div class="meta-label">Sinh viên thực hiện</div>
                <div class="meta-val">Nguyễn Quang Huy (23010454)<br>Phạm Đình Trường (23010136)</div>
            </div>
            <div class="meta-col">
                <div class="meta-label">Giảng viên hướng dẫn</div>
                <div class="meta-val">Ts. Nguyễn Thị Thúy An</div>
            </div>
            <div class="meta-col">
                <div class="meta-label">Thời gian</div>
                <div class="meta-val">Tháng 5/2026</div>
            </div>
        </div>
    </div>
</div>

<!-- ==================== SLIDE 2: NỘI DUNG ==================== -->
<div class="slide" data-slide="1">
    <div class="content">
        <h2 class="anim flex-center">Nội Dung Trình Bày</h2>
        <div class="section-line center anim anim-d1"></div>
        <div class="grid-3 anim anim-d2" style="margin-top: 20px;">
            <div class="card card-navy">
                <div class="icon ic-navy">📖</div>
                <h3>Chương 1: Tổng Quan</h3>
                <p>Đặt vấn đề bài toán NP-Hard, mục tiêu và phạm vi nghiên cứu.</p>
            </div>
            <div class="card card-orange">
                <div class="icon ic-orange">🧠</div>
                <h3>Chương 2: Cơ Sở Lý Thuyết</h3>
                <p>Khái quát về TSP, Học Bắt Chước (Imitation Learning), và Học Tăng Cường (RL).</p>
            </div>
            <div class="card card-green">
                <div class="icon ic-green">⚙️</div>
                <h3>Chương 3: Phương Pháp</h3>
                <p>Kiến trúc Pointer Network, REINFORCE và Baseline Heuristics.</p>
            </div>
        </div>
        <div class="grid-2 anim anim-d3" style="margin-top: 24px; max-width: 760px; margin-left: auto; margin-right: auto;">
            <div class="card card-purple">
                <div class="icon ic-navy">📊</div>
                <h3>Chương 4: Thực Nghiệm</h3>
                <p>So sánh kết quả các mô hình: NN, 2-opt, Imitation, RL trên đồ thị ngẫu nhiên và TSPLIB.</p>
            </div>
            <div class="card card-red">
                <div class="icon ic-orange">🎯</div>
                <h3>Chương 5: Kết Luận</h3>
                <p>Đánh giá tổng thể và đề xuất hướng phát triển mở rộng.</p>
            </div>
        </div>
    </div>
</div>

<!-- ==================== SLIDE 3: ĐẶT VẤN ĐỀ ==================== -->
<div class="slide" data-slide="2">
    <div class="content">
        <h2 class="anim">Chương 1: Đặt Vấn Đề</h2>
        <div class="section-line anim anim-d1"></div>
        <div class="grid-2">
            <div class="anim anim-d2">
                <h3>Bài toán Người Du Lịch (TSP) là gì?</h3>
                <p>Tìm một chu trình khép kín đi qua tất cả các điểm (thành phố) đúng một lần sao cho tổng quãng đường là ngắn nhất.</p>
                <h3 style="margin-top: 24px;">Tại sao lại khó?</h3>
                <ul>
                    <li><strong>Độ phức tạp NP-Hard:</strong> Không có thuật toán thời gian đa thức để tìm lời giải tối ưu.</li>
                    <li><strong>Bùng nổ tổ hợp:</strong> Với n thành phố, số lượng chu trình có thể là (n-1)!/2.</li>
                    <li><strong>Giới hạn thuật toán truyền thống:</strong> Quy hoạch động hay Nhánh và Cận không khả thi khi số lượng thành phố lớn.</li>
                </ul>
            </div>
            <div class="anim anim-d3">
                <h3>Phương pháp tiếp cận bằng Học Máy</h3>
                <div class="card card-red" style="margin-bottom: 16px; padding: 20px;">
                    <strong style="color:var(--acc-red);">1. Giải thuật Heuristic</strong>
                    <p style="margin-top:4px;">Các thuật toán tham lam như Nearest Neighbor hoặc 2-opt đưa ra giải pháp gần đúng nhưng tính tối ưu không ổn định.</p>
                </div>
                <div class="card card-orange" style="margin-bottom: 16px; padding: 20px;">
                    <strong style="color:var(--pnk-orange);">2. Học Bắt Chước (Imitation Learning)</strong>
                    <p style="margin-top:4px;">Dạy cho Mạng Neural Network bắt chước các quyết định của thuật toán chuyên gia (Expert).</p>
                </div>
                <div class="card card-navy" style="padding: 20px;">
                    <strong style="color:var(--pnk-navy);">3. Học Tăng Cường (Reinforcement Learning)</strong>
                    <p style="margin-top:4px;">Tự học cách ra quyết định thông qua cơ chế Thưởng/Phạt bằng cách trực tiếp giảm tổng chiều dài của chu trình.</p>
                </div>
            </div>
        </div>
    </div>
</div>

<!-- ==================== SLIDE 4: PHƯƠNG PHÁP ==================== -->
<div class="slide" data-slide="3">
    <div class="content flex-center">
        <h2 class="anim">Chương 3: Phương Pháp Đề Xuất</h2>
        <div class="section-line center anim anim-d1"></div>
        
        <div class="grid-3 anim anim-d3" style="width: 100%;">
            <div class="card card-navy flex-center">
                <div class="icon ic-navy">🔀</div>
                <h3>Pointer Network</h3>
                <p>Mạng thiết kế đặc biệt dùng cơ chế Attention để trích xuất trọng số cho từng thành phố. Đồng thời áp dụng Masking với giá trị -inf cho các thành phố đã thăm.</p>
            </div>
            <div class="card card-orange flex-center">
                <div class="icon ic-orange">🏗️</div>
                <h3>Imitation Learning</h3>
                <p>Mô hình sinh ra các tập dữ liệu từ thuật toán chuyên gia (NN+2-opt) ở dạng (Trạng Thái, Hành Động) và học bằng hàm Cross Entropy.</p>
            </div>
            <div class="card card-green flex-center">
                <div class="icon ic-green">🎯</div>
                <h3>REINFORCE (RL)</h3>
                <p>Áp dụng thuật toán Self-critical Baseline: So sánh chu trình lấy mẫu ngẫu nhiên (Sampling) và chu trình tham lam (Greedy) để tối ưu trực tiếp.</p>
            </div>
        </div>
    </div>
</div>

<!-- ==================== SLIDE 5: THỰC NGHIỆM ==================== -->
<div class="slide dense" data-slide="4">
    <div class="content">
        <h2 class="anim">Chương 4: Kết Quả Thực Nghiệm</h2>
        <div class="section-line anim anim-d1"></div>
        
        <div class="grid-2 anim anim-d2">
            <div>
                <h3>1. Tổng quan thí nghiệm</h3>
                <ul>
                    <li>Tập dữ liệu: Ngẫu nhiên trong dải [0, 1]x[0, 1] với kích thước N=20, 30, 40, 50.</li>
                    <li>Sử dụng tập dữ liệu benchmark từ chuẩn TSPLIB: eil51, berlin52.</li>
                </ul>
                
                <h3 style="margin-top:24px;">2. Kết quả thu được</h3>
                <p><strong>Baseline NN+2opt:</strong> Khả năng tinh chỉnh cục bộ đường đi tối ưu.</p>
                <p><strong>Imitation Learning:</strong> Học được chiến lược hiệu quả và bám sát kết quả chuyên gia.</p>
                <p><strong>Reinforcement Learning:</strong> Thể hiện năng lực tối ưu tốt hơn thuật toán cơ sở và độc lập qua việc tự giảm reward.</p>
            </div>
            <div class="flex-center">
                <div class="card card-navy" style="width: 100%; text-align:left;">
                    <h3 style="margin-bottom:16px;">Tốc độ xử lý ưu việt</h3>
                    <p>Điểm mạnh thực sự của các mô hình học sâu nằm ở khả năng xử lý vectorized. Khi chạy trên hàng loạt dữ liệu mới, mô hình học máy sinh chu trình siêu tốc chỉ với vài mili-giây so với các vòng lặp truyền thống.</p>
                </div>
            </div>
        </div>
    </div>
</div>

<!-- ==================== SLIDE 6: KẾT LUẬN ==================== -->
<div class="slide" data-slide="5">
    <div class="content flex-center">
        <h2 class="anim">Chương 5: Kết Luận</h2>
        <div class="section-line center anim anim-d1"></div>
        <div class="grid-2 anim anim-d2" style="width: 100%;">
            <div class="card card-navy">
                <h3>Đóng Góp</h3>
                <ul>
                    <li>Xây dựng đường ống (pipeline) hoàn thiện để so sánh các giải pháp kinh điển và AI.</li>
                    <li>Tích hợp các kỹ thuật hiện đại như Pointer Network, REINFORCE và Self-critical baseline vào đồ án.</li>
                </ul>
            </div>
            <div class="card card-orange">
                <h3>Hướng Phát Triển</h3>
                <ul>
                    <li>Nghiên cứu áp dụng Transformer/GAT thay cho MLP cơ bản.</li>
                    <li>Triển khai Actor-Critic để gia tăng độ ổn định của quá trình huấn luyện RL.</li>
                    <li>Thử nghiệm nhiều bộ Benchmark lớn hơn từ TSPLIB.</li>
                </ul>
            </div>
        </div>
    </div>
</div>

</div>

<!-- Navigation Bar -->
<div class="navbar">
    <button class="nav-btn" id="prevBtn" onclick="prevSlide()" disabled>← Trước</button>
    <div class="progress-container">
        <div class="slide-counter"><span id="currentCount">1</span> / <span id="totalCount">6</span></div>
        <div class="progress-bar">
            <div class="progress-fill" id="progressFill"></div>
        </div>
    </div>
    <button class="nav-btn" id="nextBtn" onclick="nextSlide()">Tiếp →</button>
</div>

{scripts}
</body>
</html>
"""

with open(r'd:\BTL_RL\BTL_RL_presentation\index.html', 'w', encoding='utf-8') as f:
    f.write(new_html)
