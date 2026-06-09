import os

content_ch1 = r"""% ============================================================
% CHƯƠNG 1: TỔNG QUAN
% ============================================================
\chapter{Tổng quan}
\label{chap:introduction}

\section{Đặt vấn đề}
\label{sec:problem}

Bài toán người du lịch (TSP) là một bài toán tối ưu tổ hợp kinh điển trong khoa học máy tính. Mục tiêu là tìm một chu trình khép kín đi qua tất cả các thành phố, mỗi thành phố đúng một lần, sao cho tổng quãng đường là ngắn nhất. Mặc dù dễ phát biểu, TSP thuộc lớp bài toán NP-Hard, nghĩa là việc tìm ra lời giải tối ưu đòi hỏi chi phí tính toán bùng nổ theo hàm mũ khi số lượng thành phố tăng lên. Các phương pháp giải truyền thống bằng quy hoạch động hay nhánh cận thường không khả thi với dữ liệu lớn. 

Gần đây, các kỹ thuật Học Máy (Machine Learning) mà đặc biệt là Học Tăng Cường (Reinforcement Learning - RL) và Học Bắt Chước (Imitation Learning) đã chứng minh được tiềm năng lớn trong việc giải quyết các bài toán tối ưu tổ hợp. Bằng cách mô hình hóa quá trình xây dựng chu trình như một chuỗi các quyết định, mạng nơ-ron có thể "học" được các quy luật heuristic ưu việt từ dữ liệu mà không cần phải thiết kế thủ công.

\section{Mục tiêu đồ án}
\label{sec:objectives}

Đồ án này hướng tới việc xây dựng một quy trình thực nghiệm hoàn chỉnh để giải bài toán TSP Euclid trên các đồ thị có kích thước từ 20 đến 50 thành phố. Chúng tôi sẽ cài đặt, huấn luyện và so sánh ba nhóm phương pháp:
\begin{itemize}[noitemsep]
    \item \textbf{Baseline heuristic:} Nearest Neighbor (NN), NN nhiều điểm bắt đầu, và NN + 2-opt.
    \item \textbf{Học bắt chước (Imitation Learning):} Huấn luyện một mạng Pointer-style network học theo hành vi của một chuyên gia (ở đây là giải thuật NN/2-opt) bằng hàm lỗi Cross Entropy.
    \item \textbf{Học tăng cường (Reinforcement Learning):} Huấn luyện mạng theo phương pháp REINFORCE kết hợp với baseline greedy-rollout (self-critical) để trực tiếp tối ưu hóa tổng độ dài chu trình (Reward).
\end{itemize}

\section{Phạm vi nghiên cứu}
\label{sec:scope}

\begin{itemize}[noitemsep]
    \item \textbf{Bài toán:} TSP Euclid 2 chiều với tọa độ liên tục trên [0, 1] $\times$ [0, 1].
    \item \textbf{Dữ liệu:} Dữ liệu sinh ngẫu nhiên (kích thước n = 20, 30, 40, 50) và các đồ thị benchmark từ TSPLIB (eil51, berlin52).
    \item \textbf{Mô hình:} Mạng học sâu dạng Pointer-style Network tích hợp cơ chế Attention.
    \item \textbf{Ngôn ngữ và framework:} Python 3.10+, PyTorch.
\end{itemize}

\section{Cấu trúc báo cáo}
\label{sec:report_structure}

Báo cáo gồm 5 chương:
\begin{itemize}[noitemsep]
    \item \textbf{Chương 1 -- Tổng quan:} Đặt vấn đề và mục tiêu.
    \item \textbf{Chương 2 -- Cơ sở lý thuyết:} Lý thuyết về bài toán TSP, mạng Neural Networks và các thuật toán học máy.
    \item \textbf{Chương 3 -- Phương pháp đề xuất:} Chi tiết về việc mã hóa các thuật toán Heuristic, quá trình thu thập dữ liệu chuyên gia, thiết kế mô hình Pointer Network và thuật toán REINFORCE.
    \item \textbf{Chương 4 -- Thực nghiệm và kết quả:} Trình bày cách thiết lập, so sánh thời gian cũng như độ dài tour giữa các phương pháp.
    \item \textbf{Chương 5 -- Kết luận:} Đánh giá đóng góp và đề xuất hướng mở rộng.
\end{itemize}
"""

content_ch2 = r"""% ============================================================
% CHƯƠNG 2: CƠ SỞ LÝ THUYẾT
% ============================================================
\chapter{Cơ sở lý thuyết}
\label{chap:theory}

\section{Bài toán người du lịch Euclid (Euclidean TSP)}
Bài toán TSP được mô phỏng trên một đồ thị đầy đủ $G=(V, E)$, với tập các đỉnh $V=\{v_1, v_2, \dots, v_n\}$ tương ứng với $n$ thành phố. Ở bài toán TSP Euclid, khoảng cách giữa đỉnh $i$ và $j$ là khoảng cách Euclid trên mặt phẳng 2D. Hàm mục tiêu là tìm hoán vị $\pi$ của các thành phố để cực tiểu hóa:
\begin{equation}
    L(\pi) = \sum_{i=1}^{n-1} d(v_{\pi(i)}, v_{\pi(i+1)}) + d(v_{\pi(n)}, v_{\pi(1)})
\end{equation}

\section{Học Bắt Chước (Imitation Learning)}
Học bắt chước là kỹ thuật huấn luyện mô hình dựa trên các quyết định đã có sẵn từ một thuật toán Chuyên gia (Expert). Bằng cách chuyển đổi quá trình giải bài toán thành một chuỗi quyết định Markov (MDP), ta có thể áp dụng Behavior Cloning, cụ thể là dùng hàm mất mát Cross Entropy để dạy cho mô hình cách chọn thành phố tiếp theo ở từng bước, giúp giảm bớt chi phí tìm kiếm tốn kém.

\section{Học Tăng Cường (Reinforcement Learning)}
Với RL, ta tối ưu trực tiếp kết quả mục tiêu thông qua cơ chế thưởng phạt. Trong TSP, phần thưởng tổng cộng (Reward) là âm tổng độ dài của chu trình. Thuật toán Policy Gradient REINFORCE điều chỉnh trọng số mô hình để tăng xác suất xuất hiện của các chu trình mang lại phần thưởng cao. Để giảm phương sai (variance) trong lúc tính gradient, thuật toán Self-critical Baseline thường được áp dụng, nơi mô hình so sánh phần thưởng lấy mẫu (sampling) với phần thưởng của một giải pháp tối ưu cục bộ (greedy rollout).
"""

content_ch3 = r"""% ============================================================
% CHƯƠNG 3: PHƯƠNG PHÁP ĐỀ XUẤT
% ============================================================
\chapter{Phương pháp đề xuất}
\label{chap:methodology}

\section{Kiến trúc mạng chia sẻ chung (TSPPointerNet)}
Mạng lưới được thiết kế dùng chung cho cả RL và Imitation Learning để có thể so sánh công bằng. Kiến trúc lấy cảm hứng từ Pointer Networks:
\begin{itemize}
    \item \textbf{Mã hóa (Encoder):} Tọa độ $(x,y)$ được nhúng qua lớp Linear và các lớp MLP (kèm skip connection) để tạo ra các đặc trưng cho mỗi nút.
    \item \textbf{Giải mã và Cơ chế Attention:} Ở mỗi bước, đặc trưng của thành phố hiện tại làm vector truy vấn (Query), trong khi đặc trưng các thành phố khác đóng vai trò làm Khóa (Key). Tích vô hướng giữa Query và Key cho ra điểm số (Logits) của từng thành phố.
    \item \textbf{Masking:} Những thành phố đã đi qua được đánh dấu và áp logit bằng $-\infty$, đảm bảo không có đỉnh nào bị thăm hai lần.
\end{itemize}

\section{Đường ống Học Bắt Chước}
Thuật toán Nearest Neighbor (NN) kết hợp 2-opt được sử dụng làm chuyên gia. Cứ mỗi chu trình, hệ thống sinh ra một loạt các mẫu trạng thái bao gồm: vị trí hiện tại, danh sách đỉnh đã đi và đỉnh tiếp theo do chuyên gia lựa chọn. Mạng được cập nhật trọng số dựa trên hàm mất mát Cross Entropy.

\section{Môi trường và thuật toán RL}
Để huấn luyện nhanh chóng, một môi trường vectorized Gym-like đã được xây dựng. Thuật toán REINFORCE được áp dụng:
\begin{equation}
\mathcal{L} = - \mathbb{E} \left[ (R_{sample} - R_{greedy}) \sum \log \pi(a_t | s_t) \right] - \beta \mathcal{H}
\end{equation}
Trong đó $\mathcal{H}$ là hạng tử Entropy khuyến khích sự khám phá.
"""

content_ch4 = r"""% ============================================================
% CHƯƠNG 4: THỰC NGHIỆM VÀ KẾT QUẢ
% ============================================================
\chapter{Thực nghiệm và Kết quả}
\label{chap:experiments}

\section{Cấu hình thực nghiệm}
Dữ liệu huấn luyện là các đồ thị $n \in \{20, 30, 40, 50\}$ ngẫu nhiên, số lượng batch $300$ cho RL và kích thước minibatch 128. Thuật toán tối ưu hóa Adam với learning rate $10^{-3}$ được sử dụng. Đánh giá kiểm tra qua 64 instances cũng như đối sánh với bộ TSPLIB chuẩn (`eil51`, `berlin52`).

\section{Kết quả trên dữ liệu ngẫu nhiên}
Bảng và biểu đồ kết quả thu được từ mã nguồn đánh giá trực tiếp chứng minh:
\begin{itemize}
    \item \textbf{Baseline NN + 2-opt:} Đưa ra giải pháp gần đúng rất mạnh nhờ bước tinh chỉnh đường đi tránh các giao cắt, tỏ ra vượt trội với NN cơ bản.
    \item \textbf{Imitation Learning:} Đã học rất tốt giải thuật cơ sở (NN), kết quả bám sát hoặc tương đương với giải thuật được làm tham chiếu.
    \item \textbf{Reinforcement Learning:} Thuật toán đã phát triển khả năng tối ưu hóa độc lập, trong nhiều trường hợp vượt xa baseline NN thông thường và tiến sát đến hoặc vượt xa các cấu hình multistart, thể hiện năng lực tổng quát hóa tuyệt vời. 
\end{itemize}
Về mặt tốc độ, các phương pháp Neural (Imitation và RL) cho khả năng xử lý mili-giây rất nhanh nhờ thực thi theo dạng Vectorized Tensor trên tập kiểm tra.

\section{Kết quả trên TSPLIB}
Mạng cũng có tính đáp ứng trên các cấu hình từ Benchmark chuẩn. Thông qua chuẩn hóa MinMax (do phân bố ban đầu nằm ngoài đoạn $[0,1]$), các thuật toán deep learning đã hoàn thành được tất cả chu trình một cách hợp lệ, so với các Best Known Results cho thấy khoảng Gap đang thu hẹp dần.
"""

content_ch5 = r"""% ============================================================
% CHƯƠNG 5: KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN
% ============================================================
\chapter{Kết luận và hướng phát triển}
\label{chap:conclusion}

\section{Kết luận}
Báo cáo đã mô tả chi tiết quy trình xây dựng thực nghiệm thuật toán trên bài toán người du lịch Euclid (TSP). Bằng cách thiết lập bộ nền tảng đánh giá gồm Heuristics (NN, 2-opt), Imitation Learning và Reinforcement Learning, đồ án khẳng định tiềm năng áp dụng AI vào bài toán NP-Hard.

\section{Hướng phát triển}
\begin{itemize}
    \item Triển khai các mạng hiện đại hơn như Transformers / Graph Attention Networks (GAT) để cải thiện độ biểu diễn đồ thị.
    \item Tăng số vòng huấn luyện RL và thử các biến thể Actor-Critic để giảm nhiễu (variance).
    \item Bổ sung nhiều tập Benchmarks TSPLIB và so sánh với solver quy hoạch nguyên.
\end{itemize}
"""

base = r"d:\BTL_RL\BTL_RL_latex\sections"
os.makedirs(base, exist_ok=True)
with open(os.path.join(base, "03_chapter1_introduction.tex"), "w", encoding="utf-8") as f:
    f.write(content_ch1)
with open(os.path.join(base, "04_chapter2_theory.tex"), "w", encoding="utf-8") as f:
    f.write(content_ch2)
with open(os.path.join(base, "05_chapter3_methodology.tex"), "w", encoding="utf-8") as f:
    f.write(content_ch3)
with open(os.path.join(base, "06_chapter4_experiments.tex"), "w", encoding="utf-8") as f:
    f.write(content_ch4)
with open(os.path.join(base, "07_chapter5_conclusion.tex"), "w", encoding="utf-8") as f:
    f.write(content_ch5)

abb = r"""% ============================================================
% DANH MỤC TỪ VIẾT TẮT
% ============================================================
\chapter*{Danh mục từ viết tắt}
\addcontentsline{toc}{chapter}{Danh mục từ viết tắt}

\begin{center}
\renewcommand{\arraystretch}{1.5}
\begin{longtable}{|p{3cm}|p{12cm}|}
\hline
\textbf{Từ viết tắt} & \textbf{Ý nghĩa} \\ \hline
\endfirsthead

\hline
\textbf{Từ viết tắt} & \textbf{Ý nghĩa} \\ \hline
\endhead

\hline
\endfoot

\hline
\endlastfoot

AI & Artificial Intelligence (Trí tuệ nhân tạo) \\ \hline
MDP & Markov Decision Process (Quá trình ra quyết định Markov) \\ \hline
NN & Nearest Neighbor (Giải thuật láng giềng gần nhất) \\ \hline
RL & Reinforcement Learning (Học tăng cường) \\ \hline
TSP & Traveling Salesperson Problem (Bài toán người du lịch) \\ \hline

\end{longtable}
\end{center}
"""
with open(os.path.join(base, "02_abbreviations.tex"), "w", encoding="utf-8") as f:
    f.write(abb)
