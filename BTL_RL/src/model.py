"""Mo hinh mang neural cho imitation learning tren TSP.

Y tuong: dung mot pointer-style attention network nho. Model nhan
toa do cac thanh pho, thanh pho hien tai va mask cac thanh pho da tham,
roi xuat ra diem so (logit) cho moi thanh pho chua tham. Thanh pho da
tham bi gan logit = -inf de khong bao gio duoc chon.

Dau vao model:
- coords: (batch, n, 2) toa do thanh pho.
- current_idx: (batch,) chi so thanh pho hien tai.
- mask_visited: (batch, n) bool, True = da tham (bi cam chon).

Dau ra:
- logits: (batch, n) diem so cho moi thanh pho.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TSPPointerNet(nn.Module):
    """Mang pointer-style cho imitation learning va RL tren TSP.

    Nâng cấp: Bổ sung Global Graph Context để mạng có góc nhìn toàn cục, 
    khắc phục nhược điểm "cận thị" khi chạy trên các đồ thị kích thước lớn.
    """

    def __init__(self, hidden_dim: int = 128, num_layers: int = 2):
        """Khoi tao model."""
        super().__init__()
        self.hidden_dim = hidden_dim

        # Embedding toa do (x, y) -> vector an.
        self.input_embed = nn.Linear(2, hidden_dim)

        # Encoder: cac lop MLP voi residual de lam giau dac trung tung thanh pho.
        layers = []
        for _ in range(num_layers):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.ReLU())
        self.encoder = nn.Sequential(*layers)

        # Nâng cấp: Lớp kết hợp Global Context và Local Context
        self.context_proj = nn.Linear(hidden_dim * 2, hidden_dim)

        # Chieu query tu dac trung ngu canh.
        self.query_proj = nn.Linear(hidden_dim, hidden_dim)
        # Chieu key tu dac trung moi thanh pho.
        self.key_proj = nn.Linear(hidden_dim, hidden_dim)

    def encode(self, coords: torch.Tensor) -> torch.Tensor:
        """Ma hoa toa do thanh dac trung cho tung thanh pho."""
        h = self.input_embed(coords)
        h = h + self.encoder(h)  # residual de giu thong tin embedding goc.
        return h

    def forward(self, coords: torch.Tensor, current_idx: torch.Tensor,
                mask_visited: torch.Tensor,
                node_embed: torch.Tensor | None = None) -> torch.Tensor:
        """Tinh logit lua chon thanh pho tiep theo."""
        if node_embed is None:
            node_embed = self.encode(coords)

        batch = coords.shape[0]
        # Lay dac trung cua thanh pho hien tai tung mau trong batch.
        idx = current_idx.view(batch, 1, 1).expand(-1, 1, self.hidden_dim)
        current_feat = node_embed.gather(1, idx).squeeze(1)  # (batch, hidden)

        # Nâng cấp: Tính Global Context bằng trung bình cộng các đỉnh
        global_feat = node_embed.mean(dim=1)  # (batch, hidden)
        
        # Ghép (Concatenate) đặc trưng hiện tại và toàn cục
        context_feat = torch.cat([current_feat, global_feat], dim=-1) # (batch, hidden * 2)
        context_feat = F.relu(self.context_proj(context_feat)) # (batch, hidden)

        # Attention dang tich vo huong giua query (ngu canh) va key (moi thanh pho).
        query = self.query_proj(context_feat).unsqueeze(1)  # (batch, 1, hidden)
        keys = self.key_proj(node_embed)                     # (batch, n, hidden)
        scale = self.hidden_dim ** 0.5
        logits = torch.bmm(query, keys.transpose(1, 2)).squeeze(1) / scale

        # Cam chon thanh pho da tham.
        logits = logits.masked_fill(mask_visited, float("-inf"))
        return logits
