"""
model.py - DIPGNN模型定义
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional


class DynamicAttention(nn.Module):
    """动态注意力机制 - 公式(1)"""
    def __init__(self, node_feat_dim: int, edge_feat_dim: int, hidden_dim: int):
        super().__init__()
        self.node_feat_dim = node_feat_dim
        self.edge_feat_dim = edge_feat_dim
        # 输入维度: 2 * node_feat_dim + edge_feat_dim
        input_dim = 2 * node_feat_dim + edge_feat_dim
        self.W_w = nn.Linear(input_dim, hidden_dim)
        self.a = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, x_i: torch.Tensor, x_j: torch.Tensor,
                r_ij: torch.Tensor) -> torch.Tensor:
        # x_i, x_j: [E, node_feat_dim]
        # r_ij: [E, edge_feat_dim]
        concat = torch.cat([x_i, x_j, r_ij], dim=-1)
        h = F.leaky_relu(self.W_w(concat), negative_slope=0.2)
        score = self.a(h)
        return torch.sigmoid(score.squeeze(-1))


class DirectedGRUCell(nn.Module):
    """
    有向门控循环单元 (DGRU) - 公式(6)
    """
    def __init__(self, node_feat_dim: int, hidden_dim: int, num_classes: int):
        super().__init__()
        self.node_feat_dim = node_feat_dim
        self.hidden_dim = hidden_dim

        input_dim = node_feat_dim + hidden_dim

        self.W_z = nn.Linear(input_dim, hidden_dim)
        self.W_r = nn.Linear(input_dim, hidden_dim)
        self.W_h = nn.Linear(input_dim, hidden_dim)
        self.W_p = nn.Linear(num_classes, hidden_dim)

    def forward(self, x: torch.Tensor, h_prev: torch.Tensor,
                agg_in: torch.Tensor, agg_out: torch.Tensor,
                p_prev: torch.Tensor) -> torch.Tensor:
        z = agg_in + agg_out + self.W_p(p_prev)
        xz = torch.cat([x, z], dim=-1)

        r = torch.sigmoid(self.W_r(xz))
        u = torch.sigmoid(self.W_z(xz))
        h_candidate = torch.tanh(self.W_h(torch.cat([x, r * z], dim=-1)))
        h_new = u * h_prev + (1 - u) * h_candidate
        return h_new


class DIPGNN(nn.Module):
    """
    Directed Information Propagation Graph Neural Network
    """

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.num_nodes = config.num_nodes
        self.hidden_dim = config.hidden_dim
        self.num_classes = config.num_classes
        self.node_feat_dim = config.node_feat_dim
        self.edge_feat_dim = config.edge_feat_dim

        self.state_names = ['S', 'E1', 'E2', 'I', 'R', 'D']

        # 动态注意力
        self.attention = DynamicAttention(
            self.node_feat_dim,
            self.edge_feat_dim,
            self.hidden_dim
        )

        # 有向GRU
        self.dgru = DirectedGRUCell(
            self.node_feat_dim,
            self.hidden_dim,
            self.num_classes
        )

        # 抑制势能编码器
        self.W_xi = nn.Linear(self.node_feat_dim + self.hidden_dim, self.hidden_dim)
        self.u_xi = nn.Linear(self.hidden_dim, 1, bias=False)

        # 状态转移矩阵生成器
        self.mlp_shared = nn.Linear(
            self.hidden_dim + self.hidden_dim + 1,
            self.hidden_dim
        )
        self.mlp_heads = nn.ModuleList([
            nn.Linear(self.hidden_dim, 1) for _ in range(self.num_classes ** 2)
        ])

        # 转移掩码
        self._build_transition_mask()

        # 解码器
        self.decoder = nn.Linear(self.hidden_dim, self.node_feat_dim)

        # 距离矩阵
        self._init_distance_matrix()

    def _build_transition_mask(self):
        """构建状态转移掩码 - 图2"""
        mask = torch.zeros(self.num_classes, self.num_classes)
        allowed_transitions = [
            (0, 1), (0, 5),  # S -> E1, S -> D
            (1, 2), (1, 5),  # E1 -> E2, E1 -> D
            (2, 3), (2, 5),  # E2 -> I, E2 -> D
            (3, 4), (3, 5),  # I -> R, I -> D
            (4, 4),          # R -> R
            (5, 5),          # D -> D
        ]
        for src, dst in allowed_transitions:
            mask[src, dst] = 1.0
        self.register_buffer('transition_mask', mask)

    def _init_distance_matrix(self):
        """初始化节点间传播距离矩阵"""
        dist = torch.randn(self.num_nodes, self.num_nodes).abs()
        dist = dist / (dist.max() + 1e-8)
        self.register_buffer('distance_matrix', dist)

    def compute_edge_weights(self, node_features: torch.Tensor,
                            edge_indices: torch.Tensor,
                            edge_features: torch.Tensor) -> torch.Tensor:
        """计算边权重 - 公式(1)"""
        src, dst = edge_indices[0], edge_indices[1]
        # node_features: [N, D], 取源节点和目标节点特征
        x_src = node_features[src]  # [E, D]
        x_dst = node_features[dst]  # [E, D]
        # edge_features: [E, D_edge]
        w = self.attention(x_src, x_dst, edge_features)
        return w  # [E]

    def compute_excitation(self, p: torch.Tensor, edge_weights: torch.Tensor,
                          edge_indices: torch.Tensor, lags: torch.Tensor,
                          gamma: float) -> torch.Tensor:
        """计算激发势能 - 公式(3)"""
        N = p.shape[0]
        src, dst = edge_indices[0], edge_indices[1]

        # I态概率 + gamma * E2态概率
        source_contribution = p[src, 3] + gamma * p[src, 2]
        phi = torch.exp(-self.config.beta * lags)
        weighted = edge_weights * phi * source_contribution

        psi = torch.zeros(N, device=p.device)
        psi.index_add_(0, dst, weighted)
        psi = torch.sigmoid(psi)
        return psi

    def compute_inhibition(self, node_features: torch.Tensor,
                          h_prev: torch.Tensor) -> torch.Tensor:
        """计算抑制势能 - 公式(4)"""
        concat = torch.cat([node_features, h_prev], dim=-1)
        h = F.relu(self.W_xi(concat))
        xi = torch.sigmoid(self.u_xi(h))
        return xi.squeeze(-1)

    def compute_net_driving_force(self, psi: torch.Tensor,
                                  xi: torch.Tensor,
                                  lambda_: float) -> torch.Tensor:
        """计算净驱动力 - 公式(5)"""
        return psi * (1 - lambda_ * xi)

    def compute_global_context(self, h: torch.Tensor,
                              p: torch.Tensor) -> torch.Tensor:
        """计算全局上下文 - 公式(7)"""
        infection_prob = p[:, 3]
        total_prob = infection_prob.sum() + 1e-8
        C = (h * infection_prob.unsqueeze(-1)).sum(dim=0) / total_prob
        return C

    def generate_transition_matrix(self, h: torch.Tensor,
                                   C: torch.Tensor,
                                   delta: torch.Tensor) -> torch.Tensor:
        """生成状态转移矩阵 - 公式(8)"""
        N = h.shape[0]

        C_expanded = C.unsqueeze(0).expand(N, -1)
        delta_expanded = delta.unsqueeze(-1)
        concat = torch.cat([h, C_expanded, delta_expanded], dim=-1)

        shared = F.relu(self.mlp_shared(concat))

        logits = torch.zeros(N, self.num_classes, self.num_classes, device=h.device)
        for src in range(self.num_classes):
            for dst in range(self.num_classes):
                idx = src * self.num_classes + dst
                logits[:, src, dst] = self.mlp_heads[idx](shared).squeeze(-1)

        logits = logits * self.transition_mask.unsqueeze(0)
        Q = F.softmax(logits, dim=-1)
        Q = Q * self.transition_mask.unsqueeze(0)
        Q = Q / (Q.sum(dim=-1, keepdim=True) + 1e-8)
        return Q

    def forward_step(self, node_features: torch.Tensor,
                    h_prev: torch.Tensor,
                    p_prev: torch.Tensor,
                    edge_indices: torch.Tensor,
                    edge_features: torch.Tensor,
                    lags: torch.Tensor) -> Dict[str, torch.Tensor]:
        """单步前向传播"""
        N = self.num_nodes
        src, dst = edge_indices[0], edge_indices[1]
        E = len(src)

        # 1. 边权重
        w = self.compute_edge_weights(node_features, edge_indices, edge_features)

        # 2. 入度和出度标准化
        w_in_normalized = torch.zeros_like(w)
        for i in range(N):
            mask = (dst == i)
            if mask.sum() > 0:
                w_in_normalized[mask] = F.softmax(w[mask], dim=0)

        w_out_normalized = torch.zeros_like(w)
        for i in range(N):
            mask = (src == i)
            if mask.sum() > 0:
                w_out_normalized[mask] = F.softmax(w[mask], dim=0)

        # 3. 有向邻域聚合
        agg_in = torch.zeros(N, self.hidden_dim, device=node_features.device)
        for i in range(N):
            mask = (dst == i)
            if mask.sum() > 0:
                src_nodes = src[mask]
                weights = w_in_normalized[mask]
                agg_in[i] = (weights.unsqueeze(-1) * h_prev[src_nodes]).sum(dim=0)

        agg_out = torch.zeros(N, self.hidden_dim, device=node_features.device)
        for i in range(N):
            mask = (src == i)
            if mask.sum() > 0:
                dst_nodes = dst[mask]
                weights = w_out_normalized[mask]
                agg_out[i] = (weights.unsqueeze(-1) * h_prev[dst_nodes]).sum(dim=0)

        # 4. DGRU更新
        h_new = self.dgru(node_features, h_prev, agg_in, agg_out, p_prev)

        # 5-10. 传播动力学
        psi = self.compute_excitation(p_prev, w, edge_indices, lags, self.config.gamma)
        xi = self.compute_inhibition(node_features, h_prev)
        delta = self.compute_net_driving_force(psi, xi, self.config.lambda_)
        C = self.compute_global_context(h_new, p_prev)
        Q = self.generate_transition_matrix(h_new, C, delta)
        p_new = torch.bmm(p_prev.unsqueeze(1), Q).squeeze(1)
        x_recon = self.decoder(h_new)

        # 态势摘要 (3.4.1)
        rho = torch.tensor(self.config.rho, device=p_new.device)
        mu = (p_new * rho.unsqueeze(0)).sum(dim=-1)

        F_mat = torch.zeros(N, N, device=p_new.device)
        for e in range(E):
            i, j = src[e], dst[e]
            F_mat[i, j] = w[e] * mu[i]

        distances = self.distance_matrix[:N, :N]
        d_i_to_s = distances.mean(dim=-1)
        Theta = (mu * torch.exp(-self.config.zeta * d_i_to_s)).mean()

        return {
            'h': h_new, 'p': p_new, 'Q': Q, 'mu': mu, 'F': F_mat,
            'Theta': Theta, 'x_recon': x_recon, 'psi': psi, 'xi': xi,
            'delta': delta, 'C': C, 'w': w,
        }

    def forward(self, node_features: torch.Tensor,
               edge_indices: torch.Tensor,
               edge_features: torch.Tensor,
               lags: torch.Tensor,
               return_sequences: bool = True) -> Dict[str, torch.Tensor]:
        """完整时序前向传播"""
        if node_features.dim() == 3:
            B, N, D = node_features.shape
            T = 1
            has_batch = True
            node_features = node_features.unsqueeze(1)
        elif node_features.dim() == 4:
            B, T, N, D = node_features.shape
            has_batch = True
        else:
            T, N, D = node_features.shape
            B = 1
            node_features = node_features.unsqueeze(0)
            has_batch = False

        # 确保边特征有batch维度
        if edge_features.dim() == 2:
            edge_features = edge_features.unsqueeze(0).expand(B, -1, -1)

        device = node_features.device

        h = torch.zeros(B, N, self.hidden_dim, device=device)
        p = torch.zeros(B, N, self.num_classes, device=device)
        p[:, :, 0] = 1.0

        h_seq, p_seq, mu_seq, F_seq, Theta_seq, Q_seq, x_recon_seq = [], [], [], [], [], [], []

        for t in range(T):
            feat_t = node_features[:, t, :, :]  # [B, N, D]
            edge_feat_t = edge_features  # [B, E, D_edge]

            h_new_list, p_new_list, mu_list, F_list, Theta_list, Q_list, x_recon_list = [], [], [], [], [], [], []

            for b in range(B):
                step_output = self.forward_step(
                    feat_t[b], h[b], p[b], edge_indices, edge_feat_t[b], lags
                )
                h_new_list.append(step_output['h'].unsqueeze(0))
                p_new_list.append(step_output['p'].unsqueeze(0))
                mu_list.append(step_output['mu'].unsqueeze(0))
                F_list.append(step_output['F'].unsqueeze(0))
                Theta_list.append(step_output['Theta'].unsqueeze(0))
                Q_list.append(step_output['Q'].unsqueeze(0))
                x_recon_list.append(step_output['x_recon'].unsqueeze(0))

            h = torch.cat(h_new_list, dim=0)
            p = torch.cat(p_new_list, dim=0)
            mu_t = torch.cat(mu_list, dim=0)
            F_t = torch.cat(F_list, dim=0)
            Theta_t = torch.cat(Theta_list, dim=0)
            Q_t = torch.cat(Q_list, dim=0)
            x_recon_t = torch.cat(x_recon_list, dim=0)

            h_seq.append(h); p_seq.append(p); mu_seq.append(mu_t)
            F_seq.append(F_t); Theta_seq.append(Theta_t)
            Q_seq.append(Q_t); x_recon_seq.append(x_recon_t)

        if return_sequences and T > 1:
            return {
                'h': torch.stack(h_seq, dim=1) if has_batch else torch.stack(h_seq, dim=0).squeeze(0),
                'p': torch.stack(p_seq, dim=1) if has_batch else torch.stack(p_seq, dim=0).squeeze(0),
                'mu': torch.stack(mu_seq, dim=1) if has_batch else torch.stack(mu_seq, dim=0).squeeze(0),
                'F': torch.stack(F_seq, dim=1) if has_batch else torch.stack(F_seq, dim=0).squeeze(0),
                'Theta': torch.stack(Theta_seq, dim=1) if has_batch else torch.stack(Theta_seq, dim=0).squeeze(0),
                'Q': torch.stack(Q_seq, dim=1) if has_batch else torch.stack(Q_seq, dim=0).squeeze(0),
                'x_recon': torch.stack(x_recon_seq, dim=1) if has_batch else torch.stack(x_recon_seq, dim=0).squeeze(0),
            }
        else:
            return {
                'h': h, 'p': p, 'mu': mu_seq[-1], 'F': F_seq[-1],
                'Theta': Theta_seq[-1], 'Q': Q_seq[-1], 'x_recon': x_recon_seq[-1],
            }


class DIPGNNLoss(nn.Module):
    """多任务损失函数 - 公式(9)"""
    def __init__(self, alpha: float = 0.5, beta_loss: float = 0.1):
        super().__init__()
        self.alpha = alpha
        self.beta_loss = beta_loss

    def forward(self, predictions: Dict[str, torch.Tensor],
                targets: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        p = predictions['p']
        labels = targets['state_labels']

        if p.dim() == 3:
            B, N, C = p.shape
            p = p.unsqueeze(1)
            labels = labels.unsqueeze(1)
            T = 1
        elif p.dim() == 4:
            B, T, N, C = p.shape

        p_flat = p.reshape(-1, C)
        labels_flat = labels.reshape(-1)
        valid_mask = labels_flat >= 0

        if valid_mask.sum() > 0:
            L_state = F.cross_entropy(p_flat[valid_mask], labels_flat[valid_mask])
        else:
            L_state = torch.tensor(0.0, device=p.device)

        if 'x_recon' in predictions:
            x_recon = predictions['x_recon']
            x_target = targets['node_features']
            if x_recon.dim() == 3:
                x_recon = x_recon.unsqueeze(1)
                x_target = x_target.unsqueeze(1)
            L_recon = F.mse_loss(x_recon, x_target)
        else:
            L_recon = torch.tensor(0.0, device=p.device)

        if T > 1:
            L_smooth = F.mse_loss(p[:, 1:, :, :], p[:, :-1, :, :])
        else:
            L_smooth = torch.tensor(0.0, device=p.device)

        L_total = L_state + self.alpha * L_recon + self.beta_loss * L_smooth

        return {
            'L_total': L_total, 'L_state': L_state,
            'L_recon': L_recon, 'L_smooth': L_smooth,
        }