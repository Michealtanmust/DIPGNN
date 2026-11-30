"""DIPGNN core model -- corresponds to Section 3 of the paper"""
import torch
import torch.nn as nn
import torch.nn.functional as F


S, E1, E2, I, R, D = 0, 1, 2, 3, 4, 5
NUM_STATES = 6

# Six-state transition topology mask (Figure 2): row = source state, col = target state
STATE_MASK = torch.zeros(NUM_STATES, NUM_STATES)
STATE_MASK[S,  S]  = 1.0
STATE_MASK[S,  E1] = 1.0
STATE_MASK[E1, E1] = 1.0
STATE_MASK[E1, E2] = 1.0
STATE_MASK[E2, E2] = 1.0
STATE_MASK[E2, I]  = 1.0
STATE_MASK[I,  I]  = 1.0
STATE_MASK[I,  R]  = 1.0
STATE_MASK[I,  D]  = 1.0
STATE_MASK[R,  R]  = 1.0
STATE_MASK[R,  S]  = 1.0
STATE_MASK[D,  D]  = 1.0


class DirectedAttention(nn.Module):
    """Directed dynamic attention (Eq. 1)."""

    def __init__(self, feat_dim, hidden_dim, num_heads=4, dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.W = nn.Linear(feat_dim * 2 + 1, hidden_dim)
        self.a_src = nn.Parameter(torch.Tensor(num_heads, self.head_dim))
        self.a_dst = nn.Parameter(torch.Tensor(num_heads, self.head_dim))
        self.leaky = nn.LeakyReLU(0.2)
        self.dropout = nn.Dropout(dropout)
        nn.init.xavier_uniform_(self.W.weight)
        nn.init.zeros_(self.W.bias)
        nn.init.xavier_uniform_(self.a_src)
        nn.init.xavier_uniform_(self.a_dst)

    def forward(self, x, lag):
        N = x.size(0)
        xi = x.unsqueeze(1).expand(N, N, -1)
        xj = x.unsqueeze(0).expand(N, N, -1)
        lag_n = (lag.float() / 30.0).unsqueeze(-1)
        edge_in = torch.cat([xi, xj, lag_n], dim=-1)
        h = self.leaky(self.W(edge_in))
        h = h.view(N, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        src = (h * self.a_src[None, :, None, :]).sum(-1)
        dst = (h * self.a_dst[None, :, None, :]).sum(-1)
        score = torch.sigmoid(src + dst.transpose(1, 2)).mean(1)
        return F.softmax(self.dropout(score), dim=-1)


class DirectedGRU(nn.Module):
    """Directed GRU (Eq. 6)."""

    def __init__(self, input_dim, hidden_dim, num_layers=2, dropout=0.1):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers=num_layers,
                          batch_first=True,
                          dropout=dropout if num_layers > 1 else 0.0)

    def forward(self, z, h0=None):
        out, _ = self.gru(z, h0)
        return out[:, -1, :]


class TransitionGenerator(nn.Module):
    """State transition matrix generator (Eq. 8)."""

    def __init__(self, hidden_dim, num_states=6, mlp_hidden=128):
        super().__init__()
        self.num_states = num_states
        self.shared = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 1, mlp_hidden), nn.ReLU(),
        )
        self.heads = nn.ModuleList([
            nn.Linear(mlp_hidden, num_states) for _ in range(num_states)
        ])
        self.register_buffer("state_mask", STATE_MASK)

    def forward(self, h, ctx, delta):
        feat = torch.cat([h, ctx, delta], dim=-1)
        s = self.shared(feat)
        Q_list = []
        for k in range(self.num_states):
            logits = self.heads[k](s)
            mask = self.state_mask[k].unsqueeze(0)
            logits = logits.masked_fill(mask < 0.5, -1e9)
            Q_list.append(torch.softmax(logits, dim=-1))
        return torch.stack(Q_list, dim=1)


class DIPGNN(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        m = cfg.model
        self.input_dim = m.input_dim
        self.hidden_dim = m.hidden_dim
        self.num_states = m.num_states

        self.feat_proj = nn.Sequential(
            nn.Linear(self.input_dim, m.hidden_dim),
            nn.ReLU(),
            nn.Dropout(m.dropout),
        )
        self.attention = DirectedAttention(
            feat_dim=m.hidden_dim, hidden_dim=m.hidden_dim,
            num_heads=m.num_heads, dropout=m.dropout,
        )
        # z = cat([in_msg(H), out_msg(H), p_proj(H)]) -> 3H
        self.dgru = DirectedGRU(
            input_dim=m.hidden_dim * 3,
            hidden_dim=m.hidden_dim, num_layers=m.gru_layers, dropout=m.dropout,
        )
        self.inhibit_mlp = nn.Sequential(
            nn.Linear(self.input_dim + m.hidden_dim, m.hidden_dim),
            nn.ReLU(),
            nn.Linear(m.hidden_dim, 1),
        )
        self.W_p = nn.Linear(m.num_states, m.hidden_dim)
        self.trans_gen = TransitionGenerator(
            hidden_dim=m.hidden_dim, num_states=m.num_states,
            mlp_hidden=m.mlp_hidden,
        )
        self.decoder = nn.Linear(m.hidden_dim, self.input_dim)
        self.register_buffer(
            "state_w", torch.tensor(m.state_weights, dtype=torch.float32)
        )

    @staticmethod
    def _decay_factor(lag, beta):
        return torch.exp(-beta * lag.float())

    def _excitation(self, p, w, lag, gamma, beta):
        phi = self._decay_factor(lag, beta)
        N = p.size(0)
        if phi.shape != (N, N):
            phi = torch.ones(N, N, device=p.device, dtype=p.dtype)
        if w.shape != (N, N):
            w = torch.ones(N, N, device=p.device, dtype=p.dtype)
        src = p[:, I] + gamma * p[:, E2]
        msg = w * phi * src.unsqueeze(0)
        return torch.sigmoid(msg.sum(dim=1)).unsqueeze(-1)

    def _inhibition(self, x_raw, h_prev):
        return torch.sigmoid(
            self.inhibit_mlp(torch.cat([x_raw, h_prev], dim=-1))
        )

    def _global_context(self, h, p):
        pI = p[:, I].unsqueeze(-1)
        num = (h * pI).sum(dim=0, keepdim=True)
        den = pI.sum() + 1e-8
        return (num / den).expand(h.size(0), -1)

    def _step(self, x_raw, h_prev, p_prev, w, lag):
        N = h_prev.size(0)
        if w.shape != (N, N):
            w = torch.ones(N, N, device=h_prev.device, dtype=h_prev.dtype)

        w_row = w.sum(dim=1, keepdim=True).reshape(N, 1)
        w_col = w.sum(dim=0, keepdim=True).reshape(N, 1)

        in_msg = h_prev * w_row
        out_msg = h_prev * w_col
        p_proj = self.W_p(p_prev)                    # (N, H)
        z = torch.cat([in_msg, out_msg, p_proj], dim=-1).unsqueeze(1)  # (N, 1, 3H)
        h = self.dgru(z)                             # (N, H)

        psi = self._excitation(p_prev, w, lag,
                               self.cfg.model.gamma_E2, self.cfg.model.beta_decay)
        xi = self._inhibition(x_raw, h_prev)
        delta = psi * (1.0 - self.cfg.model.lambda_inhibit * xi)

        ctx = self._global_context(h, p_prev)
        Q = self.trans_gen(h, ctx, delta)
        p_new = torch.bmm(p_prev.unsqueeze(1), Q).squeeze(1)
        p_new = p_new.clamp(min=1e-8)
        p_new = p_new / p_new.sum(dim=-1, keepdim=True)
        return h, p_new, Q

    def forward(self, x_seq, adj, lags, init_state=None, n_steps=None, return_q=False):
        assert x_seq.dim() == 3, f"x_seq must be (N,T,F), got {tuple(x_seq.shape)}"
        N, T, Fdim = x_seq.shape

        if N == 1:
            adj = torch.ones(1, 1, device=x_seq.device, dtype=torch.float32)
            lags = torch.zeros(1, 1, device=x_seq.device, dtype=torch.float32)
        else:
            if adj.shape != (N, N):
                adj = torch.ones(N, N, device=x_seq.device, dtype=torch.float32)
            if lags.shape != (N, N):
                lags = torch.zeros(N, N, device=x_seq.device, dtype=torch.float32)

        n_steps = n_steps or T

        if init_state is None:
            p = torch.zeros(N, self.num_states, device=x_seq.device)
            p[:, I] = 1.0
        else:
            p = init_state

        h = torch.zeros(N, self.hidden_dim, device=x_seq.device)

        p_list, h_list, q_list, x_list = [], [], [], []
        for t in range(n_steps):
            x_raw = x_seq[:, t, :]
            x_proj = self.feat_proj(x_raw)
            w = self.attention(x_proj, lags)
            w = w * adj
            w = w / (w.sum(dim=-1, keepdim=True) + 1e-8)
            if w.shape != (h.size(0), h.size(0)):
                w = torch.ones(h.size(0), h.size(0),
                               device=x_seq.device, dtype=torch.float32)

            h, p, Q = self._step(x_raw, h, p, w, lags)
            p_list.append(p)
            h_list.append(h)
            q_list.append(Q)
            x_list.append(x_raw)

        P = torch.stack(p_list, dim=1)
        H = torch.stack(h_list, dim=1)
        Q = torch.stack(q_list, dim=1)
        X = torch.stack(x_list, dim=1)

        if return_q:
            return P, H, Q, X
        return P, H, X

    def decode_situational(self, P):
        micro = (P * self.state_w[None, None, :]).sum(dim=-1)
        macro = micro.mean(dim=0)
        return micro, macro