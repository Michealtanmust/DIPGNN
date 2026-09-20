"""
config.py - 配置类定义
"""

from dataclasses import dataclass
from typing import List, Optional


@dataclass
class DIPGNNConfig:
    """DIPGNN模型配置"""

    # ============ 数据配置 ============
    stock_data_path: str = "./data"
    num_time_steps: int = 60
    node_feat_dim: int = 13  # 根据实际数据特征数量调整
    edge_feat_dim: int = 1   # 边特征维度
    num_classes: int = 6
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    test_ratio: float = 0.15

    # ============ 模型配置 ============
    hidden_dim: int = 64
    num_heads: int = 4
    gru_layers: int = 2
    num_nodes: int = 100

    # ============ 超参数 ============
    gamma: float = 0.4
    lambda_: float = 0.6
    beta: float = 0.2
    zeta: float = 0.1

    # ============ 训练配置 ============
    learning_rate: float = 1e-3
    min_lr: float = 1e-5
    batch_size: int = 16
    max_epochs: int = 50
    clip_grad_norm: float = 1.0
    bptt_steps: int = 10
    weight_decay: float = 1e-4

    # ============ 损失权重 ============
    alpha: float = 0.5
    beta_loss: float = 0.1

    # ============ GPU配置 ============
    device_ids: Optional[List[int]] = None
    use_amp: bool = False
    gradient_accumulation_steps: int = 1
    num_workers: int = 4
    pin_memory: bool = True

    # ============ 状态指数映射 ============
    rho: List[float] = None

    def __post_init__(self):
        if self.rho is None:
            self.rho = [0.0, 0.3, 0.6, 0.8, 0.9, 1.0]
        if self.device_ids is None:
            import torch
            if torch.cuda.is_available():
                self.device_ids = list(range(torch.cuda.device_count()))
            else:
                self.device_ids = []

    @classmethod
    def from_args(cls, args):
        return cls(
            stock_data_path=args.stock_data_path,
            num_time_steps=args.num_time_steps,
            node_feat_dim=args.node_feat_dim,
            edge_feat_dim=args.edge_feat_dim,
            hidden_dim=args.hidden_dim,
            num_heads=args.num_heads,
            gru_layers=args.gru_layers,
            gamma=args.gamma,
            lambda_=args.lambda_,
            beta=args.beta,
            zeta=args.zeta,
            learning_rate=args.learning_rate,
            min_lr=args.min_lr,
            batch_size=args.batch_size,
            max_epochs=args.max_epochs,
            clip_grad_norm=args.clip_grad_norm,
            bptt_steps=args.bptt_steps,
            weight_decay=args.weight_decay,
            alpha=args.alpha,
            beta_loss=args.beta_loss,
            use_amp=args.use_amp,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            num_workers=args.num_workers,
            pin_memory=args.pin_memory,
        )