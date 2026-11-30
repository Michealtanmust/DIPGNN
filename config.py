"""DIPGNN global configuration"""
import os
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class DataConfig:
    data_dir: str = "./data"
    file_pattern: str = "*.csv"
    # Look-back window for cross-correlation lag estimation
    corr_window: int = 90
    # Minimum correlation peak to create an edge
    edge_threshold: float = 0.2
    # Feature columns; if None, inferred from data
    feature_cols: Optional[List[str]] = None
    # Sequence length (time steps)
    seq_len: int = 60
    # Feature dimension (inferred during preprocessing)
    input_dim: int = 0
    # Train / val / test split ratios
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    # Whether to standardize features
    standardize: bool = True


@dataclass
class ModelConfig:
    # Hidden state dimension
    hidden_dim: int = 64
    # Feature dimension
    input_dim: int = 0
    # Number of states: S, E1, E2, I, R, D
    num_states: int = 6
    # Number of attention heads
    num_heads: int = 4
    # Number of GRU layers
    gru_layers: int = 2
    # MLP hidden size
    mlp_hidden: int = 128
    # Inhibition scaling factor lambda
    lambda_inhibit: float = 0.6
    # E2 discount factor gamma
    gamma_E2: float = 0.4
    # Propagation decay beta
    beta_decay: float = 0.1
    # Distance decay zeta (macro index)
    zeta_dist: float = 0.05
    # Dropout rate
    dropout: float = 0.1
    # State weights o
    state_weights: List[float] = field(
        default_factory=lambda: [0.0, 0.3, 0.6, 0.8, 0.9, 1.0]
    )


@dataclass
class TrainConfig:
    seed: int = 42
    epochs: int = 50
    batch_size: int = 16
    lr: float = 1e-3
    min_lr: float = 1e-5
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    # BPTT truncation steps
    bptt_steps: int = 10
    # Loss weights
    alpha_recon: float = 0.1
    beta_smooth: float = 0.05
    # Max inference steps
    max_prop_steps: int = 120
    # Number of samples for confidence intervals
    n_samples: int = 10
    device: str = "cuda"
    num_workers: int = 0
    log_interval: int = 10
    save_dir: str = "./checkpoints"
    output_dir: str = "./outputs"


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    experiment_name: str = "dipgnn_run"

    def __post_init__(self):
        os.makedirs(self.train.save_dir, exist_ok=True)
        os.makedirs(self.train.output_dir, exist_ok=True)


def get_config() -> Config:
    return Config()