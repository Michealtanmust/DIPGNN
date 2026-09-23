import os
import argparse
import time
import torch
import numpy as np
from tqdm import tqdm

from config import DIPGNNConfig
from data_utils import get_dataloaders
from model import DIPGNN
from trainer import DIPGNNTrainer
from utils import get_device, print_gpu_info, clear_gpu_cache


def parse_args():
    parser = argparse.ArgumentParser(description='DIPGNN')

    # 数据参数
    parser.add_argument('--stock_data_path', type=str, default='./data')
    parser.add_argument('--num_time_steps', type=int, default=60)
    parser.add_argument('--node_feat_dim', type=int, default=13)
    parser.add_argument('--edge_feat_dim', type=int, default=1)
    parser.add_argument('--train_ratio', type=float, default=0.7)
    parser.add_argument('--val_ratio', type=float, default=0.15)

    # 模型参数
    parser.add_argument('--hidden_dim', type=int, default=64)
    parser.add_argument('--num_heads', type=int, default=4)
    parser.add_argument('--gru_layers', type=int, default=2)

    # 超参数
    parser.add_argument('--gamma', type=float, default=0.4)
    parser.add_argument('--lambda_', type=float, default=0.6)
    parser.add_argument('--beta', type=float, default=0.2)
    parser.add_argument('--zeta', type=float, default=0.1)

    # 训练参数
    parser.add_argument('--learning_rate', type=float, default=1e-3)
    parser.add_argument('--min_lr', type=float, default=1e-5)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--max_epochs', type=int, default=5)
    parser.add_argument('--clip_grad_norm', type=float, default=1.0)
    parser.add_argument('--bptt_steps', type=int, default=10)
    parser.add_argument('--weight_decay', type=float, default=1e-4)

    # 损失权重
    parser.add_argument('--alpha', type=float, default=0.5)
    parser.add_argument('--beta_loss', type=float, default=0.1)

    # GPU配置
    parser.add_argument('--device_ids', type=int, nargs='+', default=None)
    parser.add_argument('--use_amp', action='store_true', default=False)
    parser.add_argument('--gradient_accumulation_steps', type=int, default=1)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--pin_memory', action='store_true', default=True)

    # 其他
    parser.add_argument('--force_regen', action='store_true')
    parser.add_argument('--seed', type=int, default=42)

    return parser.parse_args()


def main():
    args = parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    print_gpu_info()

    config = DIPGNNConfig.from_args(args)

    if not os.path.exists(config.stock_data_path):
        return

    try:
        train_loader, val_loader, test_loader = get_dataloaders(
            config, force_regen=args.force_regen
        )
    except Exception as e:
        import traceback
        traceback.print_exc()
        return

    model = DIPGNN(config)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    trainer = DIPGNNTrainer(model, config)

    start_time = time.time()

    for epoch in range(config.max_epochs):
        train_metrics = trainer.train_epoch(train_loader, epoch)
        val_metrics = trainer.evaluate(val_loader, desc=f"Validating Epoch {epoch+1}")

    training_time = time.time() - start_time



if __name__ == "__main__":
    main()