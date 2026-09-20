"""
main.py - DIPGNN主程序
"""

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

    print("=" * 80)
    print("DIPGNN: Directed Information Propagation Graph Neural Network")
    print("=" * 80)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    print("\n[GPU信息]")
    print_gpu_info()

    config = DIPGNNConfig.from_args(args)
    print(f"\n[配置信息]")
    print(f"   数据路径: {config.stock_data_path}")
    print(f"   节点特征维度: {config.node_feat_dim}")
    print(f"   边特征维度: {config.edge_feat_dim}")
    print(f"   隐状态维度: {config.hidden_dim}")
    print(f"   批量大小: {config.batch_size}")
    print(f"   最大轮数: {config.max_epochs}")
    print(f"   学习率: {config.learning_rate}")

    if not os.path.exists(config.stock_data_path):
        print(f"\n错误: 数据目录 {config.stock_data_path} 不存在!")
        return

    print("\n[1] 创建数据集...")
    try:
        train_loader, val_loader, test_loader = get_dataloaders(
            config, force_regen=args.force_regen
        )
    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()
        return

    print("\n[2] 创建模型...")
    model = DIPGNN(config)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   状态空间: {model.state_names}")
    print(f"   总参数量: {total_params:,}")
    print(f"   可训练参数量: {trainable_params:,}")

    trainer = DIPGNNTrainer(model, config)

    print("\n[3] 开始训练...")
    start_time = time.time()

    for epoch in range(config.max_epochs):
        train_metrics = trainer.train_epoch(train_loader, epoch)
        val_metrics = trainer.evaluate(val_loader, desc=f"Validating Epoch {epoch+1}")

        print(f"   Epoch {epoch+1}/{config.max_epochs}: "
              f"Train Loss = {train_metrics['loss']:.4f}, "
              f"Val Loss = {val_metrics['loss']:.4f}")

    training_time = time.time() - start_time
    print(f"\n   训练完成! 总耗时: {training_time:.2f} 秒")

    print("\n" + "=" * 80)
    print("DIPGNN 运行完成!")
    print("=" * 80)


if __name__ == "__main__":
    main()