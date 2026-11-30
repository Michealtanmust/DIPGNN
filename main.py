"""Main entry point"""
import argparse
from config import get_config
from train import run_training


def parse_args():
    p = argparse.ArgumentParser(description="DIPGNN: Directed Information Propagation GNN")
    p.add_argument("--data_dir", type=str, default="./data")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden_dim", type=int, default=64)
    p.add_argument("--seq_len", type=int, default=60)
    p.add_argument("--device", type=str, default="cuda")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = get_config()
    cfg.data.data_dir = args.data_dir
    cfg.data.seq_len = args.seq_len
    cfg.train.epochs = args.epochs
    cfg.train.batch_size = args.batch_size
    cfg.train.lr = args.lr
    cfg.model.hidden_dim = args.hidden_dim
    cfg.train.device = args.device
    run_training(cfg)


if __name__ == "__main__":
    main()