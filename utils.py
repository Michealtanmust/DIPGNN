"""
utils.py - 工具函数
"""

import torch
import numpy as np


def get_device(config):
    """获取设备"""
    if torch.cuda.is_available() and config.device_ids:
        return torch.device(f'cuda:{config.device_ids[0]}')
    return torch.device('cpu')


def print_gpu_info():
    """打印GPU信息"""
    if torch.cuda.is_available():
        print(f"   CUDA版本: {torch.version.cuda}")
        print(f"   GPU数量: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"   GPU {i}: {torch.cuda.get_device_name(i)}")
            print(f"      显存总量: {torch.cuda.get_device_properties(i).total_memory / 1024**3:.2f} GB")
    else:
        print("   未检测到GPU，使用CPU")


def approx_auc(pred: torch.Tensor, label: torch.Tensor) -> float:
    """近似计算AUC"""
    if len(pred) == 0:
        return 0.5
    order = pred.argsort()
    label_sorted = label[order]
    pos_count = label.sum()
    neg_count = len(label) - pos_count
    if pos_count == 0 or neg_count == 0:
        return 0.5
    rank_sum = (label_sorted * torch.arange(1, len(label_sorted) + 1,
                                            device=pred.device)).sum()
    auc = (rank_sum - pos_count * (pos_count + 1) / 2) / (pos_count * neg_count)
    return auc.item()


def clear_gpu_cache():
    """清空GPU缓存"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()