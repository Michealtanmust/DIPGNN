import torch
import numpy as np


def get_device(config):
    if torch.cuda.is_available() and config.device_ids:
        return torch.device(f'cuda:{config.device_ids[0]}')
    return torch.device('cpu')


def print_gpu_info():
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            print(f"   GPU {i}: {torch.cuda.get_device_name(i)}")
    else:
        print("not GPU，use CPU")


def approx_auc(pred: torch.Tensor, label: torch.Tensor) -> float:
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
    if torch.cuda.is_available():
        torch.cuda.empty_cache()