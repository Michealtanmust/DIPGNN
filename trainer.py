"""
trainer.py - DIPGNN训练器
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm
from typing import Dict, Optional
import numpy as np

from utils import approx_auc, clear_gpu_cache
from model import DIPGNN, DIPGNNLoss
from config import DIPGNNConfig


class DIPGNNTrainer:
    """支持GPU加速的训练器"""

    def __init__(self, model: DIPGNN, config: DIPGNNConfig):
        self.config = config

        from utils import get_device
        self.device = get_device(config)
        self.model = model.to(self.device)

        if len(config.device_ids) > 1:
            print(f"   使用 DataParallel 在 GPU {config.device_ids} 上训练")
            self.model = nn.DataParallel(self.model, device_ids=config.device_ids)
            self.model.device = self.device

        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay
        )

        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=config.max_epochs,
            eta_min=config.min_lr
        )

        self.criterion = DIPGNNLoss(config.alpha, config.beta_loss)

        self.use_amp = config.use_amp and torch.cuda.is_available()
        self.scaler = GradScaler() if self.use_amp else None

        if self.use_amp:
            print(f"   启用混合精度训练 (AMP)")

        self.grad_accum_steps = config.gradient_accumulation_steps
        self.train_losses = []
        self.val_losses = []

        clear_gpu_cache()

    def train_epoch(self, dataloader, epoch: int) -> Dict[str, float]:
        """训练一个epoch"""
        self.model.train()
        total_loss = 0.0
        total_state_loss = 0.0
        total_recon_loss = 0.0
        total_smooth_loss = 0.0
        num_batches = 0

        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{self.config.max_epochs}")

        self.optimizer.zero_grad()

        for batch_idx, batch in enumerate(pbar):
            batch = {k: v.to(self.device) if torch.is_tensor(v) else v
                    for k, v in batch.items()}

            if self.use_amp:
                with autocast():
                    predictions = self.model(
                        batch['node_features'],
                        batch['edge_indices'],
                        batch['edge_features'],
                        batch['lags'],
                    )
                    targets = {
                        'state_labels': batch['state_labels'],
                        'node_features': batch['node_features'],
                    }
                    losses = self.criterion(predictions, targets)
                    loss = losses['L_total'] / self.grad_accum_steps

                self.scaler.scale(loss).backward()

                if (batch_idx + 1) % self.grad_accum_steps == 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config.clip_grad_norm
                    )
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad()
            else:
                predictions = self.model(
                    batch['node_features'],
                    batch['edge_indices'],
                    batch['edge_features'],
                    batch['lags'],
                )
                targets = {
                    'state_labels': batch['state_labels'],
                    'node_features': batch['node_features'],
                }
                losses = self.criterion(predictions, targets)
                loss = losses['L_total'] / self.grad_accum_steps

                loss.backward()

                if (batch_idx + 1) % self.grad_accum_steps == 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config.clip_grad_norm
                    )
                    self.optimizer.step()
                    self.optimizer.zero_grad()

            total_loss += losses['L_total'].item()
            total_state_loss += losses['L_state'].item()
            total_recon_loss += losses['L_recon'].item()
            total_smooth_loss += losses['L_smooth'].item()
            num_batches += 1

            pbar.set_postfix({
                'loss': f"{losses['L_total'].item():.4f}",
                'state': f"{losses['L_state'].item():.4f}",
            })

        if (batch_idx + 1) % self.grad_accum_steps != 0:
            if self.use_amp:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.clip_grad_norm
                )
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.clip_grad_norm
                )
                self.optimizer.step()
            self.optimizer.zero_grad()

        self.scheduler.step()
        clear_gpu_cache()

        return {
            'loss': total_loss / num_batches,
            'state_loss': total_state_loss / num_batches,
            'recon_loss': total_recon_loss / num_batches,
            'smooth_loss': total_smooth_loss / num_batches,
        }

    def evaluate(self, dataloader, desc: str = "Evaluating") -> Dict[str, float]:
        """评估模型"""
        self.model.eval()
        total_loss = 0.0
        num_batches = 0

        pbar = tqdm(dataloader, desc=desc)

        with torch.no_grad():
            for batch in pbar:
                batch = {k: v.to(self.device) if torch.is_tensor(v) else v
                        for k, v in batch.items()}

                if self.use_amp:
                    with autocast():
                        predictions = self.model(
                            batch['node_features'],
                            batch['edge_indices'],
                            batch['edge_features'],
                            batch['lags'],
                        )
                        targets = {
                            'state_labels': batch['state_labels'],
                            'node_features': batch['node_features'],
                        }
                        losses = self.criterion(predictions, targets)
                else:
                    predictions = self.model(
                        batch['node_features'],
                        batch['edge_indices'],
                        batch['edge_features'],
                        batch['lags'],
                    )
                    targets = {
                        'state_labels': batch['state_labels'],
                        'node_features': batch['node_features'],
                    }
                    losses = self.criterion(predictions, targets)

                total_loss += losses['L_total'].item()
                num_batches += 1
                pbar.set_postfix({'loss': f"{losses['L_total'].item():.4f}"})

        clear_gpu_cache()
        return {'loss': total_loss / num_batches}

    def compute_metrics(self, predictions: Dict[str, torch.Tensor],
                       targets: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """计算评估指标"""
        metrics = {}

        p = predictions['p']
        labels = targets['state_labels']

        if p.dim() == 3:
            p = p.unsqueeze(1)
            labels = labels.unsqueeze(1)

        B, T, N, C = p.shape
        pred_labels = p.argmax(dim=-1)

        conf_matrix = torch.zeros(C, C, device=p.device)
        for b in range(B):
            for t in range(T):
                for i in range(N):
                    conf_matrix[labels[b, t, i], pred_labels[b, t, i]] += 1

        f1_per_class = []
        for c in range(C):
            tp = conf_matrix[c, c]
            fp = conf_matrix[:, c].sum() - tp
            fn = conf_matrix[c, :].sum() - tp
            precision = tp / (tp + fp + 1e-8)
            recall = tp / (tp + fn + 1e-8)
            f1 = 2 * precision * recall / (precision + recall + 1e-8)
            f1_per_class.append(f1)

        rho = torch.tensor(self.config.rho, device=p.device)
        metrics['wF1'] = (torch.tensor(f1_per_class) * rho).sum().item()

        i_e2_pred = p[:, :, :, 2] + p[:, :, :, 3]
        i_e2_label = ((labels == 2) | (labels == 3)).float()
        metrics['AUC_I_E2'] = approx_auc(i_e2_pred.flatten(), i_e2_label.flatten())

        if 'F' in predictions and 'propagation_matrix' in targets:
            F_pred = predictions['F'].reshape(-1)
            F_true = targets['propagation_matrix'].reshape(-1)
            F_pred_prob = F.softmax(F_pred, dim=0)
            F_true_prob = F.softmax(F_true, dim=0)
            kl_div = (F_true_prob * (torch.log(F_true_prob + 1e-8) -
                                    torch.log(F_pred_prob + 1e-8))).sum()
            metrics['KL_div'] = kl_div.item()

        if 'Theta' in predictions and 'diffusion_index' in targets:
            Theta_pred = predictions['Theta'].reshape(-1)
            Theta_true = targets['diffusion_index'].reshape(-1)
            rmse = torch.sqrt(F.mse_loss(Theta_pred, Theta_true))
            metrics['RMSE'] = rmse.item()
            mape = torch.abs((Theta_true - Theta_pred) / (Theta_true + 1e-8)).mean()
            metrics['MAPE'] = mape.item()

        return metrics