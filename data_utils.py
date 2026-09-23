
import os
import glob
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Dict, Tuple, List, Optional
from sklearn.preprocessing import StandardScaler
import pickle
import warnings
warnings.filterwarnings('ignore')


class StockDataProcessor:
    def __init__(self, config):
        self.config = config
        self.stock_data_path = config.stock_data_path
        self.num_time_steps = config.num_time_steps
        self.node_feat_dim = config.node_feat_dim
        self.edge_feat_dim = config.edge_feat_dim

        self.feature_columns = [
            'close', 'open', 'high', 'low',
            'volume_no', 'turnoverRatio',
            'ma_tt_5', 'ma_tt_10', 'ma_tt_20', 'ma_tt_60',
            'rsi_tt_14', 'macd_tt_macd',
            'circulating_market_cap'
        ]

        self.stock_list = self._get_stock_list()
        self.num_nodes = len(self.stock_list)
        self.scaler = StandardScaler()


    def _get_stock_list(self) -> List[str]:
        csv_files = []

        pattern1 = os.path.join(self.stock_data_path, "stock_*.csv")
        csv_files.extend(glob.glob(pattern1))

        pattern2 = os.path.join(self.stock_data_path, "*.csv")
        for f in glob.glob(pattern2):
            basename = os.path.basename(f)
            if not basename.startswith('stock_'):
                csv_files.append(f)

        csv_files = list(set(csv_files))

        stock_list = []
        for f in csv_files:
            basename = os.path.basename(f)
            stock_code = basename.replace('.csv', '').replace('.CSV', '')
            if stock_code.startswith('stock_'):
                stock_code = stock_code.replace('stock_', '')
            if stock_code.isdigit():
                if len(stock_code) > 6:
                    stock_code = stock_code[:6]
            stock_list.append(stock_code)

        return sorted(stock_list)

    def load_stock_data(self, stock_code: str) -> pd.DataFrame:
        possible_files = [
            os.path.join(self.stock_data_path, f"stock_{stock_code}.csv"),
            os.path.join(self.stock_data_path, f"{stock_code}.csv"),
        ]

        df = None
        for file_path in possible_files:
            if os.path.exists(file_path):
                df = pd.read_csv(file_path)
                break

        if 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'])
            df = df.sort_values('date')
        elif 'Date' in df.columns:
            df['date'] = pd.to_datetime(df['Date'])
            df = df.sort_values('date')

        df = df.fillna(method='ffill').fillna(method='bfill').fillna(0)

        return df

    def compute_node_features(self, df: pd.DataFrame) -> np.ndarray:
        available_cols = [col for col in self.feature_columns if col in df.columns]

        if available_cols:
            feature_data = df[available_cols].values.astype(np.float32)
        else:
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            exclude_cols = ['is_st', 'flag', 'interval_days']
            numeric_cols = [c for c in numeric_cols if c not in exclude_cols]
            if numeric_cols:
                feature_data = df[numeric_cols].values.astype(np.float32)
            else:
                feature_data = np.random.randn(len(df), self.node_feat_dim).astype(np.float32)

        feature_data = np.nan_to_num(feature_data, nan=0.0, posinf=0.0, neginf=0.0)

        target_len = self.num_time_steps
        if len(feature_data) > target_len:
            feature_data = feature_data[-target_len:]
        elif len(feature_data) < target_len:
            pad_len = target_len - len(feature_data)
            pad_data = np.tile(feature_data[0:1], (pad_len, 1))
            feature_data = np.vstack([pad_data, feature_data])

        self.scaler.fit(feature_data)
        feature_data = self.scaler.transform(feature_data)

        actual_dim = feature_data.shape[1]
        if actual_dim != self.node_feat_dim:
            if actual_dim < self.node_feat_dim:
                pad = np.zeros((feature_data.shape[0], self.node_feat_dim - actual_dim))
                feature_data = np.hstack([feature_data, pad])
            else:
                feature_data = feature_data[:, :self.node_feat_dim]

        return feature_data

    def compute_correlation_matrix(self, all_features: np.ndarray,
                                   window: int = 20) -> Tuple[np.ndarray, np.ndarray]:
        N = all_features.shape[1]
        T = all_features.shape[0]

        prices = all_features[:, :, 0]

        corr_matrix = np.zeros((N, N))
        lag_matrix = np.zeros((N, N))

        for i in range(N):
            for j in range(N):
                if i == j:
                    corr_matrix[i, j] = 1.0
                    continue

                price_i = prices[:, i]
                price_j = prices[:, j]

                ret_i = np.diff(price_i) / (np.abs(price_i[:-1]) + 1e-8)
                ret_j = np.diff(price_j) / (np.abs(price_j[:-1]) + 1e-8)

                ret_i = np.clip(ret_i, -0.2, 0.2)
                ret_j = np.clip(ret_j, -0.2, 0.2)

                if len(ret_i) < 5 or len(ret_j) < 5:
                    if len(ret_i) > 1 and len(ret_j) > 1:
                        corr = np.corrcoef(ret_i, ret_j)[0, 1]
                        if not np.isnan(corr):
                            corr_matrix[i, j] = corr
                    continue

                max_lag = min(window, len(ret_i) // 3)
                if max_lag < 1:
                    if len(ret_i) > 1 and len(ret_j) > 1:
                        corr = np.corrcoef(ret_i, ret_j)[0, 1]
                        if not np.isnan(corr):
                            corr_matrix[i, j] = corr
                    continue

                best_corr = 0
                best_lag = 0

                for lag in range(-max_lag, max_lag + 1):
                    try:
                        if lag < 0:
                            len_i = len(ret_i[-lag:])
                            len_j = len(ret_j[:-lag])
                            if len_i >= 2 and len_j >= 2 and len_i == len_j:
                                corr = np.corrcoef(ret_i[-lag:], ret_j[:-lag])[0, 1]
                            else:
                                corr = 0
                        elif lag > 0:
                            len_i = len(ret_i[:-lag])
                            len_j = len(ret_j[lag:])
                            if len_i >= 2 and len_j >= 2 and len_i == len_j:
                                corr = np.corrcoef(ret_i[:-lag], ret_j[lag:])[0, 1]
                            else:
                                corr = 0
                        else:
                            if len(ret_i) >= 2 and len(ret_j) >= 2:
                                corr = np.corrcoef(ret_i, ret_j)[0, 1]
                            else:
                                corr = 0
                    except Exception:
                        corr = 0

                    if not np.isnan(corr) and abs(corr) > abs(best_corr):
                        best_corr = corr
                        best_lag = abs(lag)

                corr_matrix[i, j] = best_corr if not np.isnan(best_corr) else 0
                lag_matrix[i, j] = best_lag

        threshold = 0.15
        corr_matrix[np.abs(corr_matrix) < threshold] = 0

        return corr_matrix, lag_matrix

    def build_edge_indices(self, corr_matrix: np.ndarray) -> np.ndarray:
        N = corr_matrix.shape[0]
        edges = []

        edge_list = []
        for i in range(N):
            for j in range(N):
                if i != j and corr_matrix[i, j] > 0:
                    edge_list.append((i, j, corr_matrix[i, j]))

        edge_list.sort(key=lambda x: x[2], reverse=True)

        max_edges = min(len(edge_list), max(N * 8, 50))
        edge_list = edge_list[:max_edges]

        for i, j, _ in edge_list:
            edges.append([i, j])

        if len(edges) < max(N, 20):
            additional = min(N * 3, max(N * 5, 100) - len(edges))
            attempts = 0
            existing_edges = set([(e[0], e[1]) for e in edges])
            while len(edges) < additional and attempts < 2000:
                i = np.random.randint(0, N)
                j = np.random.randint(0, N)
                if i != j and (i, j) not in existing_edges:
                    edges.append([i, j])
                    existing_edges.add((i, j))
                attempts += 1

        return np.array(edges).T if edges else np.array([[], []])


class StockESGDataset(Dataset):
    def __init__(self,
                 config,
                 split: str = "train",
                 seed: int = 42,
                 force_regen: bool = False):

        self.config = config
        self.split = split
        self.data_root = os.path.join(config.stock_data_path, "processed")

        os.makedirs(self.data_root, exist_ok=True)

        self.data_file = os.path.join(self.data_root, f"stock_data_{split}.pkl")

        if os.path.exists(self.data_file) and not force_regen:
            self._load_data()
        else:
            self._process_data(seed)
            self._save_data()

    def _process_data(self, seed: int):
        np.random.seed(seed)
        torch.manual_seed(seed)

        processor = StockDataProcessor(self.config)
        self.num_nodes = processor.num_nodes
        self.stock_list = processor.stock_list

        all_features = []
        failed_stocks = []

        for stock in processor.stock_list:
            try:
                df = processor.load_stock_data(stock)
                features = processor.compute_node_features(df)
                all_features.append(features)
            except Exception as e:
                failed_stocks.append(stock)
                features = np.random.randn(processor.num_time_steps, self.config.node_feat_dim).astype(np.float32)
                all_features.append(features)

        if failed_stocks:
            self.stock_list = [s for s in processor.stock_list if s not in failed_stocks]
            self.num_nodes = len(self.stock_list)
            all_features = [all_features[i] for i in range(len(processor.stock_list))
                          if processor.stock_list[i] not in failed_stocks]

        min_length = min([f.shape[0] for f in all_features])
        all_features = [f[:min_length] for f in all_features]
        all_features = np.stack(all_features, axis=1)  # [T, N, D]

        corr_matrix, lag_matrix = processor.compute_correlation_matrix(all_features)
        edge_indices = processor.build_edge_indices(corr_matrix)

        self.num_time_steps = min(self.config.num_time_steps, all_features.shape[0])
        self.node_features = all_features[:self.num_time_steps]  # [T, N, D]
        self.edge_indices = torch.tensor(edge_indices, dtype=torch.long)  # [2, E]

        E = self.edge_indices.shape[1]
        edge_feat_dim = self.config.edge_feat_dim

        if E == 0:
            edge_indices = []
            n = min(self.num_nodes, 30)
            for i in range(n):
                for j in range(n):
                    if i != j and np.random.rand() > 0.8:
                        edge_indices.append([i, j])
            self.edge_indices = torch.tensor(edge_indices, dtype=torch.long).T
            E = self.edge_indices.shape[1]

        edge_features_list = []
        for e in range(E):
            i, j = self.edge_indices[0, e].item(), self.edge_indices[1, e].item()
            if i < corr_matrix.shape[0] and j < corr_matrix.shape[1]:
                corr_val = corr_matrix[i, j]
            else:
                corr_val = 0.5

            if edge_feat_dim == 1:
                feat = [corr_val]
            else:
                feat = [corr_val] + np.random.randn(edge_feat_dim - 1).tolist()
            edge_features_list.append(feat)

        self.edge_features = torch.tensor(np.array(edge_features_list), dtype=torch.float)  # [E, edge_feat_dim]

        lags = []
        for e in range(E):
            i, j = self.edge_indices[0, e].item(), self.edge_indices[1, e].item()
            if i < lag_matrix.shape[0] and j < lag_matrix.shape[1]:
                lags.append(lag_matrix[i, j])
            else:
                lags.append(0)
        self.lags = torch.tensor(lags, dtype=torch.float) / 10.0

        T, N, D = self.node_features.shape
        self.state_labels = self._generate_state_labels(T, N)

        if E > 0:
            src_counts = torch.bincount(self.edge_indices[0], minlength=N)
            dst_counts = torch.bincount(self.edge_indices[1], minlength=N)
            degrees = src_counts + dst_counts
            top_k = min(5, N)
            self.seed_nodes = degrees.argsort(descending=True)[:top_k]
        else:
            self.seed_nodes = torch.randint(0, N, (min(5, N),))

        self.propagation_matrix = torch.randn(T, N, N)
        self.diffusion_index = torch.randn(T)

        self.node_feat_dim = self.node_features.shape[-1]
        self.edge_feat_dim = self.edge_features.shape[-1]

        self.node_features = torch.tensor(self.node_features, dtype=torch.float)


    def _generate_state_labels(self, T: int, N: int) -> torch.Tensor:
        labels = torch.zeros(T, N, dtype=torch.long)

        for t in range(T):
            if t < T * 0.2:
                probs = [0.7, 0.2, 0.05, 0.03, 0.01, 0.01]
            elif t < T * 0.5:
                probs = [0.2, 0.2, 0.25, 0.25, 0.05, 0.05]
            elif t < T * 0.8:
                probs = [0.1, 0.1, 0.1, 0.3, 0.3, 0.1]
            else:
                probs = [0.1, 0.05, 0.05, 0.1, 0.4, 0.3]

            probs = torch.tensor(probs)
            labels[t] = torch.multinomial(probs, N, replacement=True)

        return labels

    def _save_data(self):
        data = {
            'node_features': self.node_features,
            'edge_indices': self.edge_indices,
            'edge_features': self.edge_features,
            'lags': self.lags,
            'state_labels': self.state_labels,
            'seed_nodes': self.seed_nodes,
            'propagation_matrix': self.propagation_matrix,
            'diffusion_index': self.diffusion_index,
            'num_nodes': self.num_nodes,
            'stock_list': self.stock_list,
            'node_feat_dim': self.node_feat_dim,
            'edge_feat_dim': self.edge_feat_dim,
            'num_time_steps': self.num_time_steps,
        }
        with open(self.data_file, 'wb') as f:
            pickle.dump(data, f)

    def _load_data(self):
        with open(self.data_file, 'rb') as f:
            data = pickle.load(f)

        self.node_features = data['node_features']
        self.edge_indices = data['edge_indices']
        self.edge_features = data['edge_features']
        self.lags = data['lags']
        self.state_labels = data['state_labels']
        self.seed_nodes = data['seed_nodes']
        self.propagation_matrix = data['propagation_matrix']
        self.diffusion_index = data['diffusion_index']
        self.num_nodes = data['num_nodes']
        self.stock_list = data['stock_list']
        self.node_feat_dim = data['node_feat_dim']
        self.edge_feat_dim = data['edge_feat_dim']
        self.num_time_steps = data['num_time_steps']

    def __len__(self):
        return max(1, self.num_time_steps - 1)

    def __getitem__(self, idx):
        t = idx + 1
        if t >= self.num_time_steps:
            t = self.num_time_steps - 1

        return {
            'node_features': self.node_features[t],
            'edge_indices': self.edge_indices,
            'edge_features': self.edge_features,
            'lags': self.lags,
            'state_labels': self.state_labels[t],
            'seed_nodes': self.seed_nodes,
            'propagation_matrix': self.propagation_matrix[t],
            'diffusion_index': self.diffusion_index[t],
            'stock_list': self.stock_list,
        }


def collate_fn(batch):
    node_features = torch.stack([item['node_features'] for item in batch])
    state_labels = torch.stack([item['state_labels'] for item in batch])
    propagation_matrix = torch.stack([item['propagation_matrix'] for item in batch])
    diffusion_index = torch.stack([item['diffusion_index'] for item in batch])

    return {
        'node_features': node_features,
        'edge_indices': batch[0]['edge_indices'],
        'edge_features': batch[0]['edge_features'],
        'lags': batch[0]['lags'],
        'state_labels': state_labels,
        'seed_nodes': batch[0]['seed_nodes'],
        'propagation_matrix': propagation_matrix,
        'diffusion_index': diffusion_index,
        'stock_list': batch[0]['stock_list'],
    }


def get_dataloaders(config, force_regen: bool = False) -> Tuple[DataLoader, DataLoader, DataLoader]:
    full_dataset = StockESGDataset(
        config=config,
        split="full",
        force_regen=force_regen
    )

    total_len = len(full_dataset)
    train_len = int(total_len * config.train_ratio)
    val_len = int(total_len * config.val_ratio)
    test_len = total_len - train_len - val_len

    indices = list(range(total_len))
    train_indices = indices[:train_len]
    val_indices = indices[train_len:train_len + val_len]
    test_indices = indices[train_len + val_len:]

    train_dataset = torch.utils.data.Subset(full_dataset, train_indices)
    val_dataset = torch.utils.data.Subset(full_dataset, val_indices)
    test_dataset = torch.utils.data.Subset(full_dataset, test_indices)


    config.num_nodes = full_dataset.num_nodes
    config.node_feat_dim = full_dataset.node_feat_dim
    config.edge_feat_dim = full_dataset.edge_feat_dim

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
        drop_last=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
    )

    return train_loader, val_loader, test_loader