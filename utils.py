"""Data loading, preprocessing, graph construction, and metrics."""
import os
import glob
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from typing import List, Tuple, Dict, Optional
from sklearn.metrics import f1_score, roc_auc_score


# ------------------------------------------------------------------ #
#  Basic utilities
# ------------------------------------------------------------------ #
def set_seed(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


# ------------------------------------------------------------------ #
#  Data loading
# ------------------------------------------------------------------ #
NON_FEATURE_COLS = {"date", "flag", "is_st"}

PRIORITY_COLS = [
    "open", "high", "low", "close", "volume_no", "amount",
    "turnoverRatio", "pre_close", "circulating_cap",
    "circulating_market_cap",
]


def _select_feature_columns(df: pd.DataFrame) -> List[str]:
    """Select numeric feature columns from a single CSV."""
    cols = []
    for c in df.columns:
        if c in NON_FEATURE_COLS:
            continue
        if not pd.api.types.is_numeric_dtype(df[c]):
            continue
        cols.append(c)
    ordered = [c for c in PRIORITY_COLS if c in cols]
    ordered += [c for c in cols if c not in ordered]
    return ordered


def load_single_csv(path: str) -> pd.DataFrame:
    """Load a single CSV, clean and sort by date."""
    df = pd.read_csv(path)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(axis=1, how="all")
    return df


def build_node_features(df: pd.DataFrame, feature_cols: List[str]) -> np.ndarray:
    """
    Build node feature matrix (T, F).
    - Missing columns filled with 0
    - Non-numeric values treated as NaN
    - Forward/backward fill, then median imputation
    """
    n = len(df)
    F = len(feature_cols)
    sub = np.zeros((n, F), dtype=np.float32)
    for k, c in enumerate(feature_cols):
        if c in df.columns:
            sub[:, k] = pd.to_numeric(df[c], errors="coerce").values
    sub_df = pd.DataFrame(sub, columns=feature_cols)
    sub_df = sub_df.ffill().bfill()
    med = sub_df.median(numeric_only=True)
    sub_df = sub_df.fillna(med).fillna(0.0)
    return sub_df.values.astype(np.float32)


def estimate_lag_edges(series_list: List[np.ndarray],
                       corr_window: int = 90,
                       threshold: float = 0.2) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build directed edges from cross-correlation peak lags in the pre-event window.
    Returns:
        adj  : (N, N) adjacency matrix (1 = edge exists)
        lags : (N, N) lag in days
    """
    n = len(series_list)
    adj = np.zeros((n, n), dtype=np.float32)
    lags = np.zeros((n, n), dtype=np.int64)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            xi, xj = series_list[i], series_list[j]
            L = min(len(xi), len(xj), corr_window)
            if L < 10:
                continue
            a = xi[-L:]
            b = xj[-L:]
            a = (a - a.mean()) / (a.std() + 1e-8)
            b = (b - b.mean()) / (b.std() + 1e-8)
            max_corr, best_lag = 0.0, 0
            max_lag = min(L // 2, 20)
            for lag in range(max_lag + 1):
                if lag == 0:
                    c = float(np.mean(a * b))
                else:
                    c = float(np.mean(a[:-lag] * b[lag:]))
                if abs(c) > abs(max_corr):
                    max_corr, best_lag = c, lag
            if abs(max_corr) >= threshold:
                adj[i, j] = 1.0
                lags[i, j] = best_lag
    return adj, lags


# ------------------------------------------------------------------ #
#  Weakly supervised state labels
# ------------------------------------------------------------------ #
def make_state_labels(df: pd.DataFrame) -> np.ndarray:
    """
    Map cumulative abnormal returns and volatility to 6-state labels:
        S  (0): calm
        E1 (1): early exposure -- small gain + low volatility
        E2 (2): late exposure  -- medium gain + medium volatility
        I  (3): infected      -- large move + high volatility
        R  (4): recovered     -- mean reversion
        D  (5): dead          -- extreme drawdown / liquidity dry-up
    """
    if "close" not in df.columns:
        return np.zeros(len(df), dtype=np.int64)
    close = df["close"].values.astype(np.float64)
    ret = np.zeros_like(close)
    ret[1:] = np.diff(close) / (close[:-1] + 1e-8)
    win = 20
    cum = pd.Series(ret).rolling(win, min_periods=1).sum().values
    vol = pd.Series(ret).rolling(win, min_periods=1).std().fillna(0).values

    labels = np.zeros(len(close), dtype=np.int64)
    for t in range(len(close)):
        c, v = cum[t], vol[t]
        if abs(c) < 0.02 and v < 0.02:
            labels[t] = 0  # S
        elif 0.02 <= abs(c) < 0.05 and v < 0.03:
            labels[t] = 1  # E1
        elif 0.05 <= abs(c) < 0.10 and v < 0.05:
            labels[t] = 2  # E2
        elif abs(c) >= 0.10 and v < 0.08:
            labels[t] = 3  # I
        elif abs(c) < 0.05 and v >= 0.05:
            labels[t] = 4  # R
        else:
            labels[t] = 5  # D
    return labels


# ------------------------------------------------------------------ #
#  Dataset
# ------------------------------------------------------------------ #
class ESGEventDataset(Dataset):
    """Each sample = (x, adj, lags, labels, meta)."""

    def __init__(self, samples: List[Dict]):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        return {
            "x": torch.from_numpy(s["x"]),            # (N, T, F)
            "adj": torch.from_numpy(s["adj"]),        # (N, N)
            "lags": torch.from_numpy(s["lags"]),      # (N, N)
            "labels": torch.from_numpy(s["labels"]),  # (N, T)
            "node_ids": torch.arange(s["x"].shape[0]),
        }


def collate_fn(batch):
    """Collate variable-length graphs into a list."""
    return batch


def build_samples_from_dir(cfg, split: str = "train") -> List[Dict]:
    """
    Read all CSVs from data_dir and build a list of samples.
    Key steps:
        1. Pre-scan all files to find common feature columns (avoid KeyError)
        2. Build features per file with tolerance
        3. Global standardization
        4. Time-based split
    """
    files = sorted(glob.glob(os.path.join(cfg.data.data_dir, cfg.data.file_pattern)))
    if len(files) == 0:
        raise FileNotFoundError(f"No CSV files found in {cfg.data.data_dir}")

    # ---------- Step 1: pre-scan for common feature columns ----------
    file_dfs = []
    common_cols = None
    for fpath in files:
        try:
            df = load_single_csv(fpath)
        except Exception as e:
            print(f"[Warn] Skip {fpath}: {e}")
            continue
        if len(df) < cfg.data.seq_len + cfg.data.corr_window:
            print(f"[Warn] Skip {fpath}: too short ({len(df)} rows)")
            continue
        cols = set(_select_feature_columns(df))
        common_cols = cols if common_cols is None else (common_cols & cols)
        file_dfs.append((fpath, df))

    if common_cols is None or len(common_cols) == 0:
        raise RuntimeError("No valid CSV files or no common feature columns found.")

    ordered = [c for c in PRIORITY_COLS if c in common_cols]
    ordered += sorted([c for c in common_cols if c not in ordered])
    feature_cols = ordered
    cfg.data.feature_cols = feature_cols
    cfg.data.input_dim = len(feature_cols)
    print(f"[Data] {len(file_dfs)} valid files, {len(feature_cols)} common feature columns")

    # ---------- Step 2: build samples per file ----------
    all_samples = []
    for fpath, df in file_dfs:
        feats = build_node_features(df, feature_cols)   # (T, F)
        labels = make_state_labels(df)                  # (T,)

        close = df["close"].values.astype(np.float32) if "close" in df.columns \
            else np.zeros(len(df), dtype=np.float32)
        adj, lags = estimate_lag_edges(
            [close],
            corr_window=cfg.data.corr_window,
            threshold=cfg.data.edge_threshold,
        )
        n_nodes = 1
        adj = adj + np.eye(n_nodes, dtype=np.float32)

        T = len(feats)
        step = max(cfg.data.seq_len // 2, 1)
        for start in range(cfg.data.corr_window, T - cfg.data.seq_len, step):
            end = start + cfg.data.seq_len
            sample = {
                "x": feats[start:end][None, ...].astype(np.float32),   # (1, T, F)
                "adj": adj.astype(np.float32),                          # (1, 1)
                "lags": lags.astype(np.int64),                          # (1, 1)
                "labels": labels[start:end][None, :].astype(np.int64),  # (1, T)
            }
            all_samples.append(sample)

    if len(all_samples) == 0:
        raise RuntimeError(
            f"No samples built. Check seq_len ({cfg.data.seq_len}) "
            f"and corr_window ({cfg.data.corr_window}) vs data length."
        )

    # ---------- Step 3: global standardization ----------
    if cfg.data.standardize:
        all_x = np.concatenate(
            [s["x"].reshape(-1, s["x"].shape[-1]) for s in all_samples], 0
        )
        mean = all_x.mean(0, keepdims=True)
        std = all_x.std(0, keepdims=True) + 1e-6
        for s in all_samples:
            s["x"] = (s["x"] - mean[None, None, :]) / std[None, None, :]

    # ---------- Step 4: time-based split ----------
    n = len(all_samples)
    n_train = int(n * cfg.data.train_ratio)
    n_val = int(n * cfg.data.val_ratio)
    if split == "train":
        return all_samples[:n_train]
    elif split == "val":
        return all_samples[n_train:n_train + n_val]
    else:
        return all_samples[n_train + n_val:]


# ------------------------------------------------------------------ #
#  Metrics
# ------------------------------------------------------------------ #
def weighted_f1(y_true, y_pred, num_states=6):
    return f1_score(y_true, y_pred, average="weighted", zero_division=0)


def auc_i_e(y_true, y_prob, num_states=6):
    """Joint I/E detection AUC."""
    y_bin = ((y_true == 1) | (y_true == 2) | (y_true == 3)).astype(int)
    p_bin = y_prob[:, 1:4].sum(axis=1)
    try:
        return roc_auc_score(y_bin, p_bin)
    except ValueError:
        return 0.5


def kl_divergence(p: np.ndarray, q: np.ndarray, eps=1e-8):
    p = p + eps
    q = q + eps
    return float(np.sum(p * np.log(p / q)))


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def mape(a, b, eps=1e-8):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.mean(np.abs((a - b) / (np.abs(a) + eps))) * 100)