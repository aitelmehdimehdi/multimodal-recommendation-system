import torch
from torch.utils.data import Dataset
import polars as pl
import numpy as np


def load_item_embeddings(item_info_path: str):
    item_info = pl.read_parquet(item_info_path)
    item_ids  = item_info["item_id"].to_numpy()
    item_embs = np.stack(item_info["item_emb"].to_list()).astype(np.float32)
    max_id    = int(item_ids.max())
    emb_table = np.zeros((max_id + 1, item_embs.shape[1]), dtype=np.float32)
    emb_table[item_ids] = item_embs
    return emb_table


class CTRDataset(Dataset):
    def __init__(self, parquet_path: str, emb_table: np.ndarray, is_test: bool = False):
        df = pl.read_parquet(parquet_path)
        self.is_test   = is_test
        self.emb_table = emb_table

        self.user_ids    = df["user_id"].to_numpy().astype(np.int64)
        self.item_ids    = df["item_id"].to_numpy().astype(np.int64)
        self.likes_level = df["likes_level"].to_numpy().astype(np.int64)
        self.views_level = df["views_level"].to_numpy().astype(np.int64)
        self.hist_seqs   = np.stack(df["hist_seq"].to_list()).astype(np.int64)

        if is_test:
            # Pas de colonne ID → utilise l'index de la ligne comme ID
            self.sample_ids = np.arange(len(df), dtype=np.int64)
            self.labels     = None
        else:
            self.labels = df["label"].to_numpy().astype(np.float32)

    def __len__(self):
        return len(self.user_ids)

    def __getitem__(self, idx):
        item_id  = self.item_ids[idx]
        hist_seq = self.hist_seqs[idx]

        target_emb = self.emb_table[min(item_id, len(self.emb_table) - 1)]
        hist_embs  = self.emb_table[np.clip(hist_seq, 0, len(self.emb_table) - 1)]

        sample = {
            "user_id":     torch.tensor(self.user_ids[idx],    dtype=torch.long),
            "item_id":     torch.tensor(item_id,               dtype=torch.long),
            "likes_level": torch.tensor(self.likes_level[idx], dtype=torch.long),
            "views_level": torch.tensor(self.views_level[idx], dtype=torch.long),
            "hist_seq":    torch.tensor(hist_seq,              dtype=torch.long),
            "target_emb":  torch.tensor(target_emb,            dtype=torch.float32),
            "hist_embs":   torch.tensor(hist_embs,             dtype=torch.float32),
        }

        if not self.is_test:
            sample["label"] = torch.tensor(self.labels[idx], dtype=torch.float32)
        else:
            sample["sample_id"] = torch.tensor(self.sample_ids[idx], dtype=torch.long)

        return sample