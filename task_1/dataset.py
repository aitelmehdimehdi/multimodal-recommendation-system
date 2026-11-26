import torch
from torch.utils.data import Dataset
import polars as pl
import numpy as np


class ItemFeatureDataset(Dataset):
    def __init__(self, item_raw_path: str, max_tags: int = 13):
        self.max_tags = max_tags
        df = pl.read_parquet(item_raw_path)

        self.item_ids  = df["item_id"].to_numpy()
        self.txt_emb   = np.stack(df["txt_emb_BERT"].to_list()).astype(np.float32)
        self.img_emb   = np.stack(df["img_emb_CLIPRN50"].to_list()).astype(np.float32)
        self.likes_level = df["likes_level"].to_numpy().astype(np.int64)
        self.views_level = df["views_level"].to_numpy().astype(np.int64)

        raw_tags = df["item_tags"].to_list()
        self.tags = self._pad_tags(raw_tags)

    def _pad_tags(self, raw_tags):
        out = np.zeros((len(raw_tags), self.max_tags), dtype=np.int64)
        for i, tags in enumerate(raw_tags):
            tags = list(tags)
            length = min(len(tags), self.max_tags)
            if length > 0:
                out[i, :length] = tags[:length]
        return out

    def __len__(self):
        return len(self.item_ids)

    def __getitem__(self, idx):
        return {
            "item_id":     torch.tensor(self.item_ids[idx],    dtype=torch.long),
            "txt_emb":     torch.tensor(self.txt_emb[idx],     dtype=torch.float32),
            "img_emb":     torch.tensor(self.img_emb[idx],     dtype=torch.float32),
            "tags":        torch.tensor(self.tags[idx],        dtype=torch.long),
            "likes_level": torch.tensor(self.likes_level[idx], dtype=torch.long),
            "views_level": torch.tensor(self.views_level[idx], dtype=torch.long),
        }


class InteractionDataset(Dataset):
    def __init__(self, interaction_path: str, item_dataset: ItemFeatureDataset):
        df = pl.read_parquet(interaction_path)
        df = df.filter(pl.col("label") == 1)

        self.pos_item_ids = df["item_id"].to_numpy().astype(np.int64)
        self.hist_seqs    = np.stack(df["hist_seq"].to_list()).astype(np.int64)

        self.id_to_idx = {
            int(iid): i for i, iid in enumerate(item_dataset.item_ids)
        }

    def __len__(self):
        return len(self.pos_item_ids)

    def __getitem__(self, idx):
        return {
            "pos_item_id": torch.tensor(self.pos_item_ids[idx], dtype=torch.long),
            "hist_seq":    torch.tensor(self.hist_seqs[idx],    dtype=torch.long),
        }