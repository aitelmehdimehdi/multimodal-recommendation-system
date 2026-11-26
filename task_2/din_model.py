import torch
import torch.nn as nn


class DINAttention(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.attn_mlp = nn.Sequential(
            nn.Linear(input_dim * 4, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, target, history, mask):
        L = history.size(1)
        target_exp = target.unsqueeze(1).expand(-1, L, -1)
        attn_input = torch.cat([
            history,
            target_exp,
            history - target_exp,
            history * target_exp,
        ], dim=-1)
        attn_scores = self.attn_mlp(attn_input).squeeze(-1)
        attn_scores = attn_scores.masked_fill(mask == 0, -1e9)
        attn_weights = torch.softmax(attn_scores, dim=-1)
        return (attn_weights.unsqueeze(-1) * history).sum(dim=1)


class DINModel(nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        c = config

        self.user_emb  = nn.Embedding(c["num_users"],  c["user_emb_dim"],  padding_idx=0)
        self.item_emb  = nn.Embedding(c["num_items"],  c["item_emb_dim"],  padding_idx=0)
        self.likes_emb = nn.Embedding(c["num_levels"], c["level_emb_dim"], padding_idx=0)
        self.views_emb = nn.Embedding(c["num_levels"], c["level_emb_dim"], padding_idx=0)

        self.din_id = DINAttention(c["item_emb_dim"])
        self.din_mm = DINAttention(c["multimodal_dim"])

        total_dim = (
            c["user_emb_dim"]   +
            c["item_emb_dim"]   +
            c["multimodal_dim"] +
            c["level_emb_dim"]  +
            c["level_emb_dim"]  +
            c["item_emb_dim"]   +
            c["multimodal_dim"]
        )

        self.mlp = nn.Sequential(
            nn.Linear(total_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(c["dropout"]),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(c["dropout"]),
            nn.Linear(128, 1),
        )

    def forward(self, user_id, item_id, likes_level, views_level,
                hist_seq, target_emb, hist_embs):
        u  = self.user_emb(user_id)
        it = self.item_emb(item_id)
        lk = self.likes_emb(likes_level)
        vw = self.views_emb(views_level)

        hist_id_embs = self.item_emb(hist_seq)
        mask = (hist_seq != 0).float()

        user_interest_id = self.din_id(it, hist_id_embs, mask)
        user_interest_mm = self.din_mm(target_emb, hist_embs, mask)

        x = torch.cat([u, it, target_emb, lk, vw,
                       user_interest_id, user_interest_mm], dim=-1)
        return torch.sigmoid(self.mlp(x).squeeze(-1))