import torch
import torch.nn as nn
import torch.nn.functional as F


class MultimodalFusionModel(nn.Module):
    def __init__(
        self,
        txt_dim=768,
        img_dim=1024,
        num_tags=11740,
        tag_emb_dim=64,
        num_levels=11,
        level_emb_dim=16,
        proj_dim=256,
        output_dim=128,
        dropout=0.1,
    ):
        super().__init__()

        self.txt_proj = nn.Sequential(
            nn.Linear(txt_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.img_proj = nn.Sequential(
            nn.Linear(img_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        self.tag_emb   = nn.Embedding(num_tags + 1, tag_emb_dim, padding_idx=0)
        self.likes_emb = nn.Embedding(num_levels, level_emb_dim, padding_idx=0)
        self.views_emb = nn.Embedding(num_levels, level_emb_dim, padding_idx=0)

        fused_dim = proj_dim + proj_dim + tag_emb_dim + level_emb_dim + level_emb_dim
        self.fusion_mlp = nn.Sequential(
            nn.Linear(fused_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, output_dim),
        )

    def forward(self, txt_emb, img_emb, tags, likes_level, views_level):
        txt_out   = self.txt_proj(txt_emb)
        img_out   = self.img_proj(img_emb)
        tag_out   = self._tag_pool(tags)
        likes_out = self.likes_emb(likes_level)
        views_out = self.views_emb(views_level)

        fused = torch.cat([txt_out, img_out, tag_out, likes_out, views_out], dim=-1)
        out   = self.fusion_mlp(fused)
        out   = F.normalize(out, p=2, dim=-1)
        return out

    def _tag_pool(self, tags):
        emb     = self.tag_emb(tags)
        mask    = (tags != 0).float()
        num_tags = mask.sum(dim=1, keepdim=True).clamp(min=1)
        pooled  = (emb * mask.unsqueeze(-1)).sum(dim=1) / num_tags
        return pooled


class BPRLoss(nn.Module):
    def forward(self, user_emb, item_emb):
        scores      = torch.matmul(user_emb, item_emb.T)
        pos_scores  = scores.diag()
        B           = scores.size(0)
        mask        = ~torch.eye(B, dtype=torch.bool, device=scores.device)
        pos_expanded = pos_scores.unsqueeze(1).expand(B, B)
        diff        = scores - pos_expanded
        loss        = F.softplus(diff[mask]).mean()
        return loss