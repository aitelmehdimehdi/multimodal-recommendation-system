import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm

from task_1.dataset import ItemFeatureDataset, InteractionDataset
from task_1.fusion_model import MultimodalFusionModel, BPRLoss


def build_item_emb_lookup(model, item_dataset, device, batch_size=512):
    model.eval()
    loader = DataLoader(item_dataset, batch_size=batch_size, shuffle=False)
    all_ids, all_embs = [], []

    with torch.no_grad():
        for batch in loader:
            emb = model(
                batch["txt_emb"].to(device),
                batch["img_emb"].to(device),
                batch["tags"].to(device),
                batch["likes_level"].to(device),
                batch["views_level"].to(device),
            )
            all_ids.append(batch["item_id"].numpy())
            all_embs.append(emb.cpu().numpy())

    all_ids  = np.concatenate(all_ids)
    all_embs = np.concatenate(all_embs)

    max_id    = int(all_ids.max())
    emb_table = np.zeros((max_id + 1, all_embs.shape[1]), dtype=np.float32)
    emb_table[all_ids] = all_embs
    return torch.tensor(emb_table)


def compute_user_emb(hist_seq, emb_table, device):
    hist_seq_clamped = hist_seq.clamp(0, emb_table.size(0) - 1)
    hist_embs = emb_table[hist_seq_clamped].to(device)
    mask      = (hist_seq != 0).float().to(device)
    num_valid = mask.sum(dim=1, keepdim=True).clamp(min=1)
    user_emb  = (hist_embs * mask.unsqueeze(-1)).sum(dim=1) / num_valid
    return user_emb


def train(config):
    device = torch.device(config.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Training on: {device}")

    print("Loading item features...")
    item_dataset = ItemFeatureDataset(config["item_raw_path"])

    print("Loading interactions...")
    interaction_dataset = InteractionDataset(config["train_path"], item_dataset)

    train_loader = DataLoader(
        interaction_dataset,
        batch_size=config.get("batch_size", 1024),
        shuffle=True,
        num_workers=2,
        pin_memory=True,
        drop_last=True,
    )

    model     = MultimodalFusionModel(dropout=config.get("dropout", 0.1)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.get("lr", 1e-3), weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.get("epochs", 10))
    criterion = BPRLoss()

    emb_refresh_every = config.get("emb_refresh_every", 2)
    emb_table = None

    for epoch in range(1, config.get("epochs", 10) + 1):

        if emb_table is None or (epoch - 1) % emb_refresh_every == 0:
            print(f"  [Epoch {epoch}] Refreshing item embedding table...")
            emb_table = build_item_emb_lookup(model, item_dataset, device)

        model.train()
        total_loss, num_batches = 0.0, 0

        for batch in tqdm(train_loader, desc=f"Epoch {epoch}"):
            pos_item_ids = batch["pos_item_id"]
            hist_seq     = batch["hist_seq"]

            idxs     = torch.tensor(
                [interaction_dataset.id_to_idx.get(int(i), 0) for i in pos_item_ids],
                dtype=torch.long
            )
            pos_items = item_dataset[idxs]

            pos_emb  = model(
                pos_items["txt_emb"].to(device),
                pos_items["img_emb"].to(device),
                pos_items["tags"].to(device),
                pos_items["likes_level"].to(device),
                pos_items["views_level"].to(device),
            )

            user_emb = compute_user_emb(hist_seq, emb_table, device)
            loss     = criterion(user_emb, pos_emb)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss  += loss.item()
            num_batches += 1

        scheduler.step()
        print(f"Epoch {epoch}/{config.get('epochs', 10)} | Loss: {total_loss/num_batches:.4f} | LR: {scheduler.get_last_lr()[0]:.6f}")

    torch.save(model.state_dict(), config["checkpoint_path"])
    print(f"Model saved to {config['checkpoint_path']}")
    return model, item_dataset