import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score
import numpy as np
from tqdm import tqdm

from task_2.dataset import CTRDataset, load_item_embeddings
from task_2.din_model import DINModel


def evaluate(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in loader:
            preds = model(
                batch["user_id"].to(device),
                batch["item_id"].to(device),
                batch["likes_level"].to(device),
                batch["views_level"].to(device),
                batch["hist_seq"].to(device),
                batch["target_emb"].to(device),
                batch["hist_embs"].to(device),
            )
            all_preds.append(preds.cpu().numpy())
            all_labels.append(batch["label"].cpu().numpy())
    return roc_auc_score(np.concatenate(all_labels), np.concatenate(all_preds))


def train(config: dict):
    device = torch.device(config.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Training on: {device}")

    print("Loading item embeddings...")
    emb_table = load_item_embeddings(config["item_info_path"])

    print("Loading datasets...")
    train_dataset = CTRDataset(config["train_path"], emb_table)
    valid_dataset = CTRDataset(config["valid_path"], emb_table)

    train_loader = DataLoader(train_dataset, batch_size=config["batch_size"],
                              shuffle=True,  num_workers=4, pin_memory=True)
    valid_loader = DataLoader(valid_dataset, batch_size=config["batch_size"] * 2,
                              shuffle=False, num_workers=4, pin_memory=True)

    model     = DINModel(config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    criterion = nn.BCELoss()
    best_auc  = 0.0

    for epoch in range(1, config["epochs"] + 1):
        model.train()
        total_loss, num_batches = 0.0, 0

        for batch in tqdm(train_loader, desc=f"Epoch {epoch}"):
            preds = model(
                batch["user_id"].to(device),
                batch["item_id"].to(device),
                batch["likes_level"].to(device),
                batch["views_level"].to(device),
                batch["hist_seq"].to(device),
                batch["target_emb"].to(device),
                batch["hist_embs"].to(device),
            )
            loss = criterion(preds, batch["label"].to(device))
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss  += loss.item()
            num_batches += 1

        auc = evaluate(model, valid_loader, device)
        print(f"Epoch {epoch}/{config['epochs']} | Loss: {total_loss/num_batches:.4f} | AUC: {auc:.4f}")

        if auc > best_auc:
            best_auc = auc
            torch.save(model.state_dict(), config["checkpoint_path"])
            print(f"  → Best AUC: {best_auc:.4f} — saved")

    print(f"\nDone. Best AUC: {best_auc:.4f}")
    return model, emb_table