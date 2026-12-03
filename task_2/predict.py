import torch
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm

from task_2.dataset import CTRDataset, load_item_embeddings
from task_2.din_model import DINModel


def predict(config: dict):
    # device = torch.device(config.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    device = torch.device("cpu")
    print(f"Predicting on: {device}")

    print("Loading item embeddings...")
    emb_table = load_item_embeddings(config["item_info_path"])

    print("Loading test dataset...")
    test_dataset = CTRDataset(config["test_path"], emb_table, is_test=True)
    test_loader  = DataLoader(
        test_dataset,
        batch_size=config["batch_size"] * 2,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )

    print("Loading model...")
    model = DINModel(config).to(device)
    model.load_state_dict(torch.load(config["checkpoint_path"], map_location=device))
    model.eval()

    all_ids, all_preds = [], []

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Generating predictions"):
            preds = model(
                batch["user_id"].to(device),
                batch["item_id"].to(device),
                batch["likes_level"].to(device),
                batch["views_level"].to(device),
                batch["hist_seq"].to(device),
                batch["target_emb"].to(device),
                batch["hist_embs"].to(device),
            )
            all_ids.append(batch["sample_id"].numpy())
            all_preds.append(preds.cpu().numpy())

    all_ids   = np.concatenate(all_ids)
    all_preds = np.concatenate(all_preds)

    submission = pd.DataFrame({"ID": all_ids, "pCTR": all_preds})
    submission = submission.sort_values("ID").reset_index(drop=True)
    submission.to_csv(config["submission_path"], index=False)

    print(f"\nSubmission saved to {config['submission_path']}")
    print(f"Shape: {submission.shape}")
    print(f"\nSample:")
    print(submission.head(10))
    print(f"\npCTR stats:")
    print(submission["pCTR"].describe())

    return submission