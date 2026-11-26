import torch
import numpy as np
import polars as pl
from torch.utils.data import DataLoader
from tqdm import tqdm

from task_1.dataset import ItemFeatureDataset
from task_1.fusion_model import MultimodalFusionModel


def generate_embeddings(config, model, item_dataset):
    device = torch.device(config.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    model  = model.to(device)
    model.eval()

    loader = DataLoader(item_dataset, batch_size=config.get("batch_size", 512), shuffle=False)
    all_ids, all_embs = [], []

    print("Generating embeddings for all items...")
    with torch.no_grad():
        for batch in tqdm(loader):
            emb = model(
                batch["txt_emb"].to(device),
                batch["img_emb"].to(device),
                batch["tags"].to(device),
                batch["likes_level"].to(device),
                batch["views_level"].to(device),
            )
            all_ids.append(batch["item_id"].cpu().numpy())
            all_embs.append(emb.cpu().numpy())

    all_ids  = np.concatenate(all_ids)
    all_embs = np.concatenate(all_embs)
    print(f"Generated {len(all_ids)} embeddings. Shape: {all_embs.shape}")

    # Load item_info and overwrite item_emb column
    item_info  = pl.read_parquet(config["item_info_path"])
    id_to_emb  = {int(iid): emb.tolist() for iid, emb in zip(all_ids, all_embs)}

    new_embs = []
    for row_id in item_info["item_id"].to_list():
        if row_id == 0:
            new_embs.append([0.0] * 128)
        else:
            new_embs.append(id_to_emb.get(row_id, [0.0] * 128))

    item_info = item_info.with_columns(pl.Series("item_emb", new_embs))
    item_info.write_parquet(config["item_info_path"])
    print(f"item_info.parquet updated at {config['item_info_path']}")

    np.save(config["output_emb_npy"], {"ids": all_ids, "embs": all_embs})
    print(f"Raw embeddings saved to {config['output_emb_npy']}")

    return all_ids, all_embs