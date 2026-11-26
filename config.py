DATA_DIR = "dataset"  # adjust to your Kaggle input path

TASK1_CONFIG = {
    "item_raw_path":    f"{DATA_DIR}/item_raw_feature.parquet",
    "item_info_path":   f"/kaggle/working/item_info.parquet",
    "train_path":       f"{DATA_DIR}/train.parquet",
    "checkpoint_path":  "task_1/outputs/task1_model.pt",
    "output_emb_npy":   "task_1/outputs/task1_embeddings.npy",

    "device":             "cuda",
    "batch_size":         1024,
    "lr":                 1e-3,
    "epochs":             10,
    "dropout":            0.1,
    "emb_refresh_every":  2,
}

TASK2_CONFIG = {
    "train_path":       f"{DATA_DIR}/train.parquet",
    "valid_path":       f"{DATA_DIR}/valid.parquet",
    "test_path":        f"{DATA_DIR}/test_unlabeled.parquet",
    "item_info_path":   f"task_1/outputs/item_info.parquet",
    "checkpoint_path":  "task_2/outputs/task2_model.pt",
    "submission_path":  "task_2/outputs/submission.csv",

    "num_users":        1_000_001,
    "num_items":        91_403,
    "num_levels":       11,
    "user_emb_dim":     32,
    "item_emb_dim":     32,
    "multimodal_dim":   128,
    "level_emb_dim":    8,
    "hist_len":         50,

    "device":           "cuda",
    "batch_size":       4096,
    "lr":               1e-3,
    "epochs":           5,
    "dropout":          0.2,
}