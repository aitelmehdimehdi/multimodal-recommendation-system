# Multimodal CTR Prediction — MM-CTR Challenge

A multimodal recommendation system combining text, image, and behavioral signals
for Click-Through Rate (CTR) prediction, built for the
[EReL@MIR MM-CTR Challenge](https://erel-mir.github.io/challenge/mmctr-track2/).

---

## Results

| Setup                          | Valid AUC   |
| ------------------------------ | ----------- |
| Baseline (original embeddings) | 0.6318      |
| Task 1+2 (our embeddings)      | 0.7369      |
| **Gain**                       | **+0.1051** |

---

## Project Structure

```
mmctr/
├── dataset/
│   ├── train.parquet               # 6.15M user-item interactions
│   ├── valid.parquet               # 340K validation interactions
│   ├── test_unlabeled.parquet      # 379K test interactions (no labels)
│   ├── item_info.parquet           # item_id, item_tags, item_emb (128-dim)
│   └── item_raw_feature.parquet    # title, tags, BERT emb, CLIP emb
├── task_1/
│   ├── __init__.py
│   ├── dataset.py                  # ItemFeatureDataset, InteractionDataset
│   ├── fusion_model.py             # MultimodalFusionModel, BPRLoss
│   ├── train.py                    # Task 1 training loop
│   └── generate_embedding.py       # Export 128-dim embeddings
├── task_2/
│   ├── __init__.py
│   ├── dataset.py                  # CTRDataset, load_item_embeddings
│   ├── din_model.py                # DINAttention, DINModel
│   ├── train.py                    # Task 2 training loop + AUC evaluation
│   └── predict.py                  # Generate submission.csv
├── config.py                       # All hyperparameters and paths
├── task1.py                        # Task 1 entry point
└── main_notebook.ipynb             # End-to-end analysis and comparison
```

---

## Dataset

The dataset is **MicroLens_1M_x2**, sampled from the MicroLens-1M dataset.

| File                       | Description                                       | Size         |
| -------------------------- | ------------------------------------------------- | ------------ |
| `train.parquet`            | Training interactions with user history           | 6.15M rows   |
| `valid.parquet`            | Validation interactions                           | 340K rows    |
| `test_unlabeled.parquet`   | Test interactions without labels                  | 379K rows    |
| `item_info.parquet`        | Item tags + 128-dim embeddings                    | 91,718 items |
| `item_raw_feature.parquet` | Raw features + pre-extracted BERT/CLIP embeddings | 91,717 items |

### Key columns

**Interaction files:**

- `user_id` — user identifier (up to 1M users)
- `item_id` — item identifier (up to 91,402 items)
- `hist_seq` — list of 50 last clicked item IDs (left-padded with zeros)
- `hist_seq_ts` — timestamps of history interactions
- `label` — click (1) or no click (0)
- `likes_level`, `views_level` — item popularity signals (1–10)

**Item files:**

- `item_title` — English title
- `item_tags` — list of tag IDs
- `txt_emb_BERT` — pre-extracted BERT text embedding (768-dim)
- `img_emb_CLIPRN50` — pre-extracted CLIP image embedding (1024-dim)
- `item_emb` — our learned 128-dim embedding (written by Task 1)

Download: [MicroLens_1M_x2 on ModelScope](https://modelscope.cn/datasets/reczoo/MicroLens_1M_x2/files)

---

## Pipeline

### Task 1 — Multimodal Item Embedding

**Goal:** Learn a 128-dim item embedding that captures multimodal semantics
and improves downstream CTR prediction.

**Architecture:**

```
BERT emb (768)    → Linear(768, 256)  → LayerNorm → ReLU  ─┐
CLIP emb (1024)   → Linear(1024, 256) → LayerNorm → ReLU  ─┤
Item tags         → Embedding(11740, 64) → masked mean pool ─┤→ Concat(608)
likes_level       → Embedding(11, 16)                      ─┤→ MLP(608→256→128)
views_level       → Embedding(11, 16)                      ─┘→ L2 Normalize
                                                                      ↓
                                                            128-dim item embedding
```

**Training objective:** In-batch BPR loss using positive user-item interactions.
For each `(user_history, positive_item)` pair, all other items in the batch
serve as negatives. The user representation is computed as the mean of
history item embeddings.

**Constraint:** Task 1 and Task 2 cannot be trained end-to-end together.

---

### Task 2 — CTR Prediction (DIN Model)

**Goal:** Predict the probability of a user clicking on an item,
leveraging our 128-dim embeddings from Task 1.

**Architecture:**

```
user_id          → Embedding(1M, 32)
item_id          → Embedding(91K, 32)
item_emb (Task1) → 128-dim (lookup from item_info.parquet)
likes_level      → Embedding(11, 8)
views_level      → Embedding(11, 8)
hist_seq (50)    → DIN Attention over ID embeddings    → 32
                 → DIN Attention over item_emb (128)   → 128
                                                            ↓
                                              Concat → 368-dim
                                              MLP(368→256→128→1)
                                              Sigmoid → pCTR
```

**DIN Attention:** For each history item, an attention score is computed
against the target item using `[h, t, h-t, h*t]` concatenation fed into
a small MLP. Padding positions (item_id=0) are masked out before softmax.

---

## Setup

### Requirements

```bash
pip install torch polars numpy scikit-learn tqdm
```

### Configuration

Edit `config.py` to set your data paths:

```python
DATA_DIR = "dataset"  # local
# DATA_DIR = "/kaggle/input/your-dataset/MicroLens_1M_x2"  # Kaggle
```

---

## Usage

### Task 1 — Train fusion model and generate embeddings

```python
from task1 import run_task1
run_task1()
```

This will:

1. Train the multimodal fusion model on positive interactions (BPR loss)
2. Generate 128-dim embeddings for all 91,717 items
3. Save updated `item_info.parquet` with new embeddings
4. Save model checkpoint to `task1_model.pt`

### Task 2 — Train CTR model

```python
from config import TASK2_CONFIG
from task_2.train import train

model, emb_table = train(TASK2_CONFIG)
```

### Generate test predictions

```python
from config import TASK2_CONFIG
from task_2.predict import predict

predict(TASK2_CONFIG)
# → saves submission.csv
```

### Full analysis (main_notebook.ipynb)

The main notebook covers:

- Task 1: model architecture visualization + PCA/TSNE embedding visualization
- Task 2: DIN model architecture + AUC evaluation with original embeddings
- Task 1+2: AUC evaluation with our embeddings + comparison chart

---

## Hyperparameters

### Task 1

| Parameter         | Value             |
| ----------------- | ----------------- |
| Batch size        | 1024              |
| Learning rate     | 1e-3              |
| Epochs            | 10                |
| Dropout           | 0.1               |
| Optimizer         | AdamW             |
| Scheduler         | CosineAnnealingLR |
| Output dim        | 128               |
| emb_refresh_every | 2 epochs          |

### Task 2

| Parameter      | Value |
| -------------- | ----- |
| Batch size     | 4096  |
| Learning rate  | 1e-3  |
| Epochs         | 5     |
| Dropout        | 0.2   |
| Optimizer      | Adam  |
| user_emb_dim   | 32    |
| item_emb_dim   | 32    |
| multimodal_dim | 128   |
| hist_len       | 50    |

---

## References

- [MicroLens Dataset](https://recsys.westlake.edu.cn)
- [Deep Interest Network (DIN)](https://arxiv.org/abs/1706.06978)
- [BPR: Bayesian Personalized Ranking](https://arxiv.org/abs/1205.2618)
- [CLIP](https://arxiv.org/abs/2103.00020)
- [MM-CTR Challenge](https://erel-mir.github.io/challenge/mmctr-track2/)
