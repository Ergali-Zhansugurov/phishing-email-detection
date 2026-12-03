"""Сравнение «классика vs BERT» на CPU без дообучения:
DistilBERT (замороженный) -> mean-pooling эмбеддинги -> LogisticRegression.
Полное дообучение — notebooks/04_bert_colab.ipynb (GPU).

Запуск: python -m src.bert_embed   (~10-20 мин на 4 ядрах CPU)
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from transformers import AutoModel, AutoTokenizer

from src.train import metrics

ROOT = Path(__file__).resolve().parents[1]
MODEL, MAXLEN, BS = "distilbert-base-uncased", 256, 32

d = pd.read_csv(ROOT / "data/processed/bert_data.csv.gz")
d.text = d.text.fillna("")
cache = ROOT / "data/processed/distilbert_emb.npy"
if cache.exists():
    E = np.load(cache)
else:
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(MODEL)
    mdl = AutoModel.from_pretrained(MODEL).eval()
    out, t = [], time.time()
    with torch.inference_mode():
        for i in range(0, len(d), BS):
            b = tok(d.text[i:i + BS].tolist(), truncation=True, max_length=MAXLEN, padding=True, return_tensors="pt")
            h = mdl(**b).last_hidden_state
            m = b["attention_mask"].unsqueeze(-1)
            out.append(((h * m).sum(1) / m.sum(1)).numpy())
            if i % (BS * 40) == 0:
                print(f"{i}/{len(d)}  {time.time() - t:.0f}s", flush=True)
    E = np.vstack(out).astype(np.float32)
    np.save(cache, E)
    print(f"embeddings {E.shape}, {(time.time() - t) / len(d) * 1000:.1f} мс/письмо")

y = d.label.values
res = {}
tr, te = (d.split == "train").values, (d.split == "test").values
clf = LogisticRegression(max_iter=3000, C=1.0).fit(E[tr], y[tr])
res["split_random"] = metrics(y[te], clf.predict_proba(E[te])[:, 1])
old, new = (d.era == "old").values, (d.era == "new").values
clf2 = LogisticRegression(max_iter=3000, C=1.0).fit(E[old], y[old])
res["split_temporal_old_to_new"] = metrics(y[new], clf2.predict_proba(E[new])[:, 1])
print(json.dumps(res, indent=1, default=float))
(ROOT / "reports/bert_embed_metrics.json").write_text(json.dumps(res, indent=2, default=float))
