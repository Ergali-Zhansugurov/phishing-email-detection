"""Экспорт текстов для дообучения DistilBERT в Colab с ТЕМИ ЖЕ сплитами, что в train.py.

Запуск: python -m src.export_for_bert  ->  data/processed/bert_data.csv.gz (загрузить в Colab)
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.cascade import normalize_text

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_parquet(ROOT / "data/processed/emails.parquet")
strat = df.source + "_" + df.label.astype(str)
tr, te = train_test_split(np.arange(len(df)), test_size=0.2, random_state=42, stratify=strat)
split = np.empty(len(df), dtype=object); split[tr] = "train"; split[te] = "test"
out = pd.DataFrame({"id": df.id, "label": df.label, "era": df.era, "source": df.source, "split": split,
                    "text": [normalize_text(s, b)[:3000] for s, b in zip(df.subject_clean, df.body_clean)]})
p = ROOT / "data/processed/bert_data.csv.gz"
out.to_csv(p, index=False, compression="gzip")
print(p, out.shape, out.split.value_counts().to_dict())
