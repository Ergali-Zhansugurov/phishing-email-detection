"""Экспорт текстов для дообучения DistilBERT в Colab с ТЕМИ ЖЕ сплитами (train/val/test), что в train.py.

Запуск: python -m src.export_for_bert  ->  data/processed/bert_data.csv.gz (загрузить в Colab)
"""
from pathlib import Path

import pandas as pd

from src.cascade import normalize_text
from src.splits import split_column

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_parquet(ROOT / "data/processed/emails.parquet")
out = pd.DataFrame({"id": df.id, "label": df.label, "era": df.era, "source": df.source, "split": split_column(df),
                    "text": [normalize_text(s, b)[:3000] for s, b in zip(df.subject_clean, df.body_clean)]})
p = ROOT / "data/processed/bert_data.csv.gz"
out.to_csv(p, index=False, compression="gzip")
print(p, out.shape, out.split.value_counts().to_dict())
