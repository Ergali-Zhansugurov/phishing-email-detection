"""Единое разбиение train / val / test = 70 / 10 / 20 для всех моделей (включая DistilBERT в Colab).

test (20%) — тот же, что и раньше (seed 42), поэтому цифры сравнимы со старыми.
val (10%)  — вырезан из бывшего train; на нём подбираются пороги каскада (LOW/HIGH).
Тест открывается один раз — для итоговых метрик.
"""
import numpy as np
from sklearn.model_selection import train_test_split

SEED = 42


def make_splits(df):
    strat = (df.source + "_" + df.label.astype(str)).values
    idx = np.arange(len(df))
    trval, te = train_test_split(idx, test_size=0.2, random_state=SEED, stratify=strat)
    tr, va = train_test_split(trval, test_size=0.125, random_state=SEED, stratify=strat[trval])  # 0.125*0.8 = 0.1
    return tr, va, te


def split_column(df):
    tr, va, te = make_splits(df)
    s = np.empty(len(df), dtype=object); s[tr] = "train"; s[va] = "val"; s[te] = "test"
    return s
