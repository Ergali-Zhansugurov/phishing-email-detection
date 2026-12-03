"""Обучение и оценка всех моделей + графики + SHAP + анализ ошибок.

Запуск: python -m src.train   (из корня проекта; сначала python -m src.build_dataset)
Результаты: models/*.joblib, reports/metrics.json, reports/figures/*.png, reports/errors_*.csv
"""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, RocCurveDisplay)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.cascade import LEX_ROUTE, RULE_FLOOR, normalize_text, policy_rules
from src.splits import make_splits
from src.features import FEATURE_GROUPS, build_feature_frame

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REP = ROOT / "reports"
FIG = REP / "figures"
SEED = 42


def metrics(y, p, thr=0.5):
    yhat = (p >= thr).astype(int)
    return {"accuracy": accuracy_score(y, yhat), "precision": precision_score(y, yhat, zero_division=0),
            "recall": recall_score(y, yhat), "f1": f1_score(y, yhat), "roc_auc": roc_auc_score(y, p),
            "fpr": float(((yhat == 1) & (y == 0)).sum() / max((y == 0).sum(), 1))}


def stage1_models():
    return {
        "LogReg": Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=2000, C=1.0))]),
        "RandomForest": RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=SEED),
        "LightGBM": LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31, subsample=0.9,
                                   colsample_bytree=0.9, random_state=SEED, verbose=-1),
    }


def stage2_model():
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.9, max_features=50_000,
                                  sublinear_tf=True, strip_accents="unicode")),
        ("clf", LogisticRegression(max_iter=3000, C=4.0)),
    ])


def timed_predict(model, X):
    t = time.perf_counter()
    p = model.predict_proba(X)[:, 1]
    return p, (time.perf_counter() - t) / len(X) * 1000  # мс на письмо


def plot_cm(y, p, title, path):
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ConfusionMatrixDisplay(confusion_matrix(y, (p >= 0.5).astype(int)),
                           display_labels=["legit", "phish"]).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(title, fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    MODELS.mkdir(exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(DATA / "emails.parquet")
    feat_path = DATA / "features.parquet"
    if feat_path.exists():
        X = pd.read_parquet(feat_path)
    else:
        t = time.perf_counter()
        X = build_feature_frame(df)
        print(f"Признаки: {X.shape}, {time.perf_counter() - t:.0f} c")
        X.to_parquet(feat_path)
    texts = np.array([normalize_text(s, b) for s, b in zip(df.subject_clean, df.body_clean)])
    y = df.label.values
    feats = list(X.columns)
    res = {"n_emails": int(len(df)), "class_counts": df.label.value_counts().to_dict(),
           "by_source": df.groupby("source").size().to_dict(), "n_features": len(feats)}

    # ---------- Сплит 1: случайный стратифицированный train/val/test = 70/10/20 (по источнику+метке)
    # train — обучение моделей, val — подбор порогов каскада, test — только итоговые метрики.
    tr, va, te = make_splits(df)
    res["split_sizes"] = {"train": int(len(tr)), "val": int(len(va)), "test": int(len(te))}
    res["split_random"] = {}
    probs = {}
    for name, m in stage1_models().items():
        m.fit(X.iloc[tr], y[tr])
        p, lat = timed_predict(m, X.iloc[te])
        probs[f"S1_{name}"] = p
        res["split_random"][f"stage1_{name}"] = {**metrics(y[te], p), "latency_ms": lat}
        print(f"stage1 {name:12s}", {k: round(v, 4) for k, v in res["split_random"][f"stage1_{name}"].items()})
    s1 = stage1_models()["LightGBM"].fit(X.iloc[tr], y[tr])
    s2 = stage2_model().fit(texts[tr], y[tr])
    p2, lat2 = timed_predict(s2, texts[te])
    probs["S2_TFIDF_LR"] = p2
    res["split_random"]["stage2_TFIDF_LR"] = {**metrics(y[te], p2), "latency_ms": lat2}
    print("stage2 TFIDF+LR    ", {k: round(v, 4) for k, v in res["split_random"]["stage2_TFIDF_LR"].items()})

    def cascade_scores(q1, q2, Xs, low, high):
        band = (q1 > low) & (q1 < high)
        second = (q1 <= low) & (Xs[LEX_ROUTE].sum(axis=1).values > 0)
        q = np.where(band, (q1 + q2) / 2, np.where(second, np.maximum(q1, q2), q1))
        rules = np.array([bool(policy_rules(r)) for r in Xs.to_dict("records")])
        return np.where(rules, np.maximum(q, RULE_FLOOR), q), band | second, rules

    def tune_thresholds(q1v, q2v, Xv, yv):
        """Сетка порогов на VALIDATION: максимум F1, при равенстве — меньше писем на этапе 2 (дешевле)."""
        grid = []
        for low in (0.005, 0.01, 0.02, 0.05, 0.1, 0.2):
            for high in (0.8, 0.9, 0.95, 0.98, 0.99, 0.995):
                q, routed_v, _ = cascade_scores(q1v, q2v, Xv, low, high)
                grid.append({"low": low, "high": high, "f1": f1_score(yv, (q >= .5).astype(int)),
                             "stage2_share": float(routed_v.mean())})
        best = max(grid, key=lambda g: (round(g["f1"], 4), -g["stage2_share"]))
        return best, grid

    # Каскад: пороги подбираем на val, оцениваем один раз на test
    p1v = s1.predict_proba(X.iloc[va])[:, 1]; p2v = s2.predict_proba(texts[va])[:, 1]
    best, grid = tune_thresholds(p1v, p2v, X.iloc[va], y[va])
    LOW, HIGH = best["low"], best["high"]
    res["cascade_thresholds"] = {"chosen_on": "val", "LOW": LOW, "HIGH": HIGH, "val_f1": best["f1"],
                                 "val_stage2_share": best["stage2_share"], "grid": grid}
    print(f"thresholds (val): LOW={LOW} HIGH={HIGH} val_f1={best['f1']:.4f} share={best['stage2_share']:.3f}")
    p1 = probs["S1_LightGBM"]
    pc, routed_all, rules = cascade_scores(p1, p2, X.iloc[te], LOW, HIGH)
    routed = (p1 > LOW) & (p1 < HIGH)
    res["policy_rule_hits_test"] = {"total": int(rules.sum()), "on_legit": int((rules & (y[te] == 0)).sum())}
    probs["Cascade"] = pc
    res["split_random"]["cascade"] = {**metrics(y[te], pc), "routed_to_stage2_share": float(routed_all.mean()),
                                      "stage1_only_accuracy_on_confident": float(
                                          ((p1[~routed_all] >= 0.5) == y[te][~routed_all]).mean())}
    print("cascade            ", {k: round(v, 4) for k, v in res["split_random"]["cascade"].items()})
    cfg = {"stage2": "tfidf", "tfidf": {"LOW": LOW, "HIGH": HIGH}}

    # DistilBERT (дообучен в Colab на том же train): вероятности для val/test из reports/bert_preds.csv
    bp = REP / "bert_preds.csv"
    if bp.exists():
        b = pd.read_csv(bp).set_index("id").p_bert
        pbv, pbt = b.reindex(df.id.values[va]).values, b.reindex(df.id.values[te]).values
        if not (np.isnan(pbv).any() or np.isnan(pbt).any()):
            probs["S2_DistilBERT"] = pbt
            res["split_random"]["stage2_DistilBERT"] = metrics(y[te], pbt)
            bb, _ = tune_thresholds(p1v, pbv, X.iloc[va], y[va])
            pcb, rb, _ = cascade_scores(p1, pbt, X.iloc[te], bb["low"], bb["high"])
            probs["Cascade_BERT"] = pcb
            res["split_random"]["cascade_bert"] = {**metrics(y[te], pcb), "routed_to_stage2_share": float(rb.mean())}
            res["cascade_thresholds_bert"] = {"chosen_on": "val", "LOW": bb["low"], "HIGH": bb["high"], "val_f1": bb["f1"]}
            cfg["bert"] = {"LOW": bb["low"], "HIGH": bb["high"]}
            print("DistilBERT         ", {k: round(v, 4) for k, v in res["split_random"]["stage2_DistilBERT"].items()})
            print("cascade+BERT       ", {k: round(v, 4) for k, v in res["split_random"]["cascade_bert"].items()})
    (MODELS / "cascade_config.json").write_text(json.dumps(cfg, indent=2))

    # Варианты правил каскада (что делать с письмами, где этап 1 уверен)
    lex_flag = (X.iloc[te][["lex_credential", "lex_click", "lex_threat", "lex_urgency"]].sum(axis=1).values > 0)
    variants = {
        "A_band_0.1-0.9_avg_old": np.where((p1 > .1) & (p1 < .9), (p1 + p2) / 2, p1),
        "B_band_tuned_avg": np.where(routed, (p1 + p2) / 2, p1),
        "C_band+lexflag_route": np.where(routed | ((p1 <= LOW) & lex_flag), (p1 + p2) / 2, p1),
        "D_band+lexflag_max": np.where(routed, (p1 + p2) / 2, np.where((p1 <= LOW) & lex_flag, np.maximum(p1, p2), p1)),
    }
    shares = {"A_band_0.1-0.9_avg_old": ((p1 > .1) & (p1 < .9)).mean(), "B_band_tuned_avg": routed.mean(),
              "C_band+lexflag_route": (routed | ((p1 <= LOW) & lex_flag)).mean(),
              "D_band+lexflag_max": (routed | ((p1 <= LOW) & lex_flag)).mean()}
    res["cascade_variants"] = {k: {**metrics(y[te], v), "stage2_share": float(shares[k])} for k, v in variants.items()}
    for k, v in res["cascade_variants"].items():
        print(f"  {k:24s} f1={v['f1']:.4f} prec={v['precision']:.4f} rec={v['recall']:.4f} stage2_share={v['stage2_share']:.2f}")

    # Абляция групп признаков этапа 1 (что даёт каждая группа)
    res["ablation_stage1"] = {}
    for g, fn in FEATURE_GROUPS.items():
        cols = [c for c in feats if not fn(c)]
        m = stage1_models()["LightGBM"].fit(X.iloc[tr][cols], y[tr])
        res["ablation_stage1"][f"without_{g}"] = metrics(y[te], m.predict_proba(X.iloc[te][cols])[:, 1])["f1"]
        only = [c for c in feats if fn(c)]
        m = stage1_models()["LightGBM"].fit(X.iloc[tr][only], y[tr])
        res["ablation_stage1"][f"only_{g}"] = metrics(y[te], m.predict_proba(X.iloc[te][only])[:, 1])["f1"]
    print("ablation", {k: round(v, 3) for k, v in res["ablation_stage1"].items()})

    # ---------- Сплит 2: временной сдвиг — обучаем на 2002-2007, тестируем на 2015-2025
    old, new = np.where(df.era == "old")[0], np.where(df.era == "new")[0]
    res["split_temporal_old_to_new"] = {}
    m1 = stage1_models()["LightGBM"].fit(X.iloc[old], y[old])
    m2 = stage2_model().fit(texts[old], y[old])
    q1 = m1.predict_proba(X.iloc[new])[:, 1]; q2 = m2.predict_proba(texts[new])[:, 1]
    r = (q1 > LOW) & (q1 < HIGH)
    sl = (q1 <= LOW) & (X.iloc[new][LEX_ROUTE].sum(axis=1).values > 0)
    qc = np.where(r, (q1 + q2) / 2, np.where(sl, np.maximum(q1, q2), q1))
    for nm, q in [("stage1_LightGBM", q1), ("stage2_TFIDF_LR", q2), ("cascade", qc)]:
        res["split_temporal_old_to_new"][nm] = metrics(y[new], q)
    print("temporal old->new", {k: round(v["f1"], 3) for k, v in res["split_temporal_old_to_new"].items()})

    # ---------- Проверка утечки: может ли модель угадать ЭПОХУ (источник) внутри одного класса?
    # Если текст легко выдаёт источник — модель может учить источник, а не фишинг.
    leak = {}
    for lbl in (0, 1):
        idx = np.where(y == lbl)[0]
        e = (df.era.values[idx] == "new").astype(int)
        a, b = train_test_split(idx, test_size=0.3, random_state=SEED, stratify=e)
        mm = stage2_model().fit(texts[a], (df.era.values[a] == "new").astype(int))
        leak[f"label{lbl}_era_auc_text"] = roc_auc_score((df.era.values[b] == "new").astype(int),
                                                         mm.predict_proba(texts[b])[:, 1])
    res["leakage_probe"] = leak
    print("leakage probe", leak)

    # ---------- Сохранение финальных моделей (обучены на train-сплите — метрики выше честные)
    joblib.dump(s1, MODELS / "stage1_lgbm.joblib")
    joblib.dump(s2, MODELS / "stage2_tfidf_lr.joblib")
    (MODELS / "stage1_features.json").write_text(json.dumps(feats))

    # ---------- Графики
    for nm, p in probs.items():
        plot_cm(y[te], p, f"Confusion matrix — {nm}", FIG / f"cm_{nm}.png")
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for nm, p in probs.items():
        RocCurveDisplay.from_predictions(y[te], p, name=nm, ax=ax)
    ax.set_xlim(0, 0.3); ax.set_ylim(0.7, 1.005); ax.set_title("ROC (zoom)")
    fig.tight_layout(); fig.savefig(FIG / "roc.png", dpi=150); plt.close(fig)

    comp = pd.DataFrame({k: v for k, v in res["split_random"].items()}).T[["accuracy", "precision", "recall", "f1", "roc_auc"]]
    ax = comp.plot.bar(figsize=(8, 4), ylim=(0.8, 1.0), rot=20); ax.set_title("Сравнение моделей (случайный сплит)")
    ax.legend(loc="lower right", fontsize=8); plt.tight_layout(); plt.savefig(FIG / "model_comparison.png", dpi=150); plt.close()

    t = pd.DataFrame(res["split_temporal_old_to_new"]).T[["precision", "recall", "f1"]]
    ax = t.plot.bar(figsize=(6, 3.5), ylim=(0, 1), rot=0); ax.set_title("Обучение 2002–07 → тест 2015–25")
    plt.tight_layout(); plt.savefig(FIG / "temporal_shift.png", dpi=150); plt.close()

    # Распределение p1 и зона маршрутизации каскада
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.hist(p1[y[te] == 0], bins=50, alpha=.6, label="legit"); ax.hist(p1[y[te] == 1], bins=50, alpha=.6, label="phish")
    ax.axvspan(LOW, HIGH, color="grey", alpha=.15, label="→ этап 2"); ax.set_yscale("log"); ax.legend()
    ax.set_xlabel("P(phish) этап 1"); ax.set_title("Маршрутизация каскада")
    fig.tight_layout(); fig.savefig(FIG / "cascade_routing.png", dpi=150); plt.close(fig)

    # ---------- SHAP для этапа 1
    import shap
    sample = X.iloc[te].sample(min(1500, len(te)), random_state=SEED)
    sv = shap.TreeExplainer(s1).shap_values(sample)
    sv = sv[1] if isinstance(sv, list) else sv
    plt.figure(); shap.summary_plot(sv, sample, max_display=20, show=False)
    plt.tight_layout(); plt.savefig(FIG / "shap_summary_stage1.png", dpi=150, bbox_inches="tight"); plt.close()
    plt.figure(); shap.summary_plot(sv, sample, plot_type="bar", max_display=20, show=False)
    plt.tight_layout(); plt.savefig(FIG / "shap_bar_stage1.png", dpi=150, bbox_inches="tight"); plt.close()

    # Топ-слова этапа 2
    vocab = s2.named_steps["tfidf"].get_feature_names_out(); coef = s2.named_steps["clf"].coef_[0]
    o = np.argsort(coef)
    res["stage2_top_phish_terms"] = [(vocab[i], round(float(coef[i]), 2)) for i in o[::-1][:30]]
    res["stage2_top_legit_terms"] = [(vocab[i], round(float(coef[i]), 2)) for i in o[:30]]
    fig, axs = plt.subplots(1, 2, figsize=(10, 5))
    for ax, items, c, ttl in [(axs[0], res["stage2_top_phish_terms"][:20], "tab:red", "→ фишинг"),
                              (axs[1], res["stage2_top_legit_terms"][:20], "tab:blue", "→ легитимное")]:
        ax.barh([w for w, _ in items][::-1], [abs(v) for _, v in items][::-1], color=c); ax.set_title(ttl)
    fig.suptitle("TF-IDF + LogReg: самые весомые n-граммы"); fig.tight_layout()
    fig.savefig(FIG / "stage2_top_terms.png", dpi=150); plt.close(fig)

    # ---------- Анализ ошибок
    test = df.iloc[te][["id", "source", "year", "subject", "from", "body_text"]].copy()
    test["body_text"] = test.body_text.str[:300]
    test["y"] = y[te]; test["p_stage1"] = p1; test["p_stage2"] = p2; test["p_cascade"] = pc
    fp = test[(test.p_cascade >= .5) & (test.y == 0)].sort_values("p_cascade", ascending=False)
    fn = test[(test.p_cascade < .5) & (test.y == 1)].sort_values("p_cascade")
    fp.to_csv(REP / "errors_false_positives.csv", index=False); fn.to_csv(REP / "errors_false_negatives.csv", index=False)
    res["errors"] = {"fp": int(len(fp)), "fn": int(len(fn)),
                     "fp_by_source": fp.source.value_counts().to_dict(), "fn_by_source": fn.source.value_counts().to_dict()}
    print("errors", res["errors"])
    (REP / "metrics.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=float))
    print("OK -> reports/metrics.json")


if __name__ == "__main__":
    main()
