"""Каскад: этап 1 (табличные признаки, LightGBM) -> этап 2 (текст, TF-IDF+LogReg) -> этап 3 (LLM-объяснение, опц.).

Логика маршрутизации:
  p1 = P(phish | заголовки/URL/вложения)
  p1 <= LOW  -> "легитимное" сразу (дёшево)
  p1 >= HIGH -> "фишинг" сразу
  иначе      -> этап 2 по тексту; итог = среднее p1 и p2 (или только p2)
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.features import extract_features, LEX_RE, deobfuscate

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"

# Пороги подбираются в train.py на VALIDATION-сплите и сохраняются в models/cascade_config.json
_CFG_PATH = MODELS / "cascade_config.json"
CONFIG = json.loads(_CFG_PATH.read_text()) if _CFG_PATH.exists() else {"tfidf": {"LOW": 0.02, "HIGH": 0.98}}
LOW, HIGH = CONFIG["tfidf"]["LOW"], CONFIG["tfidf"]["HIGH"]
BERT_DIR = MODELS / "distilbert-phish"

_URL = re.compile(r"(?i)\b(?:https?://|www\.)\S+")
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_NUM = re.compile(r"\b\d[\d,.]*\b")
_WS = re.compile(r"\s+")
# Тематические слова рассылок-источников легитимного класса (Apache/SpamAssassin-эпоха).
# Без маскировки модель учит "письмо про Kafka = легитимно" — это артефакт датасета, а не признак.
_SOURCE_TOPIC = re.compile(
    r"\b(spark|kafka|flink|tomcat|cassandra|groovy|netbeans|openoffice|libreoffice|httpd|incubator|"
    r"java|jvm|scala|jira|github|svn|maven|hadoop|users?|dev|list|lists|mailing|ponee|xent|fork|spamassassin|"
    r"razor|exmh|ilug|zzzz|irr|redhat|rpm|apt|linux|perl|python)\b", re.I)


# Флаги, при которых даже "уверенно легитимное" письмо отправляется на этап 2 (кейс взломанного ящика)
LEX_ROUTE = ["lex_credential", "lex_click", "lex_threat", "lex_urgency"]
RULE_FLOOR = 0.95
POLICY_RULES = {
    "att_exec": "исполняемое вложение (.exe/.js/.scr/.iso/.lnk…) — блок по политике шлюза",
    "att_double_ext": "двойное расширение вложения (invoice.pdf.exe)",
    "hdr_from_punycode": "punycode в домене отправителя (возможная гомоглиф-атака)",
}


def policy_rules(feats: dict) -> list[str]:
    """Детерминированные правила (как в почтовом шлюзе). Нужны для редких атак, которых нет в обучающих данных."""
    return [msg for k, msg in POLICY_RULES.items() if feats.get(k, 0) > 0]


def normalize_text(subject: str, body: str) -> str:
    """Текст для модели этапа 2: URL/почта/числа заменены токенами — ссылки анализирует этап 1."""
    s = deobfuscate(f"{subject or ''} \n {(body or '')[:6000]}")
    s = _URL.sub(" URLTOKEN ", s)
    s = _EMAIL.sub(" EMAILTOKEN ", s)
    s = _NUM.sub(" NUMTOKEN ", s)
    s = _SOURCE_TOPIC.sub(" ", s)
    return _WS.sub(" ", s).strip().lower()


class BertStage:
    """Дообученный DistilBERT (Colab) как этап 2. Работает на CPU; torch грузится лениво."""
    def __init__(self, path: Path = BERT_DIR, maxlen: int = 256):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        torch.set_num_threads(max(1, torch.get_num_threads()))
        self.torch, self.maxlen = torch, maxlen
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path, dtype=torch.float32).eval()

    def predict_proba(self, texts, batch: int = 16) -> np.ndarray:
        out = []
        with self.torch.inference_mode():
            for i in range(0, len(texts), batch):
                enc = self.tok(list(texts[i:i + batch]), truncation=True, max_length=self.maxlen, padding=True, return_tensors="pt")
                out.append(self.torch.softmax(self.model(**enc).logits, -1)[:, 1].numpy())
        return np.concatenate(out) if out else np.array([])


def bert_available() -> bool:
    return (BERT_DIR / "config.json").exists() and "bert" in CONFIG


class PhishingCascade:
    def __init__(self, models_dir: Path = MODELS, stage2: str = "tfidf"):
        self.stage1 = joblib.load(models_dir / "stage1_lgbm.joblib")
        self.feature_names = json.loads((models_dir / "stage1_features.json").read_text())
        self.tfidf = joblib.load(models_dir / "stage2_tfidf_lr.joblib")
        self.stage2 = self.tfidf  # для обратной совместимости
        self.stage2_name = "bert" if stage2 == "bert" and bert_available() else "tfidf"
        self.bert = BertStage() if self.stage2_name == "bert" else None
        self.low, self.high = CONFIG[self.stage2_name]["LOW"], CONFIG[self.stage2_name]["HIGH"]
        self._explainer = None

    @property
    def explainer(self):
        if self._explainer is None:
            import shap
            self._explainer = shap.TreeExplainer(self.stage1)
        return self._explainer

    def stage1_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.stage1.predict_proba(X[self.feature_names])[:, 1]

    def stage2_proba(self, texts) -> np.ndarray:
        if self.bert is not None:
            return self.bert.predict_proba(list(texts))
        return self.tfidf.predict_proba(texts)[:, 1]

    def predict_frame(self, X: pd.DataFrame, texts) -> pd.DataFrame:
        p1 = self.stage1_proba(X)
        band = (p1 > self.low) & (p1 < self.high)
        lex = X[LEX_ROUTE].sum(axis=1).values > 0
        second_look = (p1 <= self.low) & lex          # "уверенно легитимно", но есть фишинговая лексика
        routed = band | second_look
        p2 = np.full(len(p1), np.nan)
        if routed.any():
            p2[routed] = self.stage2_proba([t for t, r in zip(texts, routed) if r])
        final = np.where(band, (p1 + p2) / 2, np.where(second_look, np.maximum(p1, p2), p1))
        rule_hit = np.array([bool(policy_rules(r)) for r in X.to_dict("records")])
        final = np.where(rule_hit, np.maximum(final, RULE_FLOOR), final)
        return pd.DataFrame({"p_stage1": p1, "p_stage2": p2, "routed_to_stage2": routed,
                             "policy_rule": rule_hit, "p_final": final})

    # --- для демо: одно письмо с объяснением
    def analyze(self, rec: dict) -> dict:
        t0 = time.perf_counter()
        feats = extract_features(rec)
        X = pd.DataFrame([feats])[self.feature_names]
        p1 = float(self.stage1_proba(X)[0])
        t1 = time.perf_counter()
        sv = self.explainer.shap_values(X)
        sv = sv[1] if isinstance(sv, list) else sv
        sv = np.asarray(sv).reshape(-1)[: len(self.feature_names)]
        top = sorted(zip(self.feature_names, sv, X.iloc[0].values), key=lambda z: -abs(z[1]))[:8]
        text = normalize_text(rec.get("subject", ""), rec.get("body_text", ""))
        p2, words = None, []
        if True:  # в демо считаем всегда, но в решении используем только если p1 неуверен
            p2 = float(self.stage2_proba([text])[0])
            words = self.text_contributions(text)
        t2 = time.perf_counter()
        band = self.low < p1 < self.high
        second_look = p1 <= self.low and sum(feats[c] for c in LEX_ROUTE) > 0
        routed = band or second_look
        final = (p1 + p2) / 2 if band else max(p1, p2) if second_look else p1
        rules = policy_rules(feats)
        from src.reputation import reputation_features, reputation_report  # слой threat intel (офлайн)
        rep = reputation_features(rec)
        if rep["rep_blocklisted"]:
            rules.append("домен из письма есть в блок-листе IOC (threat intel)")
        if rules:
            final = max(final, RULE_FLOOR)
        lex_hits = {k: sorted(set(m.group(0).lower() for m in rx.finditer(text)))[:5] for k, rx in LEX_RE.items()}
        return {
            "stage2_model": "DistilBERT" if self.bert is not None else "TF-IDF+LogReg",
            "thresholds": {"LOW": self.low, "HIGH": self.high},
            "p_stage1": p1, "p_stage2": p2, "routed_to_stage2": routed, "p_final": final,
            "route_reason": "неуверенная зона этапа 1" if band else
                            "этап 1 уверен в легитимности, но есть фишинговая лексика" if second_look else "этап 1 уверен",
            "policy_rules": rules,
            "verdict": "PHISHING" if final >= 0.5 else "LEGIT",
            "risk": "high" if final >= 0.8 else "medium" if final >= 0.5 else "low",
            "stage1_top_features": [{"feature": f, "shap": float(s), "value": float(v)} for f, s, v in top],
            "stage2_top_words": words,
            "lexical_hits": {k: v for k, v in lex_hits.items() if v},
            "reputation": rep, "reputation_table": reputation_report(rec),
            "features": feats,
            "latency_ms": {"stage1": round((t1 - t0) * 1000, 1), "stage2": round((t2 - t1) * 1000, 1)},
        }

    def text_contributions(self, text: str, k: int = 10):
        vec = self.tfidf.named_steps["tfidf"]   # объяснение слов — по линейной TF-IDF модели
        lr = self.tfidf.named_steps["clf"]
        x = vec.transform([text])
        contrib = x.multiply(lr.coef_[0]).tocsr()
        vocab = np.array(vec.get_feature_names_out())
        idx = contrib.indices[np.argsort(-np.abs(contrib.data))][:k]
        return [{"term": vocab[i], "weight": float(contrib[0, i])} for i in idx]
