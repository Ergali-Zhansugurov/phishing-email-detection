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

from src.features import extract_features, LEX_RE

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"

LOW, HIGH = 0.02, 0.98  # подобрано в train.py (cascade_variants): лучший F1 при ~8% писем на этапе 2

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
    s = f"{subject or ''} \n {(body or '')[:6000]}"
    s = _URL.sub(" URLTOKEN ", s)
    s = _EMAIL.sub(" EMAILTOKEN ", s)
    s = _NUM.sub(" NUMTOKEN ", s)
    s = _SOURCE_TOPIC.sub(" ", s)
    return _WS.sub(" ", s).strip().lower()


class PhishingCascade:
    def __init__(self, models_dir: Path = MODELS):
        self.stage1 = joblib.load(models_dir / "stage1_lgbm.joblib")
        self.feature_names = json.loads((models_dir / "stage1_features.json").read_text())
        self.stage2 = joblib.load(models_dir / "stage2_tfidf_lr.joblib")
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
        return self.stage2.predict_proba(texts)[:, 1]

    def predict_frame(self, X: pd.DataFrame, texts) -> pd.DataFrame:
        p1 = self.stage1_proba(X)
        band = (p1 > LOW) & (p1 < HIGH)
        lex = X[LEX_ROUTE].sum(axis=1).values > 0
        second_look = (p1 <= LOW) & lex          # "уверенно легитимно", но есть фишинговая лексика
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
        if LOW < p1 < HIGH or True:  # в демо считаем всегда, но в решении используем только если p1 неуверен
            p2 = float(self.stage2_proba([text])[0])
            words = self.text_contributions(text)
        t2 = time.perf_counter()
        band = LOW < p1 < HIGH
        second_look = p1 <= LOW and sum(feats[c] for c in LEX_ROUTE) > 0
        routed = band or second_look
        final = (p1 + p2) / 2 if band else max(p1, p2) if second_look else p1
        rules = policy_rules(feats)
        if rules:
            final = max(final, RULE_FLOOR)
        lex_hits = {k: sorted(set(m.group(0).lower() for m in rx.finditer(text)))[:5] for k, rx in LEX_RE.items()}
        return {
            "p_stage1": p1, "p_stage2": p2, "routed_to_stage2": routed, "p_final": final,
            "route_reason": "неуверенная зона этапа 1" if band else
                            "этап 1 уверен в легитимности, но есть фишинговая лексика" if second_look else "этап 1 уверен",
            "policy_rules": rules,
            "verdict": "PHISHING" if final >= 0.5 else "LEGIT",
            "risk": "high" if final >= 0.8 else "medium" if final >= 0.5 else "low",
            "stage1_top_features": [{"feature": f, "shap": float(s), "value": float(v)} for f, s, v in top],
            "stage2_top_words": words,
            "lexical_hits": {k: v for k, v in lex_hits.items() if v},
            "features": feats,
            "latency_ms": {"stage1": round((t1 - t0) * 1000, 1), "stage2": round((t2 - t1) * 1000, 1)},
        }

    def text_contributions(self, text: str, k: int = 10):
        vec = self.stage2.named_steps["tfidf"]
        lr = self.stage2.named_steps["clf"]
        x = vec.transform([text])
        contrib = x.multiply(lr.coef_[0]).tocsr()
        vocab = np.array(vec.get_feature_names_out())
        idx = contrib.indices[np.argsort(-np.abs(contrib.data))][:k]
        return [{"term": vocab[i], "weight": float(contrib[0, i])} for i in idx]
