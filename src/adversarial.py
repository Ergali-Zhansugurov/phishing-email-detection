"""Безопасная симуляция обхода детектора (adversarial evasion) — только на данных, ничего не отправляется.

Берём фишинговые письма из TEST, которые каскад ловит, и применяем приёмы, которыми реальные
фишеры обходят фильтры. Смотрим, какая доля писем всё ещё ловится (detection rate).

Атаки:
  homoglyph     — латинские a/e/o/p/c заменены кириллическими двойниками (глазом не отличить)
  zero_width    — невидимые символы U+200B внутри слов («pass​word»)
  good_words    — в конец дописан «хороший» текст из легитимного письма (good-word attack)
  plain_text    — письмо без HTML и без форм
  clean_links   — текст ссылки = адрес, IP заменены на неизвестный домен, без сокращателей
  clean_headers — нет Reply-To/Return-Path-расхождений, имя отправителя без бренда
  paraphrase    — триггерные слова заменены синонимами (password→passcode, verify→review …)
  combined      — всё сразу

Режимы защиты: defense=off (как было) и defense=on (deobfuscate: NFKC, удаление невидимых символов,
кириллица→латиница внутри латинских слов). Запуск: python -m src.adversarial
"""
from __future__ import annotations

import json
import random
import re
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import src.features as F
from src.cascade import PhishingCascade, bert_available, normalize_text
from src.splits import make_splits
from src.train import DATA, FIG, REP

rng = random.Random(42)
CYR = str.maketrans({"a": "а", "e": "е", "o": "о", "p": "р", "c": "с", "x": "х", "y": "у",
                     "A": "А", "E": "Е", "O": "О", "P": "Р", "C": "С", "T": "Т", "H": "Н", "K": "К", "M": "М"})
SYN = [(r"\bpasswords?\b", "passcode"), (r"\bverif(y|ication)\b", "review"), (r"\baccount\b", "profile"),
       (r"\bsuspend(ed)?\b", "put on hold"), (r"\bclick here\b", "use the button below"), (r"\bclick\b", "tap"),
       (r"\burgent(ly)?\b", "important"), (r"\bimmediately\b", "today"), (r"\blog ?in\b", "sign on"),
       (r"\bconfirm\b", "check"), (r"\bupdate\b", "refresh"), (r"\bsecurity\b", "safety"),
       (r"\blocked\b", "paused"), (r"\bdear customer\b", "hello")]
NEUTRAL_HOST = "https://portal-account-center.example/session"


def _text_fields(rec, fn):
    for k in ("subject", "subject_clean", "body_text", "body_clean"):
        rec[k] = fn(rec.get(k) or "")
    return rec


def homoglyph(rec):
    return _text_fields(rec, lambda s: s.translate(CYR))


def zero_width(rec):
    return _text_fields(rec, lambda s: re.sub(r"(\w{3})(?=\w)", "\\1\u200b", s))


def make_good_words(ham_texts):
    def good_words(rec):
        extra = " ".join(rng.choice(ham_texts).split()[:150])
        for k in ("body_text", "body_clean"):
            rec[k] = (rec.get(k) or "") + "\n\n" + extra
        return rec
    return good_words


def plain_text(rec):
    rec["has_html"] = False; rec["n_forms"] = 0; rec["body_html"] = ""
    return rec


def clean_links(rec):
    links = json.loads(rec["links"]) if isinstance(rec["links"], str) else rec["links"]
    rec["links"] = json.dumps([{"href": NEUTRAL_HOST, "text": "open portal"} for _ in links])
    return rec


def clean_headers(rec):
    rec["reply_to"] = ""; rec["return_path"] = rec["from_addr"]; rec["from"] = rec["from_addr"]
    rec["auth_results"] = ""; rec["received_spf"] = ""
    return rec


def paraphrase(rec):
    def f(s):
        for pat, rep in SYN:
            s = re.sub(pat, rep, s, flags=re.I)
        return s
    return _text_fields(rec, f)


def evaluate(model, recs, attack):
    rs = [attack(dict(r)) for r in recs]
    X = pd.DataFrame([F.extract_features(r) for r in rs])
    texts = [normalize_text(r["subject_clean"], r["body_clean"]) for r in rs]
    out = model.predict_frame(X, texts)
    return float((out.p_final >= 0.5).mean()), float(out.p_final.mean())


LABELS = {"tfidf_defense_off": "TF-IDF, без защиты", "tfidf_defense_on": "TF-IDF + deobfuscate",
          "bert_defense_off": "DistilBERT, без защиты", "bert_defense_on": "DistilBERT + deobfuscate"}


def plot(res):
    t = pd.DataFrame(res["detection_rate"]).rename(columns=LABELS)
    ax = t.plot.barh(figsize=(9, 6), xlim=(0, 1.02), width=.8, color=["#9DB4D3", "#2D5A9E", "#E8B48A", "#C2571A"])
    ax.set_xlabel("доля пойманного фишинга после атаки"); ax.invert_yaxis()
    ax.set_title(f"Обход детектора: {res['n_emails']} фишинговых писем из test")
    ax.legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False)
    plt.tight_layout(); plt.savefig(FIG / "adversarial.png", dpi=150); plt.close()
    return t


def main(n=200):
    df = pd.read_parquet(DATA / "emails.parquet")
    tr, va, te = make_splits(df)
    ham_texts = df.iloc[tr][df.iloc[tr].label == 0].body_clean.dropna().tolist()
    test_phish = df.iloc[te][df.iloc[te].label == 1]
    models = {"tfidf": PhishingCascade(stage2="tfidf")}
    if bert_available():
        models["bert"] = PhishingCascade(stage2="bert")
    # берём письма, которые базовый каскад (TF-IDF) ловит
    base = models["tfidf"]
    recs_all = test_phish.to_dict("records")
    X0 = pd.DataFrame([F.extract_features(r) for r in recs_all])
    ok = base.predict_frame(X0, [normalize_text(r["subject_clean"], r["body_clean"]) for r in recs_all]).p_final.values >= .5
    recs = [r for r, k in zip(recs_all, ok) if k]
    recs = rng.sample(recs, min(n, len(recs)))
    good_words = make_good_words(ham_texts)
    attacks = {"none": lambda r: r, "homoglyph": homoglyph, "zero_width": zero_width, "good_words": good_words,
               "plain_text": plain_text, "clean_links": clean_links, "clean_headers": clean_headers,
               "paraphrase": paraphrase,
               "combined": lambda r: good_words(paraphrase(homoglyph(zero_width(clean_headers(clean_links(plain_text(r)))))))}
    res = {"n_emails": len(recs), "detection_rate": {}}
    for mname, m in models.items():
        for defense in (False, True):
            F.DEOBFUSCATE = defense
            key = f"{mname}_defense_{'on' if defense else 'off'}"
            res["detection_rate"][key] = {}
            for aname, a in attacks.items():
                rng.seed(7)
                t = time.perf_counter()
                dr, mp = evaluate(m, recs, a)
                res["detection_rate"][key][aname] = round(dr, 3)
                print(f"{key:20s} {aname:14s} detection={dr:.3f} mean_p={mp:.3f} ({time.perf_counter() - t:.0f}s)", flush=True)
    F.DEOBFUSCATE = True
    (REP / "adversarial.json").write_text(json.dumps(res, indent=2))
    t = plot(res)
    print(t.to_string())


if __name__ == "__main__":
    main()
