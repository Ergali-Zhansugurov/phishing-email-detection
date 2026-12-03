"""Сборка единого датасета из сырых корпусов -> data/processed/emails.parquet

Источники (все открытые):
  nazario_old  — Nazario phishing corpus 2004-2007 (phishing0-3.mbox, 20051114.mbox), CC-BY-4.0, label=1
  nazario_new  — Nazario phishing corpus 2015-2025 (phishing-YYYY), CC-BY-4.0, label=1
  spamassassin — SpamAssassin public corpus, easy_ham/easy_ham_2/hard_ham (2002), label=0
  apache       — публичные архивы рассылок Apache (lists.apache.org), 2015-2025, label=0

Запуск:  python -m src.build_dataset   (из корня проекта)
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd

from src.parse_email import content_hash, iter_dir, iter_mbox, parse_message

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"


def sources():
    naz = RAW / "nazario"
    for f in sorted(naz.iterdir()):
        if f.name.startswith("phishing-"):
            yield "nazario_new", 1, iter_mbox(f), f.name
        elif f.suffix == ".mbox":
            yield "nazario_old", 1, iter_mbox(f), f.name
    for d in ["easy_ham", "easy_ham_2", "hard_ham"]:
        yield "spamassassin", 0, iter_dir(RAW / "spamassassin" / d), d
    for f in sorted((RAW / "apache").glob("*.mbox")):
        yield "apache", 0, iter_mbox(f), f.name


# --- Удаление артефактов источника (иначе модель учит "откуда письмо", а не "фишинг ли это")
FOOTER_PATTERNS = [
    r"-{5,}\s*\n?To unsubscribe.*",              # Apache footer
    r"To unsubscribe, e-mail:.*",
    r"For additional commands, e-mail:.*",
    r"_{10,}\s*\n.*mailing list.*",              # SpamAssassin-эпоха: списки рассылки
    r"https?://(?:www\.)?lists?\.[^\s]+",
    r"https?://xent\.com[^\s]*",
]
FOOTER_RE = re.compile("|".join(FOOTER_PATTERNS), re.I | re.S)
MASK_RE = [
    (re.compile(r"monkey\.org|jose(?:@| )", re.I), " "),   # анонимизированный ящик Назарио
    (re.compile(r"\bapache\b|\basf\b", re.I), " "),
]


def clean_text(s: str) -> str:
    s = FOOTER_RE.sub(" ", s or "")
    for rx, rep in MASK_RE:
        s = rx.sub(rep, s)
    return s


APACHE_PER_FILE = 40  # баланс классов: ~4k современных легитимных писем


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, seen, dups, errors = [], set(), 0, 0
    for source, label, it, fname in sources():
        n = 0
        while True:
            try:
                msg = next(it)
            except StopIteration:
                break
            except Exception:
                errors += 1
                continue
            try:
                rec = parse_message(msg)
            except Exception:
                errors += 1
                continue
            if not (rec["body_text"].strip() or rec["subject"].strip()):
                continue
            h = content_hash(rec)
            if h in seen:
                dups += 1
                continue
            seen.add(h)
            rec.update(source=source, label=label, file=fname, hash=h)
            rows.append(rec)
            n += 1
            if source == "apache" and n >= APACHE_PER_FILE:
                break
        print(f"{source:13s} {fname:32s} {n:5d}", flush=True)

    df = pd.DataFrame(rows)
    df["era"] = df["source"].map({"nazario_old": "old", "spamassassin": "old",
                                  "nazario_new": "new", "apache": "new"})
    df["subject_clean"] = df["subject"].map(clean_text)
    df["body_clean"] = df["body_text"].map(clean_text)
    df["links"] = df["links"].map(json.dumps)
    df["attachments"] = df["attachments"].map(json.dumps)
    df.insert(0, "id", range(len(df)))
    df.to_parquet(OUT / "emails.parquet", index=False)
    print(f"\nВсего: {len(df)}  дубликатов удалено: {dups}  ошибок парсинга: {errors}")
    print(df.groupby(["source", "label"]).size())


if __name__ == "__main__":
    main()
