"""Репутация доменов (офлайн-симуляция threat intel).

Что делаем:
  * Tranco top-200k (снимок списка популярных доменов, файл в models/) — "домен известен и посещаем".
    Фишинговые домены почти никогда не попадают в топ: они живут дни-недели.
  * Локальный блок-лист IOC (models/blocklist_domains.txt) — как фид TI в SOC.
Чего НЕ делаем (по правилам проекта): DNS/WHOIS/HTTP-запросы к доменам из писем.
В реальном SOC сюда добавляются возраст домена (WHOIS/RDAP), passive DNS, VirusTotal/URLhaus — через API TI.

Ограничение (важно для отчёта): снимок Tranco сделан в 2026 г., а часть писем — 2004–2007 гг.
Старые фишинговые домены давно мертвы, а apache.org жив → признак частично "знает будущее".
Поэтому репутация — отдельный слой и отдельный эксперимент, а не часть основной модели.
"""
from __future__ import annotations

import gzip
import json
import math
from functools import lru_cache
from pathlib import Path

from src.features import _url_host, is_ip, split_domain

MODELS = Path(__file__).resolve().parents[1] / "models"
UNRANKED = 1_000_000  # всё, что не в top-200k


@lru_cache(maxsize=1)
def _ranks() -> dict[str, int]:
    with gzip.open(MODELS / "tranco_top200k.csv.gz", "rt") as f:
        return {d: int(r) for r, d in (line.strip().split(",", 1) for line in f if line.strip())}


@lru_cache(maxsize=1)
def _blocklist() -> set[str]:
    p = MODELS / "blocklist_domains.txt"
    if not p.exists():
        return set()
    return {l.strip().lower() for l in p.read_text().splitlines() if l.strip() and not l.startswith("#")}


def domain_rank(domain: str) -> int:
    reg = split_domain(domain)[0]
    return _ranks().get(reg, UNRANKED)


def reputation_features(r) -> dict:
    links = json.loads(r["links"]) if isinstance(r["links"], str) else r["links"]
    from_dom = r["from_addr"].split("@")[-1].lower() if "@" in (r["from_addr"] or "") else ""
    hosts = [h for h in (_url_host(l["href"]) for l in links if l["href"].lower().startswith(("http", "www."))) if h]
    regs = {split_domain(h)[0] for h in hosts if not is_ip(h)}
    ranks = [domain_rank(d) for d in regs]
    bl = _blocklist()
    fr = domain_rank(from_dom) if from_dom else UNRANKED
    return {
        "rep_from_log_rank": math.log10(fr),
        "rep_from_unranked": int(fr >= UNRANKED),
        "rep_link_unranked_share": (sum(x >= UNRANKED for x in ranks) / len(ranks)) if ranks else 0.0,
        "rep_link_min_log_rank": math.log10(min(ranks)) if ranks else 0.0,
        "rep_blocklisted": int(any(split_domain(d)[0] in bl or d in bl for d in regs | {from_dom} if d)),
    }


def reputation_report(r) -> list[dict]:
    """Для демо: таблица доменов из письма с рангом и статусом блок-листа."""
    links = json.loads(r["links"]) if isinstance(r["links"], str) else r["links"]
    out, seen = [], set()
    from_dom = r["from_addr"].split("@")[-1].lower() if "@" in (r["from_addr"] or "") else ""
    items = [("From", from_dom)] + [("ссылка", _url_host(l["href"])) for l in links
                                    if l["href"].lower().startswith(("http", "www."))]
    for kind, h in items:
        if not h or h in seen:
            continue
        seen.add(h)
        if is_ip(h):
            out.append({"где": kind, "домен": h, "Tranco ранг": "—", "статус": "IP вместо домена"}); continue
        reg = split_domain(h)[0]; rk = domain_rank(h)
        st = "в блок-листе IOC" if reg in _blocklist() or h in _blocklist() else \
             "популярный" if rk <= 10_000 else "известный" if rk < UNRANKED else "неизвестный (нет в топ-200k)"
        out.append({"где": kind, "домен": h, "Tranco ранг": f"{rk:,}".replace(",", " ") if rk < UNRANKED else "—", "статус": st})
    return out


def main():
    """Эксперимент: что даёт репутация доменов этапу 1 (и где она «подглядывает в будущее»)."""
    import numpy as np
    import pandas as pd

    from src.splits import make_splits
    from src.train import DATA, REP, metrics, stage1_models
    df = pd.read_parquet(DATA / "emails.parquet")
    X = pd.read_parquet(DATA / "features.parquet")
    R = pd.DataFrame([reputation_features(r) for r in df.to_dict("records")], index=df.index)
    y = df.label.values
    tr, va, te = make_splits(df)
    old, new = np.where(df.era == "old")[0], np.where(df.era == "new")[0]
    res = {"rep_feature_means_by_class": R.groupby(y).mean().round(3).to_dict()}
    for name, M in {"stage1_base": X, "stage1_plus_reputation": pd.concat([X, R], axis=1), "reputation_only": R}.items():
        m = stage1_models()["LightGBM"].fit(M.iloc[tr], y[tr])
        r1 = metrics(y[te], m.predict_proba(M.iloc[te])[:, 1])
        m = stage1_models()["LightGBM"].fit(M.iloc[old], y[old])
        r2 = metrics(y[new], m.predict_proba(M.iloc[new])[:, 1])
        res[name] = {"random_split": r1, "temporal_old_to_new": r2}
        print(f"{name:24s} random f1={r1['f1']:.4f} fpr={r1['fpr']:.4f} | temporal f1={r2['f1']:.4f} fpr={r2['fpr']:.4f}")
    (REP / "reputation.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=float))
    print(R.groupby(y).mean().round(3))


if __name__ == "__main__":
    main()
