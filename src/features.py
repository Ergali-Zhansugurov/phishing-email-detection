"""Этап 1 каскада: табличные признаки из заголовков, доменов, ссылок и вложений.

Только лексический анализ — никаких DNS-запросов/переходов по ссылкам/открытия вложений.
В реальном SOC вместо этого используется threat intel (репутация домена, возраст WHOIS,
sandbox-детонация вложений) — см. отчёт.
"""
from __future__ import annotations

import ipaddress
import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import tldextract
from rapidfuzz.distance import Levenshtein

ROOT = Path(__file__).resolve().parents[1]
_TLD = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None)  # офлайн, встроенный снапшот PSL

# Бренды, которые чаще всего подделывают (APWG / Nazario). label -> легитимные регистрируемые домены
BRANDS = {
    "paypal": ["paypal.com"], "amazon": ["amazon.com", "amazon.co.uk", "amazon.de", "amazonses.com"],
    "apple": ["apple.com", "icloud.com"], "microsoft": ["microsoft.com", "live.com", "outlook.com", "office.com", "office365.com"],
    "google": ["google.com", "gmail.com"], "facebook": ["facebook.com", "facebookmail.com"],
    "netflix": ["netflix.com"], "ebay": ["ebay.com"], "chase": ["chase.com"], "wellsfargo": ["wellsfargo.com"],
    "bankofamerica": ["bankofamerica.com"], "citibank": ["citibank.com", "citi.com"], "dhl": ["dhl.com"],
    "fedex": ["fedex.com"], "ups": ["ups.com"], "usps": ["usps.com"], "irs": ["irs.gov"], "linkedin": ["linkedin.com"],
    "dropbox": ["dropbox.com"], "docusign": ["docusign.com", "docusign.net"], "adobe": ["adobe.com"],
    "instagram": ["instagram.com"], "whatsapp": ["whatsapp.com"], "yahoo": ["yahoo.com"], "aol": ["aol.com"],
    "coinbase": ["coinbase.com"], "binance": ["binance.com"], "metamask": ["metamask.io"], "steam": ["steampowered.com", "steamcommunity.com"],
    "southtrust": ["southtrust.com"], "barclays": ["barclays.co.uk"], "hsbc": ["hsbc.com"], "visa": ["visa.com"],
    "mastercard": ["mastercard.com"], "americanexpress": ["americanexpress.com"], "walmart": ["walmart.com"],
}
BRAND_DOMAINS = {d for v in BRANDS.values() for d in v}
# Общие слова, совпадающие с метками доменов брендов, дают ложные «двойники» (elivefree ~ live) — исключаем
GENERIC_LABELS = {"live", "office", "outlook", "visa", "citi", "chase", "steam", "gmail", "ups", "aol", "irs", "dhl",
                  "usps", "fedex", "icloud", "facebookmail", "amazonses", "office365"}
BRAND_LABELS = ({d.split(".")[0] for d in BRAND_DOMAINS} | set(BRANDS)) - GENERIC_LABELS

FREEMAIL = {"gmail.com", "yahoo.com", "hotmail.com", "outlook.com", "aol.com", "mail.ru", "yandex.ru",
            "gmx.com", "gmx.de", "live.com", "msn.com", "icloud.com", "protonmail.com", "zoho.com", "qq.com", "163.com"}
SHORTENERS = {"bit.ly", "tinyurl.com", "goo.gl", "t.co", "ow.ly", "is.gd", "buff.ly", "rebrand.ly", "cutt.ly",
              "shorturl.at", "rb.gy", "tiny.cc", "s.id", "t.ly", "lnkd.in", "bit.do"}
SUSPICIOUS_TLDS = {"zip", "mov", "xyz", "top", "tk", "ml", "ga", "cf", "gq", "ru", "cn", "work", "click", "link",
                   "info", "biz", "online", "site", "live", "shop", "buzz", "rest", "fit", "icu", "cyou", "sbs"}
EXEC_EXT = {"exe", "scr", "com", "js", "jse", "vbs", "vbe", "hta", "iso", "img", "lnk", "bat", "cmd", "ps1",
            "msi", "jar", "wsf", "pif", "cpl", "dll"}
MACRO_EXT = {"docm", "xlsm", "pptm", "dotm", "xlam", "xls", "doc"}
ARCHIVE_EXT = {"zip", "rar", "7z", "gz", "tar", "ace", "cab"}
HTML_EXT = {"htm", "html", "shtml", "svg"}
DOC_EXT = {"pdf", "doc", "docx", "xls", "xlsx", "txt", "rtf", "jpg", "png", "gif"}
EXPECTED_MIME = {"pdf": "pdf", "jpg": "image", "jpeg": "image", "png": "image", "gif": "image", "zip": "zip",
                 "htm": "html", "html": "html", "txt": "text", "doc": "msword", "docx": "officedocument",
                 "xlsx": "officedocument", "xls": "excel"}

# Лексические флаги — для объяснимости (что именно "кричит" в тексте)
LEX = {
    "urgency": r"\b(urgent|immediately|within (24|48|72) hours|as soon as possible|act now|final notice|expire[sd]?|deadline|right away|last warning)\b",
    "threat": r"\b(suspend(ed)?|locked|lock(ed)? out|terminat(ed|ion)|deactivat(ed|e)|restricted|unauthori[sz]ed|unusual (sign[- ]in|activity)|compromised|limited access)\b",
    "credential": r"\b(verify|confirm|validate|update|re-?activate) (your )?(account|identity|password|information|details|billing)|\b(password|login|log in|sign in|username|credentials?|ssn|social security|pin)\b",
    "money": r"\b(invoice|payment|refund|wire transfer|bank account|credit card|bitcoin|btc|usd|\$\d+|prize|lottery|won|inheritance|beneficiary)\b",
    "click": r"\b(click (here|below|the link)|follow the link|open the attached|download the attach|tap here)\b",
    "greeting_generic": r"\b(dear (customer|user|member|client|valued|account holder|sir|madam)|hello user)\b",
}
LEX_RE = {k: re.compile(v, re.I) for k, v in LEX.items()}


# --- Защита от обфускации текста (найдено в src/adversarial.py) ---------------------------------
# Невидимые символы (zero-width, soft hyphen) и кириллические/греческие буквы-двойники внутри латинских слов
# ломают и регулярки, и TF-IDF, и токенизатор BERT, а человек разницы не видит.
DEOBFUSCATE = True
_ZW = re.compile("[\u200b-\u200f\u2060\ufeff\u00ad]")
_CONF = str.maketrans("аеорсхуіјѕԁԛԝАЕОРСХУІЈЅВНКМТαοερτυνκΑΟΕΡΤΥΝΚΒΜΗΖΙ",
                      "aeopcxyijsdqwAEOPCXYIJSBHKMTaoeptuvkAOEPTYNKBMHZI")
_WORD = re.compile(r"\w+")


def _fix_word(m):
    w = m.group(0)
    if re.search(r"[a-zA-Z]", w) and re.search(r"[\u0370-\u03ff\u0400-\u04ff]", w):  # смешанный алфавит
        return w.translate(_CONF)
    if not re.search(r"[a-zA-Z]", w) and re.search(r"[\u0400-\u04ff]", w):
        t = w.translate(_CONF)          # слово целиком из «латинских» кириллических букв (сорy → copy)
        if re.fullmatch(r"[a-zA-Z0-9_]+", t) and len(re.findall(r"[^\W\d_]", w)) >= 3:
            return t
    return w


def deobfuscate(text: str) -> str:
    if not DEOBFUSCATE or not text:
        return text or ""
    text = unicodedata.normalize("NFKC", _ZW.sub("", text))
    return _WORD.sub(_fix_word, text)


@lru_cache(maxsize=200_000)
def split_domain(host: str):
    host = (host or "").lower().strip(".").split(":")[0]
    ext = _TLD(host)
    reg = ext.top_domain_under_public_suffix if hasattr(ext, "top_domain_under_public_suffix") else ext.registered_domain
    return reg or host, ext.domain or "", ext.suffix or "", ext.subdomain or ""


def is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host.strip("[]").split(":")[0])
        return True
    except ValueError:
        return bool(re.fullmatch(r"\d+(\.\d+){3}(:\d+)?", host or ""))


def has_mixed_script(s: str) -> bool:
    scripts = set()
    for ch in s:
        if ch.isalpha():
            name = unicodedata.name(ch, "")
            scripts.add(name.split(" ")[0])
    return len(scripts) > 1


HOMOGLYPH_MAP = str.maketrans({"0": "o", "1": "l", "3": "e", "5": "s", "@": "a", "$": "s", "!": "i"})


@lru_cache(maxsize=200_000)
def lookalike_score(domain_label: str, full_reg: str) -> tuple[int, int, str]:
    """(is_lookalike, contains_brand_not_official, brand). Двойник = близко по Левенштейну к бренду, но не бренд."""
    if not domain_label or full_reg in BRAND_DOMAINS:
        return 0, 0, ""
    norm = domain_label.translate(HOMOGLYPH_MAP).replace("rn", "m").replace("vv", "w")
    best = ""
    for b in BRAND_LABELS:
        if len(b) < 4:
            continue
        d = min(Levenshtein.distance(domain_label, b), Levenshtein.distance(norm, b))
        max_d = 0 if len(b) <= 5 else 1 if len(b) <= 8 else 2   # короткие бренды — только гомоглифы
        if 0 < d <= max_d or (norm == b and domain_label != b):
            return 1, 0, b
        if (b in domain_label or b in norm) and domain_label != b:
            best = b
    return 0, int(bool(best)), best


def _url_host(u: str) -> str:
    if u.lower().startswith("www."):
        u = "http://" + u
    try:
        return (urlparse(u).hostname or "").lower()
    except ValueError:
        return ""


def _ext_list(fn: str):
    parts = fn.lower().strip().split(".")
    return parts[1:] if len(parts) > 1 else []


LIST_ADDR_RE = re.compile(r"(^|[-+._])(return|bounces?|owner|request|admin|list|lists|dev|users?|general|announce|discuss)([-+._@]|$)|^\S+@lists?\.", re.I)


def is_list_addr(addr: str) -> bool:
    return bool(LIST_ADDR_RE.search(addr or ""))


def header_features(r) -> dict:
    f = {}
    from_dom = r["from_addr"].split("@")[-1] if "@" in r["from_addr"] else ""
    reg, label, suf, sub = split_domain(from_dom)
    rt_dom = r["reply_to"].split("@")[-1] if "@" in r["reply_to"] else ""
    rp_dom = r["return_path"].split("@")[-1] if "@" in r["return_path"] else ""
    # Адреса инфраструктуры рассылок (list@, -return-, bounce) — не признак фишинга, а способ доставки
    f["hdr_replyto_mismatch"] = int(bool(rt_dom) and not is_list_addr(r["reply_to"]) and split_domain(rt_dom)[0] != reg)
    f["hdr_returnpath_mismatch"] = int(bool(rp_dom) and not is_list_addr(r["return_path"]) and split_domain(rp_dom)[0] != reg)
    f["hdr_from_freemail"] = int(reg in FREEMAIL)
    f["hdr_from_punycode"] = int("xn--" in from_dom)
    f["hdr_from_digits"] = sum(c.isdigit() for c in r["from_addr"].split("@")[0])
    f["hdr_from_suspicious_tld"] = int(suf.split(".")[-1] in SUSPICIOUS_TLDS)
    look, contains, _ = lookalike_score(label, reg)
    f["hdr_from_lookalike"] = look
    f["hdr_from_brand_in_domain"] = contains
    disp = r["from"].split("<")[0].lower()
    brand_in_disp = next((b for b in BRAND_LABELS if len(b) >= 4 and b in re.sub(r"[^a-z]", "", disp)), "")
    f["hdr_display_brand_mismatch"] = int(bool(brand_in_disp) and reg not in BRAND_DOMAINS)
    f["hdr_display_has_email"] = int("@" in disp)
    ar = (r["auth_results"] + " " + r["received_spf"]).lower()
    for mech in ("spf", "dkim", "dmarc"):
        m = re.search(mech + r"=(\w+)", ar)
        v = m.group(1) if m else "none"
        f[f"auth_{mech}_fail"] = int(v in {"fail", "softfail", "permerror", "temperror"})
    subj = r["subject"] or ""
    letters = [c for c in subj if c.isalpha()]
    f["subj_upper_ratio"] = round(sum(c.isupper() for c in letters) / len(letters), 3) if letters else 0.0
    f["subj_exclaim"] = subj.count("!")
    f["subj_is_reply"] = int(bool(re.match(r"\s*(re|fwd?|aw)\s*:", subj, re.I)))
    f["subj_len"] = len(subj)
    return f


def url_features(r, from_reg: str) -> dict:
    links = json.loads(r["links"]) if isinstance(r["links"], str) else r["links"]
    hosts = [_url_host(l["href"]) for l in links if l["href"].lower().startswith(("http", "www."))]
    regs = [split_domain(h) for h in hosts if h]
    f = {
        "url_count": len(hosts),
        "url_unique_domains": len({x[0] for x in regs}),
        "url_ip_host": sum(is_ip(h) for h in hosts),
        "url_shortener": sum(x[0] in SHORTENERS for x in regs),
        "url_suspicious_tld": sum(x[2].split(".")[-1] in SUSPICIOUS_TLDS for x in regs),
        "url_punycode": sum("xn--" in h for h in hosts),
        "url_at_sign": sum("@" in l["href"].split("//", 1)[-1].split("/")[0] for l in links if l["href"].lower().startswith("http")),
        "url_max_len": max((len(l["href"]) for l in links), default=0),
        "url_http_only": sum(l["href"].lower().startswith("http://") for l in links),
        "url_many_subdomains": sum(x[3].count(".") >= 2 for x in regs),
        "url_mixed_script": sum(has_mixed_script(h) for h in hosts),
    }
    look = brand_path = 0
    for h, (reg, label, suf, sub) in zip([h for h in hosts if h], regs):
        l1, c1, _ = lookalike_score(label, reg)
        look += l1 or c1
        if reg not in BRAND_DOMAINS and any(b in sub for b in BRAND_LABELS if len(b) >= 4):
            brand_path += 1
    f["url_lookalike"] = look
    f["url_brand_in_subdomain"] = brand_path
    # Видимый текст выглядит как URL, но ведёт на другой домен — классический приём
    mism = 0
    for l in links:
        t = l.get("text", "")
        if re.search(r"(https?://|www\.)\S+|\b[\w-]+\.(com|net|org|gov|edu|co\.\w+)\b", t, re.I):
            th = _url_host(t if "://" in t else "http://" + t.split()[0])
            hh = _url_host(l["href"])
            if th and hh and split_domain(th)[0] != split_domain(hh)[0]:
                mism += 1
    f["url_text_href_mismatch"] = mism
    f["url_offdomain_ratio"] = round(sum(x[0] != from_reg for x in regs) / len(regs), 3) if regs else 0.0
    f["html_forms"] = int(r["n_forms"])
    return f


def attach_features(r) -> dict:
    att = json.loads(r["attachments"]) if isinstance(r["attachments"], str) else r["attachments"]
    f = dict(att_count=len(att), att_exec=0, att_double_ext=0, att_macro=0, att_archive=0, att_html=0,
             att_mime_mismatch=0, att_max_entropy=0.0, att_total_kb=0.0)
    for a in att:
        exts = _ext_list(a["filename"])
        last = exts[-1] if exts else ""
        f["att_exec"] += int(last in EXEC_EXT)
        f["att_double_ext"] += int(len(exts) >= 2 and exts[-2] in DOC_EXT and last in EXEC_EXT | ARCHIVE_EXT | HTML_EXT)
        f["att_macro"] += int(last in MACRO_EXT)
        f["att_archive"] += int(last in ARCHIVE_EXT)
        f["att_html"] += int(last in HTML_EXT)
        exp = EXPECTED_MIME.get(last)
        f["att_mime_mismatch"] += int(bool(exp) and exp not in a["mime"] and a["mime"] != "application/octet-stream")
        f["att_max_entropy"] = max(f["att_max_entropy"], a["entropy"])
        f["att_total_kb"] += a["size"] / 1024
    f["att_total_kb"] = round(f["att_total_kb"], 1)
    return f


def lexical_features(r) -> dict:
    text = (r.get("subject_clean", r["subject"]) or "") + " " + (r.get("body_clean", r["body_text"]) or "")[:8000]
    text = deobfuscate(text)
    f = {f"lex_{k}": len(rx.findall(text)) for k, rx in LEX_RE.items()}
    f["body_len_log"] = round(__import__("math").log1p(len(text)), 3)
    f["has_html"] = int(bool(r["has_html"]))
    return f


def extract_features(r) -> dict:
    from_dom = r["from_addr"].split("@")[-1] if "@" in r["from_addr"] else ""
    from_reg = split_domain(from_dom)[0]
    out = {}
    out.update(header_features(r))
    out.update(url_features(r, from_reg))
    out.update(attach_features(r))
    out.update(lexical_features(r))
    return out


def build_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame([extract_features(r) for r in df.to_dict("records")], index=df.index)


FEATURE_GROUPS = {
    "header": lambda c: c.startswith(("hdr_", "auth_", "subj_")),
    "url": lambda c: c.startswith(("url_", "html_")),
    "attachment": lambda c: c.startswith("att_"),
    "lexical": lambda c: c.startswith(("lex_", "body_", "has_html")),
}
