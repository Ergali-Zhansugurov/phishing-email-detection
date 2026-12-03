"""Парсинг сырых писем (mbox / отдельные файлы) в единый табличный формат.

Безопасность: вложения НЕ сохраняются и НЕ открываются — считаем только метаданные
(имя, MIME-тип, размер, энтропия байтов). Ссылки только извлекаются как строки.
"""
from __future__ import annotations

import hashlib
import math
import mailbox
import re
from collections import Counter
from email import policy
from email.message import EmailMessage
from email.parser import BytesParser
from email.utils import parseaddr, parsedate_to_datetime
from pathlib import Path

from bs4 import BeautifulSoup, MarkupResemblesLocatorWarning
import warnings

warnings.filterwarnings("ignore", category=MarkupResemblesLocatorWarning)

URL_RE = re.compile(r"""(?i)\b((?:https?://|www\.)[^\s<>"'()\[\]]+)""")
MAX_BODY = 20_000  # символов — обрезаем гигантские письма


def _decode_part(part) -> str:
    try:
        payload = part.get_payload(decode=True)
        if payload is None:
            return ""
        charset = part.get_content_charset() or "utf-8"
        try:
            return payload.decode(charset, errors="replace")
        except LookupError:
            return payload.decode("latin-1", errors="replace")
    except Exception:
        return ""


def byte_entropy(data: bytes) -> float:
    """Энтропия Шеннона (бит/байт, 0..8). Упакованные/зашифрованные файлы ~7.5-8."""
    if not data:
        return 0.0
    n = len(data)
    return -sum(c / n * math.log2(c / n) for c in Counter(data).values())


def html_to_text_and_links(html: str):
    soup = BeautifulSoup(html, "lxml")
    links = []
    for a in soup.find_all("a"):
        href = (a.get("href") or "").strip()
        if href:
            links.append({"href": href, "text": a.get_text(" ", strip=True)[:200]})
    for t in soup(["script", "style"]):
        t.decompose()
    text = soup.get_text(" ", strip=True)
    forms = len(soup.find_all("form"))
    return text, links, forms


def _safe_header(msg, name) -> str:
    try:
        v = msg.get(name)
        return str(v) if v is not None else ""
    except Exception:
        return ""


def parse_message(msg: EmailMessage) -> dict:
    text_parts, html_parts, attachments = [], [], []
    for part in msg.walk() if msg.is_multipart() else [msg]:
        if part.is_multipart():
            continue
        ctype = part.get_content_type()
        disp = (part.get("Content-Disposition") or "").lower()
        filename = part.get_filename()
        if filename or "attachment" in disp:
            try:
                data = part.get_payload(decode=True) or b""
            except Exception:
                data = b""
            attachments.append({
                "filename": str(filename or ""),
                "mime": ctype,
                "size": len(data),
                "entropy": round(byte_entropy(data[:200_000]), 3),
            })
        elif ctype == "text/plain":
            text_parts.append(_decode_part(part))
        elif ctype == "text/html":
            html_parts.append(_decode_part(part))

    body_html = "\n".join(html_parts)
    html_text, links, n_forms = ("", [], 0)
    if body_html:
        try:
            html_text, links, n_forms = html_to_text_and_links(body_html)
        except Exception:
            pass
    body_text = "\n".join(text_parts).strip() or html_text
    # Голые URL из текста (если нет <a>)
    seen = {l["href"] for l in links}
    for u in URL_RE.findall(body_text):
        if u not in seen:
            links.append({"href": u, "text": ""})
            seen.add(u)

    date = _safe_header(msg, "Date")
    year = None
    try:
        year = parsedate_to_datetime(date).year
    except Exception:
        pass

    return {
        "subject": _safe_header(msg, "Subject")[:500],
        "from": _safe_header(msg, "From")[:300],
        "from_addr": parseaddr(_safe_header(msg, "From"))[1].lower(),
        "reply_to": parseaddr(_safe_header(msg, "Reply-To"))[1].lower(),
        "return_path": parseaddr(_safe_header(msg, "Return-Path"))[1].lower(),
        "auth_results": _safe_header(msg, "Authentication-Results")[:1000],
        "received_spf": _safe_header(msg, "Received-SPF")[:300],
        "x_mailer": _safe_header(msg, "X-Mailer")[:200],
        "content_type": msg.get_content_type(),
        "year": year,
        "body_text": body_text[:MAX_BODY],
        "body_html": body_html[:MAX_BODY],
        "has_html": bool(body_html),
        "n_forms": n_forms,
        "links": links[:200],
        "attachments": attachments,
    }


def iter_mbox(path: Path):
    mb = mailbox.mbox(str(path), factory=lambda f: BytesParser(policy=policy.default).parse(f))
    for msg in mb:
        if msg is not None:
            yield msg


def iter_dir(path: Path):
    for f in sorted(path.iterdir()):
        if f.is_file() and not f.name.startswith("cmds"):
            with open(f, "rb") as fh:
                yield BytesParser(policy=policy.default).parse(fh)


def content_hash(rec: dict) -> str:
    norm = re.sub(r"\s+", " ", (rec["subject"] + " " + rec["body_text"][:3000]).lower())
    return hashlib.md5(norm.encode("utf-8", "ignore")).hexdigest()
