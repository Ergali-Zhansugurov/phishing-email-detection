"""Streamlit-демо: загрузить .eml или вставить письмо -> риск по этапам каскада + объяснение.

Запуск (из корня проекта):  streamlit run app/app.py
"""
import re
import sys
from email import policy
from email.parser import BytesParser
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.cascade import PhishingCascade, bert_available  # noqa: E402
from src.llm_explain import (OLLAMA_MODEL, llm_explanation_stream, ollama_available,  # noqa: E402
                             template_explanation)
from src.parse_email import parse_message  # noqa: E402

st.set_page_config(page_title="Phishing Cascade Demo", page_icon="🎣", layout="wide")


@st.cache_resource
def load(stage2: str):
    return PhishingCascade(stage2=stage2)


def _host(u: str) -> str:
    u = (u or "").strip()
    if not re.match(r"^[a-z][a-z0-9+.-]*://", u, re.I):
        u = "http://" + u
    return (urlparse(u).hostname or "").lower().removeprefix("www.")


def show_email(rec: dict):
    """Само письмо — только как текст: HTML не рендерится, ссылки не кликабельны, вложения не открываются."""
    with st.container(border=True):
        st.markdown("**✉️ Письмо**")
        hdr = [("От", rec["from"]), ("Тема", rec["subject"]), ("Ответ уйдёт на (Reply-To)", rec["reply_to"]),
               ("Return-Path", rec["return_path"]), ("Authentication-Results", rec["auth_results"])]
        rows = []
        for k, v in hdr:
            if not v:
                continue
            note = ""
            if k.startswith("Ответ") and rec["from_addr"] and v != rec["from_addr"]:
                note = "⚠ не совпадает с отправителем"
            rows.append({"поле": k, "значение": v, "": note})
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        for a in rec["attachments"]:
            st.warning(f"📎 Вложение: `{a['filename']}` · {a['mime']} · {a['size']} байт — не открывается, "
                       "анализируются только имя/тип/размер")
        body = rec["body_text"].strip() or "(пустое тело письма)"
        st.caption("Текст письма" + (" (HTML показан как текст — без картинок и скриптов)" if rec["has_html"] else ""))
        with st.container(height=220):
            st.text(body)
        links = []
        for l in rec["links"][:20]:
            t, h = l.get("text") or "", l.get("href") or ""
            looks_url = bool(re.search(r"[a-z0-9-]+\.[a-z]{2,}", t, re.I)) and " " not in t.strip()
            bad = looks_url and _host(t) and _host(t) != _host(h)
            links.append({"видимый текст": t or "—", "реальный адрес": h, "": "⚠ текст ≠ адрес" if bad else ""})
        if links:
            st.caption("Ссылки (не открываются)")
            st.dataframe(pd.DataFrame(links), width="stretch", hide_index=True)


with st.sidebar:
    st.header("Настройки")
    opts = ["DistilBERT (дообучен)", "TF-IDF + LogReg"] if bert_available() else ["TF-IDF + LogReg"]
    s2 = st.radio("Модель этапа 2 (текст)", opts)
    llm_ok = ollama_available()
    use_llm = st.toggle(f"LLM-объяснение (Ollama, {OLLAMA_MODEL})", value=llm_ok, disabled=not llm_ok)
    if not llm_ok:
        st.caption("Ollama не запущена → объяснение по шаблону. Запуск: `ollama serve`")

model = load("bert" if s2.startswith("DistilBERT") else "tfidf")
st.title("🎣 Каскадный детектор фишинговых писем")
st.caption(f"Правила политики + Этап 1: заголовки/URL/вложения (LightGBM) → если {model.low} < p < {model.high} "
           f"или есть фишинговая лексика: Этап 2: текст ({s2}) → Этап 3: объяснение (LLM/шаблон). "
           "Пороги подобраны на validation-выборке.")

samples = sorted((ROOT / "app" / "samples").glob("*.eml"))
c1, c2 = st.columns([1, 1])
with c1:
    up = st.file_uploader("Загрузить .eml", type=["eml"])
    pick = st.selectbox("…или пример", ["—"] + [s.name for s in samples])
with c2:
    raw = st.text_area("…или вставить письмо целиком (с заголовками) / просто текст", height=180)

data = None
if up is not None:
    data = up.read()
elif pick != "—":
    data = (ROOT / "app" / "samples" / pick).read_bytes()
elif raw.strip():
    data = raw.encode() if ":" in raw.split("\n", 1)[0] else f"Subject: \n\n{raw}".encode()

if data:
    msg = BytesParser(policy=policy.default).parsebytes(data)
    rec = parse_message(msg)
    res = model.analyze(rec)

    show_email(rec)

    color ={"high": "🔴", "medium": "🟠", "low": "🟢"}[res["risk"]]
    st.subheader(f"{color} {res['verdict']} — риск {res['p_final']:.1%}")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Этап 1 (метаданные)", f"{res['p_stage1']:.1%}", f"{res['latency_ms']['stage1']} мс", delta_color="off")
    m2.metric(f"Этап 2 ({res['stage2_model']})", f"{res['p_stage2']:.1%}", f"{res['latency_ms']['stage2']} мс", delta_color="off")
    m3.metric("Ушло на этап 2?", "да" if res["routed_to_stage2"] else "нет")
    st.caption(f"Маршрут: {res['route_reason']}")
    for r in res["policy_rules"]:
        st.error(f"Правило политики: {r}")
    m4.metric("From", rec["from_addr"] or "—")

    a, b = st.columns(2)
    with a:
        st.markdown("**Этап 1 — вклад признаков (SHAP)**  \n+ толкает к фишингу, − к легитимному")
        sh = pd.DataFrame(res["stage1_top_features"]).set_index("feature")
        st.bar_chart(sh["shap"])
        st.dataframe(sh, width="stretch")
    with b:
        st.markdown("**Этап 2 — слова с наибольшим вкладом**  \n(считается по прозрачной модели TF-IDF; DistilBERT — чёрный ящик)")
        tw = pd.DataFrame(res["stage2_top_words"])
        if len(tw):
            st.bar_chart(tw.set_index("term")["weight"])
        if res["lexical_hits"]:
            st.markdown("**Сработавшие лексические флаги:**")
            for k, v in res["lexical_hits"].items():
                st.write(f"- `{k}`: {', '.join(v)}")

    st.markdown("**Этап 3 — объяснение для аналитика SOC**")
    if res["p_final"] >= 0.5:
        if use_llm:
            st.caption(f"Генерирует локальная {OLLAMA_MODEL} (ничего не уходит в интернет)")
            st.write_stream(llm_explanation_stream(rec, res))
        else:
            st.info(template_explanation(res))
    else:
        st.write("Низкий риск — LLM не вызывается (экономия).")

    st.markdown("**Репутация доменов (офлайн threat intel: Tranco top-200k + локальный блок-лист IOC)**")
    st.dataframe(pd.DataFrame(res["reputation_table"]), width="stretch", hide_index=True)
    st.caption("Домены не резолвятся и не открываются. В SOC здесь же — возраст домена (WHOIS/RDAP), "
               "passive DNS, VirusTotal/URLhaus через API.")

    with st.expander("Ссылки и вложения (только метаданные, ничего не открывается)"):
        st.json({"links": rec["links"][:20], "attachments": rec["attachments"]})
    with st.expander("Все признаки этапа 1"):
        st.json(res["features"])
