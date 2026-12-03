"""Этап 3 (опционально): человекочитаемое объяснение риска через LLM — только для писем высокого риска.

В LLM отправляются ТОЛЬКО: тема, первые 1500 символов текста (адреса/ссылки замаскированы)
и сработавшие признаки. Бэкенды:
  - Ollama (локально, приватно):   ollama pull qwen2.5:3b ; LLM_BACKEND=ollama
  - Anthropic API:                 ANTHROPIC_API_KEY=... ; LLM_BACKEND=anthropic
Если ничего не настроено — шаблонное объяснение из признаков (без LLM).
"""
from __future__ import annotations

import json
import os
import urllib.request

from src.cascade import normalize_text

FEATURE_RU = {
    "hdr_display_brand_mismatch": "имя отправителя содержит бренд, но домен не принадлежит бренду",
    "hdr_replyto_mismatch": "Reply-To ведёт на другой домен, чем From",
    "hdr_returnpath_mismatch": "Return-Path не совпадает с доменом отправителя",
    "hdr_from_lookalike": "домен отправителя похож на домен известного бренда (двойник)",
    "hdr_from_freemail": "письмо от бесплатного почтового сервиса",
    "url_text_href_mismatch": "текст ссылки показывает один адрес, а ведёт на другой",
    "url_ip_host": "ссылка ведёт на IP-адрес вместо домена",
    "url_lookalike": "в ссылках домены-двойники брендов",
    "url_brand_in_subdomain": "бренд спрятан в поддомене чужого домена",
    "url_shortener": "используются сокращатели ссылок",
    "url_suspicious_tld": "подозрительные доменные зоны",
    "url_offdomain_ratio": "ссылки ведут не на домен отправителя",
    "url_http_only": "ссылки без HTTPS",
    "att_exec": "исполняемое вложение",
    "att_double_ext": "двойное расширение вложения",
    "att_html": "HTML-вложение (часто — поддельная форма входа)",
    "lex_credential": "просьба ввести/подтвердить учётные данные",
    "lex_urgency": "давление срочностью",
    "lex_threat": "угроза блокировки/взлома аккаунта",
    "lex_click": "призыв перейти по ссылке",
    "lex_greeting_generic": "обезличенное обращение («Dear Customer»)",
    "subj_is_reply": "тема как ответ (Re:) — характерно для переписки",
    "has_html": "HTML-письмо",
    "auth_spf_fail": "SPF не пройден", "auth_dkim_fail": "DKIM не пройден", "auth_dmarc_fail": "DMARC не пройден",
}


def template_explanation(result: dict) -> str:
    reasons = [f"• {FEATURE_RU.get(f['feature'], f['feature'])}" for f in result["stage1_top_features"]
               if f["shap"] > 0 and f["value"] > 0][:5]
    words = [w["term"] for w in result["stage2_top_words"] if w["weight"] > 0][:6]
    txt = f"Вердикт: {result['verdict']} (риск {result['p_final']:.0%}).\n"
    if result.get("policy_rules"):
        txt += "Сработали правила политики:\n" + "\n".join("• " + r for r in result["policy_rules"]) + "\n"
    if reasons:
        txt += "Технические признаки:\n" + "\n".join(reasons) + "\n"
    if words:
        txt += "Подозрительные фразы в тексте: " + ", ".join(words) + "\n"
    txt += "Рекомендация SOC: не переходить по ссылкам, проверить отправителя по независимому каналу, " \
           "при совпадении с кампанией — заблокировать домен/URL и найти похожие письма в почтовом шлюзе."
    return txt


def _prompt(rec: dict, result: dict) -> str:
    text = normalize_text(rec.get("subject", ""), rec.get("body_text", ""))[:1500]
    feats = [FEATURE_RU.get(f["feature"], f["feature"]) for f in result["stage1_top_features"] if f["shap"] > 0]
    return ("Ты аналитик SOC. Классификатор пометил письмо как фишинг с вероятностью "
            f"{result['p_final']:.2f}. Сработавшие признаки: {feats}. "
            f"Текст письма (ссылки и адреса замаскированы): «{text}».\n"
            "Объясни по-русски в 3–5 пунктах, почему письмо подозрительно, какой приём социальной инженерии "
            "используется, и что сделать пользователю и SOC. Не выдумывай фактов, которых нет в тексте.")


def llm_explanation(rec: dict, result: dict) -> str:
    backend = os.getenv("LLM_BACKEND", "").lower()
    try:
        if backend == "ollama":
            body = json.dumps({"model": os.getenv("OLLAMA_MODEL", "qwen2.5:3b"), "prompt": _prompt(rec, result),
                               "stream": False}).encode()
            req = urllib.request.Request("http://localhost:11434/api/generate", data=body,
                                         headers={"Content-Type": "application/json"})
            return json.loads(urllib.request.urlopen(req, timeout=120).read())["response"]
        if backend == "anthropic":
            import anthropic
            msg = anthropic.Anthropic().messages.create(
                model=os.getenv("ANTHROPIC_MODEL", "claude-haiku-5-5"), max_tokens=600,
                messages=[{"role": "user", "content": _prompt(rec, result)}])
            return msg.content[0].text
    except Exception as e:  # LLM недоступна — не ломаем демо
        return template_explanation(result) + f"\n\n(LLM недоступна: {e})"
    return template_explanation(result)
