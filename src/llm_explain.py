"""Этап 3 (опционально): человекочитаемое объяснение риска через LLM — только для писем высокого риска.

В LLM отправляются ТОЛЬКО: тема, первые 1500 символов текста (адреса/ссылки замаскированы)
и сработавшие признаки. Бэкенды:
  - Ollama (локально, приватно, по умолчанию): `ollama serve` + `ollama pull qwen2.5:3b`
    LLM_BACKEND=auto (по умолчанию) — если Ollama отвечает на localhost:11434, используем её
  - Anthropic API:                 ANTHROPIC_API_KEY=... ; LLM_BACKEND=anthropic
Если LLM недоступна — шаблонное объяснение из признаков (без LLM), демо не ломается.
"""
from __future__ import annotations

import hashlib
import json
import os
import urllib.request
from pathlib import Path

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
    text = normalize_text(rec.get("subject", ""), rec.get("body_text", ""))[:700]
    feats = list(result.get("policy_rules", []))  # правила политики — самые сильные и понятные сигналы
    feats += list(dict.fromkeys(FEATURE_RU[f["feature"]] for f in result["stage1_top_features"]
                                if f["shap"] > 0 and f["value"] > 0 and f["feature"] in FEATURE_RU
                                and f["feature"] not in ("has_html", "subj_is_reply")))
    feats = feats[:5]
    return ("Ты аналитик SOC. Письмо помечено как фишинг (риск "
            f"{result['p_final']:.0%}). Признаки: {'; '.join(feats) or 'текст письма'}. "
            f"Текст (ссылки замаскированы): «{text}».\n"
            "Ответь по-русски ровно 3 короткими пунктами (всего не больше 60 слов): "
            "1) главный признак обмана, 2) приём социальной инженерии, 3) что делать SOC. Без вступления.")


OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
# 1.5B — компромисс для слабого CPU без GPU (i3, 8 ГБ): ~3–10 ток/с. На машине мощнее: OLLAMA_MODEL=qwen2.5:3b
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b")
CACHE = Path(__file__).resolve().parents[1] / ".cache" / "llm_explanations.json"


def _cache_key(rec, result):
    return hashlib.sha1(f"{OLLAMA_MODEL}|{_prompt(rec, result)}".encode()).hexdigest()


def _cache_get(key):
    try:
        return json.loads(CACHE.read_text()).get(key)
    except Exception:
        return None


def _cache_put(key, text):
    try:
        CACHE.parent.mkdir(exist_ok=True)
        d = json.loads(CACHE.read_text()) if CACHE.exists() else {}
        d[key] = text; CACHE.write_text(json.dumps(d, ensure_ascii=False, indent=1))
    except Exception:
        pass


def ollama_available() -> bool:
    try:
        tags = json.loads(urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=1).read())
        return any(m["name"].startswith(OLLAMA_MODEL) for m in tags.get("models", []))
    except Exception:
        return False


def _ollama_request(rec, result, stream):
    body = json.dumps({"model": OLLAMA_MODEL, "prompt": _prompt(rec, result), "stream": stream, "keep_alive": "60m",
                       "options": {"num_predict": 140, "temperature": 0.2}}).encode()
    req = urllib.request.Request(f"{OLLAMA_URL}/api/generate", data=body, headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=180)


def llm_explanation_stream(rec: dict, result: dict):
    """Потоковое объяснение (для Streamlit st.write_stream): токены появляются по мере генерации.
    Готовые объяснения кешируются на диске — повторный показ того же письма мгновенный."""
    key = _cache_key(rec, result)
    cached = _cache_get(key)
    if cached:
        yield cached
        return
    parts = []
    try:
        with _ollama_request(rec, result, stream=True) as r:
            for line in r:
                chunk = json.loads(line)
                parts.append(chunk.get("response", ""))
                yield parts[-1]
                if chunk.get("done"):
                    break
        _cache_put(key, "".join(parts))
    except Exception as e:
        yield template_explanation(result) + f"\n\n(LLM недоступна: {e})"


def llm_explanation(rec: dict, result: dict) -> str:
    backend = os.getenv("LLM_BACKEND", "auto").lower()
    if backend == "auto":
        backend = "ollama" if ollama_available() else ""
    try:
        if backend == "ollama":
            return "".join(llm_explanation_stream(rec, result))
        if backend == "anthropic":
            import anthropic
            msg = anthropic.Anthropic().messages.create(
                model=os.getenv("ANTHROPIC_MODEL", "claude-haiku-5-5"), max_tokens=600,
                messages=[{"role": "user", "content": _prompt(rec, result)}])
            return msg.content[0].text
    except Exception as e:  # LLM недоступна — не ломаем демо
        return template_explanation(result) + f"\n\n(LLM недоступна: {e})"
    return template_explanation(result)
