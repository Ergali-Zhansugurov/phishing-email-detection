# Phishing Email Detection — каскадная AI-система обнаружения фишинга

Учебный проект по курсу «AI in Cyber Security», тема 3: классификация фишинговых писем.
Цепочка: **датасет → предобработка → признаки → модели → каскад → оценка → объяснимость → демо → отчёт для SOC**.

```
            ┌──────────────────────┐
 письмо ──► │ Правила политики     │ исполняемое вложение, двойное расширение, punycode,
 (.eml)     │ + репутация доменов  │ домен из блок-листа IOC → риск ≥ 0.95; Tranco-ранг доменов
            └──────────┬───────────┘
                       ▼
            ┌──────────────────────┐  p ≤ LOW и нет «фишинговой» лексики → ЛЕГИТИМНО
            │ Этап 1: LightGBM     │  p ≥ HIGH → ФИШИНГ   (пороги подобраны на validation)
            │ 50 признаков: From/  │
            │ Reply-To, бренды,    │  иначе ──┐
            │ URL, вложения, флаги │          ▼
            └──────────────────────┘  ┌──────────────────────┐
                                      │ Этап 2: текст        │  TF-IDF(1-2gram) + LogReg  или
                                      │ (≈8–13% писем)       │  DistilBERT (дообучен в Colab, работает на CPU)
                                      └──────────┬───────────┘
                                                 ▼
                                      ┌──────────────────────┐
                                      │ Этап 3: объяснение   │  только для риска ≥ 0.5:
                                      │ LLM / шаблон + SHAP  │  локальная qwen2.5:1.5b (Ollama) / шаблон
                                      └──────────────────────┘
```

## Результаты (train / val / test = 70 / 10 / 20; тест — 2 927 писем)

Модели обучены на train, пороги каскада подобраны на validation, тест открыт один раз.
См. `reports/metrics.json` и `reports/REPORT.md`. Кратко:

| Модель | Precision | Recall | F1 | ROC-AUC | FPR |
|---|---|---|---|---|---|
| Этап 1: LightGBM (50 признаков) | 0.9860 | 0.9761 | 0.9810 | 0.9978 | 1.11% |
| Этап 2: TF-IDF + LogReg | 0.9969 | 0.9800 | 0.9884 | 0.9996 | 0.25% |
| DistilBERT отдельно (Colab T4; 1.7 мс GPU, ~0.5 с CPU) | 0.9915 | 0.9908 | 0.9911 | 0.9989 | 0.68% |
| **Каскад LightGBM → TF-IDF** (8% писем на этапе 2) | 0.9923 | **0.9877** | 0.9900 | 0.9981 | 0.61% |
| **Каскад LightGBM → DistilBERT** (13% писем на этапе 2) | **0.9946** | 0.9861 | 0.9903 | 0.9986 | **0.43%** |
| Каскад, обучение 2002–07 → тест 2015–25 | 0.8543 | 0.9808 | 0.9132 | 0.9734 | 13.0% |

Слайды защиты: https://claude.ai/artifact/QMr8LFMBUtsboc5dWQ7CYo (приватные, открыть доступ через Share).
Colab-ноутбук DistilBERT: `notebooks/04_bert_colab.ipynb` (копия на Google Диске автора). Обученная модель — `models/distilbert-phish/` (fp16, 134 МБ): не в git (лимит GitHub 100 МБ), а в GitHub Release `distilbert-v1` → `gh release download distilbert-v1 -p distilbert_phish.zip && unzip distilbert_phish.zip -d models/`. Метрики — `reports/bert_metrics.json`.

## Данные

| Источник | Класс | Годы | Писем (после дедупликации) | Лицензия |
|---|---|---|---|---|
| [Nazario phishing corpus](https://monkey.org/~jose/phishing/) | фишинг | 2004–2007 | 3 360 | CC-BY-4.0 |
| Nazario phishing corpus | фишинг | 2015–2025 | 3 133 | CC-BY-4.0 |
| [SpamAssassin public corpus](https://spamassassin.apache.org/old/publiccorpus/) (easy/hard ham) | легит. | 2002 | 4 108 | Apache 2.0 |
| [Публичные рассылки Apache](https://lists.apache.org) (12 рассылок × 10 месяцев) | легит. | 2015–2025 | 4 030 | публичный архив |

Почему так: если фишинг взят из одних лет, а легитимные из других, модель учит **год/источник**, а не фишинг.
Поэтому оба класса есть в обеих эпохах, и мы отдельно проверяем перенос «обучение на 2002–07 → тест на 2015–25».
Артефакты источников (футеры рассылок, анонимизированный ящик Назарио, названия проектов Apache) маскируются.

## Структура

```
data/raw/            сырые корпуса (не в git) — scripts/download_data.sh
data/processed/      emails.parquet (единый формат), features.parquet, bert_data.csv.gz
src/parse_email.py   mbox/eml → поля: from, reply_to, return_path, auth_results, текст, html, ссылки(href+текст), метаданные вложений
src/build_dataset.py сборка, дедупликация, маскировка артефактов
src/features.py      50 признаков этапа 1 (заголовки, двойники брендов, URL, вложения, лексические флаги)
src/splits.py        единый сплит train/val/test = 70/10/20 для всех моделей
src/cascade.py       логика каскада + правила политики + этап 2 (TF-IDF или DistilBERT) + объяснения
src/train.py         обучение/сравнение моделей, подбор порогов на val, абляция, временной сдвиг, утечка, графики, ошибки
src/llm_explain.py   этап 3 (Ollama, потоковый вывод + кеш / Anthropic / шаблон)
src/reputation.py    репутация доменов: Tranco top-200k + блок-лист IOC (офлайн), эксперимент
src/adversarial.py   симуляция обхода детектора (гомоглифы, невидимые символы, good-words, чистка ссылок…)
models/              stage1_lgbm, stage2_tfidf_lr, distilbert-phish/, cascade_config.json (пороги), tranco, blocklist
src/export_for_bert.py  экспорт для Colab
notebooks/01_eda.ipynb  EDA (выполнен, с графиками)
notebooks/04_bert_colab.ipynb  дообучение DistilBERT на T4
app/app.py           Streamlit-демо; app/samples/*.eml — синтетические безопасные примеры
reports/             REPORT.md, metrics.json, figures/, errors_*.csv, PRESENTATION_PLAN.md
```

## Запуск

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

bash scripts/download_data.sh          # ~250 МБ, ~10 мин
python -m src.build_dataset            # ~3 мин → data/processed/emails.parquet
python -m src.train                    # ~2 мин → models/, reports/metrics.json, reports/figures/
streamlit run app/app.py               # демо
```

DistilBERT уже лежит в `models/distilbert-phish/` — в демо выбирается переключателем «Модель этапа 2».
Переобучить: `python -m src.export_for_bert` → загрузить `data/processed/bert_data.csv.gz` в Colab →
`notebooks/04_bert_colab.ipynb` (Run all, ~5 мин) → скачается `distilbert_phish.zip` →
`unzip distilbert_phish.zip -d models/ && mv models/bert_preds.csv reports/ && python -m src.train`.

LLM-объяснения (локально, без интернета):
```bash
# Ollama без sudo — в ~/.local/ollama (скачать: https://ollama.com/download/ollama-linux-amd64.tar.zst)
~/.local/ollama/bin/ollama serve &          # сервер на localhost:11434
~/.local/ollama/bin/ollama pull qwen2.5:1.5b
streamlit run app/app.py                    # демо само найдёт Ollama; иначе — шаблонное объяснение
```
На слабом CPU (i3, без GPU) объяснение пишется потоком 30–70 с; готовые объяснения кешируются в `.cache/`.
На машине мощнее: `OLLAMA_MODEL=qwen2.5:3b`. Облачный вариант: `LLM_BACKEND=anthropic ANTHROPIC_API_KEY=...`.

Эксперименты: `python -m src.adversarial` (обход детектора), `python -m src.reputation` (репутация доменов).

## Безопасность и этика
- Только открытые корпуса; никаких запросов к фишинговым доменам (только лексический анализ URL).
- Репутация — по офлайн-снимку Tranco и локальному блок-листу; DNS/WHOIS/HTTP к доменам из писем не выполняются.
- «Атаки» — только преобразования писем в памяти (`src/adversarial.py`), ничего не отправляется.
- Вложения не сохраняются и не открываются — только имя, MIME, размер, энтропия байтов.
- Примеры в `app/samples` синтетические, домены — зарезервированные/несуществующие, «exe» — текстовая заглушка.
