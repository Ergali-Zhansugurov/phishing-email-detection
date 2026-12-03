# Phishing Email Detection — каскадная AI-система обнаружения фишинга

Учебный проект по курсу «AI in Cyber Security», тема 3: классификация фишинговых писем.
Цепочка: **датасет → предобработка → признаки → модели → каскад → оценка → объяснимость → демо → отчёт для SOC**.

```
            ┌──────────────────────┐
 письмо ──► │ Правила политики     │ исполняемое вложение, двойное расширение, домен-двойник → риск ≥ 0.95
 (.eml)     └──────────┬───────────┘
                       ▼
            ┌──────────────────────┐  p ≤ 0.02 и нет «фишинговой» лексики → ЛЕГИТИМНО
            │ Этап 1: LightGBM     │  p ≥ 0.98 → ФИШИНГ
            │ 50 признаков: From/  │
            │ Reply-To, бренды,    │  иначе ──┐
            │ URL, вложения, флаги │          ▼
            └──────────────────────┘  ┌──────────────────────┐
                                      │ Этап 2: текст        │  TF-IDF(1-2gram) + LogReg
                                      │ (≈8–13% писем)       │  (DistilBERT — ноутбук для Colab)
                                      └──────────┬───────────┘
                                                 ▼
                                      ┌──────────────────────┐
                                      │ Этап 3: объяснение   │  только для риска ≥ 0.5:
                                      │ LLM / шаблон + SHAP  │  Ollama / Claude API / шаблон
                                      └──────────────────────┘
```

## Результаты (тест 20%, 2 927 писем)

См. `reports/metrics.json` и `reports/REPORT.md`. Кратко:

| Модель | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Этап 1: LightGBM (50 признаков) | 0.9836 | 0.9853 | 0.9777 | 0.9815 | 0.9975 |
| Этап 2: TF-IDF + LogReg | 0.9901 | 0.9969 | 0.9808 | 0.9887 | 0.9997 |
| **Каскад** (12% писем доходят до этапа 2) | **0.9915** | 0.9930 | **0.9877** | **0.9904** | 0.9982 |
| DistilBERT, дообучен (Colab T4; 2 мс/письмо GPU, ~1.6 с CPU) | 0.9932 | 0.9923 | 0.9923 | 0.9923 | 0.9991 |
| Каскад, обучение 2002–07 → тест 2015–25 | 0.9324 | 0.8818 | 0.9764 | 0.9267 | 0.9764 |

Слайды защиты: https://claude.ai/artifact/QMr8LFMBUtsboc5dWQ7CYo (приватные, открыть доступ через Share).
Colab-ноутбук DistilBERT: на Google Диске автора (`04_bert_colab.ipynb`), метрики — `reports/bert_metrics.json`.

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
src/cascade.py       логика каскада + правила политики + объяснения (SHAP, вклад n-грамм)
src/train.py         обучение/сравнение моделей, абляция, временной сдвиг, проверка утечки, графики, анализ ошибок
src/llm_explain.py   этап 3 (Ollama / Anthropic / шаблон)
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

DistilBERT: `python -m src.export_for_bert` → загрузить `data/processed/bert_data.csv.gz` в Colab → `notebooks/04_bert_colab.ipynb`.

LLM-объяснения (опционально): `LLM_BACKEND=ollama` (нужен `ollama pull qwen2.5:3b`) или
`LLM_BACKEND=anthropic ANTHROPIC_API_KEY=...`. Без настройки — шаблонное объяснение по признакам.

## Безопасность и этика
- Только открытые корпуса; никаких запросов к фишинговым доменам (только лексический анализ URL).
- Вложения не сохраняются и не открываются — только имя, MIME, размер, энтропия байтов.
- Примеры в `app/samples` синтетические, домены — зарезервированные/несуществующие, «exe» — текстовая заглушка.
