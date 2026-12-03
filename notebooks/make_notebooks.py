"""Генерирует ноутбуки проекта (чтобы они были воспроизводимыми и одинаковыми у всей команды).
python notebooks/make_notebooks.py && jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
"""
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).parent


def nb(cells):
    n = nbf.v4.new_notebook()
    n.cells = [nbf.v4.new_markdown_cell(c[3:]) if c.startswith("md:") else nbf.v4.new_code_cell(c) for c in cells]
    n.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return n


eda = nb([
    "md:# 01 — EDA: датасет фишинговых и легитимных писем\n"
    "Источники: Nazario phishing corpus (2004–2007, 2015–2025, CC-BY-4.0), SpamAssassin ham (2002), "
    "публичные рассылки Apache (2015–2025). Сборка: `python -m src.build_dataset`.",
    "import sys, json; sys.path.insert(0, '..')\nimport pandas as pd, numpy as np, matplotlib.pyplot as plt\n"
    "df = pd.read_parquet('../data/processed/emails.parquet'); X = pd.read_parquet('../data/processed/features.parquet')\n"
    "print(df.shape); df.groupby(['source','era','label']).size().rename('n').reset_index()",
    "md:## Распределение по годам и источникам\nВажно: оба класса представлены в обеих эпохах — иначе модель учила бы «год письма», а не фишинг.",
    "ax = df[df.year.between(2000, 2026)].pivot_table(index='year', columns='source', values='id', aggfunc='count').plot.bar(stacked=True, figsize=(11,4))\n"
    "ax.set_title('Письма по годам'); plt.tight_layout(); plt.savefig('../reports/figures/eda_years.png', dpi=150)",
    "md:## Длина писем, HTML, ссылки, вложения",
    "summary = X.assign(label=df.label).groupby('label')[['body_len_log','has_html','url_count','url_unique_domains','att_count','html_forms']].mean().T\n"
    "summary.columns=['legit','phish']; summary.round(3)",
    "fig, axs = plt.subplots(1, 3, figsize=(13, 3.5))\n"
    "for ax, c in zip(axs, ['body_len_log', 'url_count', 'url_max_len']):\n"
    "    for l, nm in [(0,'legit'),(1,'phish')]:\n"
    "        ax.hist(X[c][df.label==l].clip(upper=X[c].quantile(.99)), bins=40, alpha=.6, label=nm, density=True)\n"
    "    ax.set_title(c); ax.legend()\n"
    "plt.tight_layout(); plt.savefig('../reports/figures/eda_distributions.png', dpi=150)",
    "md:## Доля писем, где срабатывает признак (бинаризовано)",
    "binf = [c for c in X.columns if c.startswith(('hdr_','url_','att_','lex_','auth_','html_')) and c not in ('url_max_len','url_offdomain_ratio','att_max_entropy','att_total_kb','hdr_from_digits')]\n"
    "rate = (X[binf] > 0).assign(label=df.label).groupby('label').mean().T; rate.columns=['legit','phish']\n"
    "rate['lift'] = (rate.phish + 1e-3) / (rate.legit + 1e-3); rate = rate.sort_values('lift', ascending=False)\n"
    "ax = rate[['legit','phish']].head(20).plot.barh(figsize=(8,7)); ax.invert_yaxis(); ax.set_title('Доля писем с признаком')\n"
    "plt.tight_layout(); plt.savefig('../reports/figures/eda_feature_rates.png', dpi=150); rate.round(3).head(25)",
    "md:## Вложения\nПубличные корпуса почти не содержат вредоносных вложений (Nazario намеренно их вычищал) — "
    "компонент вложений работает на метаданных и проверяется на синтетических примерах (`app/samples`).",
    "att = df.attachments.map(json.loads).explode().dropna()\natt = pd.DataFrame(att.tolist(), index=att.index).join(df.label)\n"
    "att['ext'] = att.filename.str.lower().str.extract(r'\\.([a-z0-9]{1,5})$')\natt.groupby(['label','ext']).size().sort_values(ascending=False).head(20)",
    "md:## Примеры\nПо одному письму каждого источника (обрезано).",
    "for s in df.source.unique():\n    r = df[df.source==s].sample(1, random_state=1).iloc[0]\n"
    "    print(f'=== {s} {r.year} | {r[\"from\"]} | {r.subject}\\n{r.body_clean[:400]}\\n')",
])

bert = nb([
    "md:# 04 — Дообучение DistilBERT (Google Colab, GPU T4)\n"
    "1. Среда выполнения → Сменить среду → **T4 GPU**.\n"
    "2. Загрузите `data/processed/bert_data.csv.gz` (создаётся `python -m src.export_for_bert`) в панель Files слева.\n"
    "3. Run all (~5 мин на T4). В конце скачивается `distilbert_phish.zip`: модель (fp16, ~130 МБ), "
    "`bert_preds.csv` (вероятности для val/test) и `bert_metrics.json`.\n"
    "4. Локально: `unzip distilbert_phish.zip -d models/` → модель работает на CPU как этап 2 каскада.\n\n"
    "Сплиты train/val/test = 70/10/20 совпадают с `src/splits.py` (seed=42). Обучение только на train, "
    "val — для порогов каскада, test — итоговые метрики.",
    "!pip -q install transformers==4.46.3 datasets accelerate evaluate",
    "import pandas as pd, numpy as np, torch, json, time, os, shutil\n"
    "from datasets import Dataset\n"
    "from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer\n"
    "from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score, confusion_matrix\n"
    "print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')\n"
    "df = pd.read_csv('bert_data.csv.gz'); df.text = df.text.fillna('')\ndf.groupby(['split','label']).size()",
    "MODEL = 'distilbert-base-uncased'; MAXLEN = 256\n"
    "tok = AutoTokenizer.from_pretrained(MODEL)\n"
    "def ds(d): return Dataset.from_pandas(d[['text','label']].reset_index(drop=True)).map(lambda b: tok(b['text'], truncation=True, max_length=MAXLEN), batched=True)\n"
    "train_ds, val_ds, test_ds = (ds(df[df.split==s]) for s in ('train', 'val', 'test'))",
    "def compute(p):\n    logits, y = p; pr = torch.softmax(torch.tensor(logits), -1)[:,1].numpy(); yh = (pr>=.5).astype(int)\n"
    "    P,R,F,_ = precision_recall_fscore_support(y, yh, average='binary')\n"
    "    return {'accuracy': accuracy_score(y,yh), 'precision': P, 'recall': R, 'f1': F, 'roc_auc': roc_auc_score(y, pr),\n"
    "            'fpr': float(((yh==1)&(y==0)).sum()/max((y==0).sum(),1))}\n"
    "model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=2)\n"
    "args = TrainingArguments('out', per_device_train_batch_size=32, per_device_eval_batch_size=64, num_train_epochs=2,\n"
    "    learning_rate=3e-5, weight_decay=0.01, warmup_ratio=0.06, fp16=torch.cuda.is_available(), eval_strategy='epoch',\n"
    "    save_strategy='no', logging_steps=50, report_to=[])\n"
    "trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds, tokenizer=tok, compute_metrics=compute)\n"
    "t=time.time(); trainer.train(); print('train min', (time.time()-t)/60)",
    "res = {}; preds = []\n"
    "for name, d in [('val', val_ds), ('test', test_ds)]:\n"
    "    t=time.time(); out = trainer.predict(d); lat = (time.time()-t)/len(d)*1000\n"
    "    pr = torch.softmax(torch.tensor(out.predictions), -1)[:,1].numpy()\n"
    "    preds.append(pd.DataFrame({'id': df[df.split==name].id.values, 'split': name, 'p_bert': pr}))\n"
    "    res[name] = {**out.metrics, 'latency_ms_gpu': lat}\n"
    "    print(name, confusion_matrix(out.label_ids, (pr>=.5).astype(int)).tolist())\n"
    "res",
    "os.makedirs('pack/distilbert-phish', exist_ok=True)\n"
    "trainer.model.half().save_pretrained('pack/distilbert-phish'); tok.save_pretrained('pack/distilbert-phish')\n"
    "pd.concat(preds).to_csv('pack/bert_preds.csv', index=False)\n"
    "json.dump(res, open('pack/bert_metrics.json','w'), indent=2, default=float)\n"
    "shutil.make_archive('distilbert_phish', 'zip', 'pack')\n"
    "print(os.path.getsize('distilbert_phish.zip')/1e6, 'MB')\n"
    "from google.colab import files; files.download('distilbert_phish.zip')",
    "md:## (опционально) Временной сдвиг: обучение на 2002–2007 → тест на 2015–2025\n"
    "Результат уже в `reports/bert_metrics.json` (F1 0.934); ячейка для воспроизведения.",
    "old, new = ds(df[df.era=='old']), ds(df[df.era=='new'])\n"
    "m2 = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=2)\n"
    "t2 = Trainer(model=m2, args=args, train_dataset=old, eval_dataset=new, tokenizer=tok, compute_metrics=compute)\n"
    "t2.train(); t2.evaluate()",
])

nbf.write(eda, HERE / "01_eda.ipynb")
nbf.write(bert, HERE / "04_bert_colab.ipynb")
print("ok")
