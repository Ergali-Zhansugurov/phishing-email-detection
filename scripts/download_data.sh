#!/usr/bin/env bash
# Скачивание всех открытых корпусов в data/raw (≈250 МБ). Запуск из корня проекта: bash scripts/download_data.sh
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw/{nazario,spamassassin,apache,tranco}

echo "== Nazario phishing corpus (CC-BY-4.0)"
for f in phishing0.mbox phishing1.mbox phishing2.mbox phishing3.mbox 20051114.mbox \
         phishing-2015 phishing-2016 phishing-2017 phishing-2018 phishing-2019 phishing-2020 \
         phishing-2021 phishing-2022 phishing-2023 phishing-2024 phishing-2025; do
  [ -s "data/raw/nazario/$f" ] || curl -sfL -o "data/raw/nazario/$f" "https://monkey.org/~jose/phishing/$f"
done

echo "== SpamAssassin public corpus (ham)"
for f in 20030228_easy_ham.tar.bz2 20030228_easy_ham_2.tar.bz2 20030228_hard_ham.tar.bz2; do
  [ -s "data/raw/spamassassin/$f" ] || curl -sfL -o "data/raw/spamassassin/$f" "https://spamassassin.apache.org/old/publiccorpus/$f"
  tar xjf "data/raw/spamassassin/$f" -C data/raw/spamassassin
done

echo "== Apache public mailing lists (modern legitimate mail, 2015-2025)"
lists="users:openoffice.apache.org user:spark.apache.org users:kafka.apache.org users:tomcat.apache.org user:flink.apache.org announce:apache.org users:httpd.apache.org general:incubator.apache.org dev:community.apache.org user:cassandra.apache.org users:netbeans.apache.org users:groovy.apache.org"
months="2015-05 2017-02 2018-10 2019-06 2020-11 2021-04 2022-09 2023-03 2024-07 2025-01"
for l in $lists; do
  n=${l%%:*}; d=${l#*:}
  for m in $months; do
    f="${n}_${d%%.*}_$m.mbox"; [ "$d" = apache.org ] && f="announce_$m.mbox"
    [ -s "data/raw/apache/$f" ] || curl -sfL -m 300 -o "data/raw/apache/$f" \
      "https://lists.apache.org/api/mbox.lua?list=$n&domain=$d&d=$m" || echo "skip $f"
  done
done

echo "== Tranco top-1m (справочно, для списка популярных доменов)"
[ -s data/raw/tranco/top-1m.csv ] || { curl -sfL -o data/raw/tranco/top-1m.csv.zip https://tranco-list.eu/top-1m.csv.zip && unzip -o -q data/raw/tranco/top-1m.csv.zip -d data/raw/tranco; }
echo done
