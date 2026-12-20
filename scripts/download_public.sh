#!/usr/bin/env bash
# Download the small public raw inputs (about 1.1 GB in total) into $CZECH_CORPUS_DATA/raw
# (default: ./data/raw, where ./data may be a symlink to large storage).
# BUT-LCC, psp.cz and semANT are accessed selectively by their adapters instead.
set -euo pipefail
cd "$(dirname "$0")/.."
RAW="${CZECH_CORPUS_DATA:-data}/raw"
mkdir -p "$RAW/wikipedia" "$RAW/wikisource" "$RAW/ud"

# Czech Wikipedia snapshot 2023-11-01 (CC BY-SA 4.0), 4 parquet files, ~1 GB
for i in 0 1 2 3; do
  f="$RAW/wikipedia/train-0000$i-of-00004.parquet"
  [ -s "$f" ] || curl -fsSL -o "$f" \
    "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.cs/train-0000$i-of-00004.parquet"
done

# Czech Wikisource dump, ~90 MB. "latest" changes over time: record the date you used.
f="$RAW/wikisource/cswikisource-latest-pages-articles.xml.bz2"
if [ ! -s "$f" ]; then
  curl -fsSL -o "$f" https://dumps.wikimedia.org/cswikisource/latest/cswikisource-latest-pages-articles.xml.bz2
  date -u +%F > "$RAW/wikisource/DOWNLOADED_ON"
fi

# Universal Dependencies Czech treebanks (manually annotated)
for tb in PDT CAC FicTree CLTT PUD; do
  d="$RAW/ud/UD_Czech-$tb"
  [ -d "$d" ] || git clone -q --depth 1 "https://github.com/UniversalDependencies/UD_Czech-$tb" "$d"
  git -C "$d" rev-parse HEAD > "$d/COMMIT"
done
# WMT19/20 news test sets (document-level cs-en / cs-de), ~9 MB
mkdir -p "$RAW/wmt"
for y in 19 20; do
  f="$RAW/wmt/wmt$y-test.tgz"
  [ -s "$f" ] || curl -fsSL -o "$f" "https://data.statmt.org/wmt$y/translation-task/test.tgz"
done
echo "done: $RAW"
