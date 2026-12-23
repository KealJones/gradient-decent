#!/bin/sh
# Builds LLM Sans from nothing: downloads the text, counts it, and makes the font. Run it from the repo root.
# Usage: tools/build_font.sh [folder for the big files, default build/font]
# Steps whose output is already there are skipped, so delete a file to redo that step. See font/README.md.
set -e
D=${1:-build/font}
mkdir -p "$D/counts"
[ -s "$D/corpus.txt" ] && [ -s "$D/test.txt" ] || python3 tools/get_corpus.py "$D"
if [ ! -s "$D/counts/4.bin" ]; then
  g++ -std=c++20 -O3 -march=native -o "$D/count_words" tools/count_words.cpp
  "$D/count_words" "$D/corpus.txt" "$D/blocked.txt" 4000 "$D/counts"
fi
[ -s "$D/Inter.ttf" ] || curl -fL -o "$D/Inter.ttf" \
  'https://raw.githubusercontent.com/google/fonts/main/ofl/inter/Inter%5Bopsz%2Cwght%5D.ttf'
python3 tools/make_font.py "$D/counts" "$D/Inter.ttf" "$D/test.txt" font
