"""Downloads the text LLM Sans learns from and turns it into one file for count_words.cpp.

Usage: python3 tools/get_corpus.py build/font
Needs: pip install pyarrow, gzip and awk. Downloads 4.5 GB. Writes to the folder you name:
  corpus.txt   film and TV subtitles (OpenSubtitles 2018, from OPUS) and chats (SODA, CC BY 4.0)
  test.txt     things people really typed to a chatbot (OpenAssistant, Apache 2.0). Never learned from, only tested on.
  blocked.txt  words the font won't say
"""

import gzip
import json
import re
import subprocess
import sys
from pathlib import Path

import pyarrow.parquet as pq

HF = 'https://huggingface.co/datasets'
FILES = {
    'subs.gz': 'https://object.pouta.csc.fi/OPUS-OpenSubtitles/v2018/mono/en.txt.gz',
    'soda.parquet': f'{HF}/allenai/soda/resolve/main/train.parquet',
    'typed.gz': f'{HF}/OpenAssistant/oasst2/resolve/main/2023-11-05_oasst2_ready.messages.jsonl.gz',
    'rude.txt': 'https://raw.githubusercontent.com/LDNOOBW/'
    'List-of-Dirty-Naughty-Obscene-and-Otherwise-Bad-Words/master/en',
}
KEEP = 10  # keep one in this many blocks of 5,000 subtitle lines, so it covers films from every year
# Films talk about this constantly. A font suggesting it out of nowhere is not funny.
GRIM = 'kill kills killed killing killer die dies died dying dead death murder murdered murderer suicide shoot shot gun guns'
# Credits, songs and shouting.
SKIP = re.compile(r'subtitle|caption|sync|www|\.com|\.org|translat|\u266a|#', re.I)

folder = Path(sys.argv[1])
folder.mkdir(parents=True, exist_ok=True)
for name, url in FILES.items():
    if not (folder / name).exists():
        print('downloading', name)
        subprocess.run(['curl', '-fL', '--retry', '5', '-o', folder / f'{name}.part', url], check=True)
        (folder / f'{name}.part').rename(folder / name)

(folder / 'blocked.txt').write_text((folder / 'rude.txt').read_text() + '\n' + '\n'.join(GRIM.split()) + '\n')

with open(folder / 'test.txt', 'w') as f:
    for line in gzip.open(folder / 'typed.gz', 'rt'):
        message = json.loads(line)
        if message['lang'] == 'en' and message['role'] == 'prompter':
            lines = message['text'].replace('\u2019', "'").splitlines()
            f.writelines(x.strip() + '\n' for x in lines if x.strip())

with open(folder / 'corpus.txt', 'w') as f:
    command = f"gzip -dc '{folder}/subs.gz' | awk 'int(NR / 5000) % {KEEP} == 0'"
    with subprocess.Popen(command, shell=True, stdout=subprocess.PIPE, encoding='utf-8', errors='replace') as subs:
        for line in subs.stdout:
            if not SKIP.search(line) and not line.isupper():
                f.write(line.replace('\u2019', "'"))
    for batch in pq.ParquetFile(folder / 'soda.parquet').iter_batches(columns=['dialogue']):
        for dialogue in batch.column(0).to_pylist():
            f.write('\n'.join(dialogue).replace('\u2019', "'") + '\n')
