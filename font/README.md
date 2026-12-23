# LLM Sans: how it's built

[`index.html`](index.html) explains how the font works. This is how to rebuild or change it.

```
pip install fonttools brotli uharfbuzz numpy shapely pyarrow
tools/build_font.sh            # from the repo root; needs g++, curl, gzip and awk
```

The first run downloads 4.5 GB into `build/font/` (ignored by git) and needs about 8 GB of disk and 8 GB of memory.
After the downloads it takes about 8 minutes on two cores. Later runs reuse what's there and take about 2 minutes. Delete a file
in `build/font/` to redo that step.

## The steps

| step | script | makes |
|---|---|---|
| 1. Get text | [`tools/get_corpus.py`](../tools/get_corpus.py) | `corpus.txt` to learn from, `test.txt` to test on, `blocked.txt` |
| 2. Count it | [`tools/count_words.cpp`](../tools/count_words.cpp) | `counts/vocab.tsv` and `counts/1.bin` to `4.bin`: what follows every 1 to 4 words |
| 3. Make the font | [`tools/make_font.py`](../tools/make_font.py) | `font/LLMSans.ttf`, `.woff2` and `test.json` |
| 4. Check browsers | [`tools/check_font.cjs`](../tools/check_font.cjs) | nothing; prints what's wrong |

Step 3 also checks itself. It runs 423 bits of text through HarfBuzz at five settings of the axis and stops with an error if
the font draws anything a plain Python copy of the model wouldn't.

Step 4 needs `npm i playwright` with Chrome and WebKit, and the site running:

```
python3 -m http.server 8000 &
node tools/check_font.cjs
```

## Changing things

| to change | edit |
|---|---|
| what it learned from | the end of `get_corpus.py`. Any text works: `corpus.txt` is plain lines of English. Delete `counts/4.bin` after |
| words it won't say | `GRIM` in `get_corpus.py`. Delete `corpus.txt` and `counts/4.bin` after |
| how many words it knows | the `4000` in `build_font.sh`. The most is 4,091, since each has 12 bits. A font can hold 65,535 glyphs and this one uses about 38,000, several for each word |
| how many rules | `RULES` in `make_font.py`. More is a bit better and a lot bigger: see below |
| the most words ahead | `MAX_WORDS` in `make_font.py`, and `max` on the slider in `index.html` |
| how faint the ghosts are | `INK` in `make_font.py`: how much of each letter is left. `PITCH` is how fine the slivers are |
| the letters | the font file given to `make_font.py`. It has to be a variable TrueType font with `opsz` and `wght` axes, or edit the start of `build()` |

After a rebuild, raise every `?v=` number in `index.html` or browsers will keep the old font, and update the numbers in the text
(rules, file size, percentage right).

What more rules buy, measured on `test.txt` (next word or mark right the first time):

| rules | 60K | 110K | 200K | 300K | 500K | 1M |
|---|---|---|---|---|---|---|
| right | 14.2% | 14.6% | 15.0% | 15.2% | 15.5% | 15.9% |

The first version, 110K rules learned from children's stories, got 9.9% on the same text.

## Things that went wrong once

- **Safari makes any glyph whose text starts with a space exactly one space wide.** Never join a space to the word after it.
- **Chrome reshapes only the end of the line as you type.** The last lookup ties every glyph to the one before it so that
  Chrome starts over from the first word. It looks useless. It isn't.
- **Chrome's canvas gives a font one word at a time** unless `textRendering` is `optimizeLegibility`.
- **Every table offset is 16 bits.** Big lookups are split into pieces under 64 KB, wrapped as extension lookups. The list of
  lookups itself has to stay under about 6,000.
- **The model is stored once and pointed at 13 times.** fontTools can't do that, so `share()` edits the finished bytes. It
  needs a different placeholder in each spot, because fontTools merges identical ones.
- **Glyph names share one namespace with the vocabulary.** The words "question" and "ask" each broke the build.

## Where the text comes from

- [OpenSubtitles 2018](https://opus.nlpl.eu/OpenSubtitles-v2018.php), from [OPUS](https://opus.nlpl.eu/): a tenth of the English
  subtitles. The subtitles belong to their authors; the font holds only counts-based "after these words, this word" rules.
- [SODA](https://huggingface.co/datasets/allenai/soda), CC BY 4.0: about 1.2 million chats written by a language model.
- [OpenAssistant](https://huggingface.co/datasets/OpenAssistant/oasst2), Apache 2.0: only for testing.
- [LDNOOBW](https://github.com/LDNOOBW/List-of-Dirty-Naughty-Obscene-and-Otherwise-Bad-Words), CC BY 4.0: words to leave out.
- [Inter](https://github.com/rsms/inter), Open Font License: the letters.
