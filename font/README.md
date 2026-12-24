# LLM Sans: how it's built

[`index.html`](index.html) explains how the font works, and [`specimen/`](specimen/index.html) shows it off. This is how to rebuild or change it.

```
pip install fonttools brotli uharfbuzz numpy numba 'shapely>=2.1' pyarrow
tools/build_font.sh            # from the repo root; needs g++, curl, gzip and awk
```

The first run downloads 4.5 GB into `build/font/` (ignored by git) and needs about 8 GB of disk and 8 GB of memory.
After the downloads it takes about 8 minutes on two cores. Later runs reuse what's there and take about 4 minutes. Delete a file
in `build/font/` to redo that step.

## The steps

| step | script | makes |
|---|---|---|
| 1. Get text | [`tools/get_corpus.py`](../tools/get_corpus.py) | `corpus.txt` to learn from, `test.txt` to test on, `blocked.txt` |
| 2. Count it | [`tools/count_words.cpp`](../tools/count_words.cpp) | `counts/vocab.tsv` and `counts/1.bin` to `4.bin`: what follows every 1 to 4 words |
| 3. Make the font | [`tools/make_font.py`](../tools/make_font.py), with letters from [`tools/letters.py`](../tools/letters.py) | `font/LLMSans.ttf`, `.woff2`, `test.json`, and `LLMSansLetters.woff2`: the letters without the model |
| 4. Check browsers | [`tools/check_font.cjs`](../tools/check_font.cjs) | nothing; prints what's wrong |

Step 3 also checks itself. It runs 423 bits of text through HarfBuzz at ten settings of the sliders and stops with an error if
the font puts any letter somewhere a plain Python copy of the model wouldn't.

## The sliders

| | what you type | the guess, on top of that |
|---|---|---|
| weight | `wght` 100 to 1000 | `GWGT` -300 to 600 |
| width | `wdth` 25 to 151 | `GWDT` -75 to 51 |
| slant | `slnt` 0 to -12 | `GSLN` 12 to -12 |
| serif | `SERF` 0 to 100 | `GSRF` -100 to 100 |
| ink | | `GINK` 0 to 100, normally 50 |
| words ahead | | `WRDS` 0 to 12, normally 1 |

At 0 the guess matches what you type. Its sliders stop where yours do: upright text can't have a guess that leans backwards. On a web page, [`llm-sans.css`](llm-sans.css) turns them all into CSS variables
(`--wght`, `--GWGT`...).

## On a web page

```html
<script type="module" src="https://kealjones.com/gradient-decent/font/llm-sans.js"></script>

<llm-sans style="--WRDS: 6; --SERF: 100"><textarea></textarea></llm-sans>
```

[`llm-sans.js`](llm-sans.js) loads the stylesheet and the font, and keeps the guess at the end of a text box that wraps. The guess matches
what you type until you give it a look of its own with `--guess-wght`, `--guess-wdth`, `--guess-slnt` and `--guess-SERF`. Those
take the same numbers as yours and don't add to them, unlike the font's own `G` sliders above. Style
`<llm-sans>` like any element (background, colour, font size). The box grows with its text; to make it scroll instead, give
`<llm-sans>` a `max-height` and `overflow-y: auto`. To host it yourself, copy `llm-sans.js`, `llm-sans.css` and the three font
files into one folder. Both pages here use the same script.

## How the letters are made

Roboto Flex and Roboto Serif are separate fonts, and nothing says which point on one belongs with which point on the other. For
every letter `letters.py`:

1. traces the edge in both fonts as closely spaced points, at every mix of thin/regular/black and narrow/normal/wide
2. pairs the points up, at the lowest total difference in place and direction. Serifs are made to grow out of one exact corner
3. stores where every point is at each of those, so the font can slide between them

`K` and `k` get their serif arm extended to the stem first, because Roboto Serif leaves a gap there. `Q`, `$` and `g` are built too
differently to slide, so the font swaps them when the slider passes halfway. To add another one to that list: `REDRAWN`.

The guess is drawn twice over. Browsers that know COLRv1 colour fonts (Chrome, Edge, Firefox) get the letter in the text's own
colour at 45%. The rest get a letter cut into fine lines, or a whole one when the ink is at 100. `see_through()` divides the letter into triangles that stretch along
with it, which keeps the lines even at every weight.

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
| the sliders | `AXES` in `make_font.py`, and the variables in `llm-sans.css` |
| how many rules | `RULES` in `make_font.py`. More is a bit better and a lot bigger: see below |
| the most words ahead | `MAX_WORDS` in `make_font.py`, and `max` on the sliders on both pages |
| how faint the ghosts are | `INK` in `letters.py`: at the bottom, middle and top of the slider. `PITCH` is how fine the lines are |
| the letters | `Letters` in `letters.py`. Each font needs a way to be drawn at three weights and three widths. Look closely at K, Q, g, e and & after |

After a rebuild, raise every `?v=` number in `index.html`, `specimen/index.html` and `llm-sans.css` or browsers will keep the old font, and update the numbers in the text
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
- **Run the model once, not once per word.** It used to be listed 13 times, and Chrome rechecked every copy each time a slider
  moved: 3 frames a second. Now one pass answers the questions left to right, each seeing the last answer.
- **Even so, every new slider position costs Chrome a fresh look at the whole model.** So the specimen draws its wiggling
  letters with `LLMSansLetters.woff2` and keeps the real font for the guesses.
- **Where strokes overlap, the crossing moves when the weight changes.** Follow it, or thin letters get ink blots at the joins
  (`settle()`).
- **Glyph names share one namespace with the vocabulary.** The words "question" and "ask" each broke the build.

## Where the text comes from

- [OpenSubtitles 2018](https://opus.nlpl.eu/OpenSubtitles-v2018.php), from [OPUS](https://opus.nlpl.eu/): a tenth of the English
  subtitles. The subtitles belong to their authors; the font holds only counts-based "after these words, this word" rules.
- [SODA](https://huggingface.co/datasets/allenai/soda), CC BY 4.0: about 1.2 million chats written by a language model.
- [OpenAssistant](https://huggingface.co/datasets/OpenAssistant/oasst2), Apache 2.0: only for testing.
- [LDNOOBW](https://github.com/LDNOOBW/List-of-Dirty-Naughty-Obscene-and-Otherwise-Bad-Words), CC BY 4.0: words to leave out.
- [Roboto Flex](https://github.com/TypeNetwork/Roboto-Flex) and [Roboto Serif](https://github.com/googlefonts/RobotoSerif), Open
  Font License: the letters.
