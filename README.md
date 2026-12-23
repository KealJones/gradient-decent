# Gradient Decent

Parts of the browser that were built for drawing and styling, used as accidental calculators to run small neural and
language models: the page layout engine, canvas blend modes, CSS colour maths and 3D transforms, the Web Audio graph,
an SVG filter and a font's contextual rules. No WebGPU, WebGL or WASM in the forward pass.

None of it is useful and all of it is slow. It's a goofy experiment: the point was to see whether each one could be
done at all, and then to check that it gets the right answer. Every page runs a real model, explains the trick step by
step, and is checked against a plain copy of the same model (most race a JavaScript one). The source of every page is commented, so you
can follow along in view-source.

The name is the joke. Gradient descent is how models get trained. Nothing on these pages trains anything (the few
models made for this were trained ahead of time, in a script, the normal way): they only run models, using actual
colours and gradients. So it's gradient, and it's decent.

Live at https://kealjones.com/gradient-decent/.

There are ten so far:

| | model | what it does |
|---|---|---|
| [`font/`](font/) | which word follows which, counted from 380 million words of subtitles and [SODA](https://huggingface.co/datasets/allenai/soda) chats, 300,000 rules | LLM Sans, a font you can install. As you type, it shows the words it expects next. |
| [`lorem/`](lorem/) | a 31K-weight attention model trained here on Cicero's *De Finibus* | You always pour lorem ipsum into a page layout; this page layout writes its own. Attention, rotary positions and a feed-forward layer as box sizes, typeset into a fake magazine. |
| [`layout/`](layout/) | the same model as `css/` | The same babble with no arithmetic written anywhere: every number is the size of a box, and page layout does the sums. |
| [`chat/`](chat/) | [raincandy-u/TinyChat-1776K](https://huggingface.co/raincandy-u/TinyChat-1776K) (Apache 2.0), 1.8M weights, 3 layers | Multi-turn chat at the level of a three-year-old. No world knowledge. |
| [`stories/`](stories/) | [hidude562/tiny-tiny-stories](https://huggingface.co/hidude562/tiny-tiny-stories) (MIT), 1M ternary weights, 5 layers | Wobbly children's stories from a prompt. |
| [`css/`](css/) | trained here on lowercase Tiny Shakespeare, 21K weights, one hidden layer | Shakespeare-shaped babble, one character at a time, with the whole forward pass in a stylesheet. |
| [`no-js/`](no-js/) | the same 21K-weight model as `css/` | The same babble from a page with no script at all: the clock, memory, sampling and text are CSS too. |
| [`cards/`](cards/) | the same model as `css/` | The same babble, with both matrix multiplies done by CSS transforms on a wall of tilting cards. |
| [`audio/`](audio/) | the same model as `css/`, shipped as a 5-second float WAV | The same babble, with the whole forward pass in one Web Audio render per character. You can play the weights and each character's render. |
| [`filter/`](filter/) | trained here on MNIST shrunk to 14×14, 10K weights, three layers | Reads a digit you draw, with the whole forward pass in one SVG `<filter>`. |

## The canvas ones

Every matrix multiply is done on a 2D canvas.

- **The weights are pictures.** One pixel per weight, red for positive and green for negative.
- **The multiply is a blend mode.** The input vector is a 2-pixel strip stretched over the weight picture with
  `multiply`.
- **The sum is a squash.** The product is halved in width over and over until each row is one pixel, then read
  back in a single `getImageData`.
- **The activation function is a gradient.** SiLU is a canvas linear gradient, rendered once and eyedropped.

The shared engine is two files: [`lib/blend.js`](lib/blend.js) (the canvas matrix multiply and the gradient) and
[`lib/llama.js`](lib/llama.js) (a small Llama-style forward pass built on it). [`lib/ui.js`](lib/ui.js) and
[`lib/page.css`](lib/page.css) hold the page pieces every project shares: the live tiles, the race, the weight
gallery and the explainer layout.

## The CSS one

[`css/`](css/) does the forward pass with no canvas and no script maths. Chrome stores a registered
`@property --h3 { syntax: '<color>' }` as unclamped floats, so `color(srgb -4.8 7.12 52.5)` is a three-lane vector
register. (Alpha clamps to 0 to 1, so it's no use as a lane.)

- **A 3×3 weight block is a relative colour.** `color(from var(--x5) srgb calc(r*a + g*b + b*c) …)`: a colour matrix.
- **The sum is a `color-mix()` tree.** Mixing averages, so the weights are pre-scaled by the number of leaves.
- **ReLU is `max(r, 0)`.** Both layers resolve in one style recalc, chained through the registered properties.
- **The embedding lookup is class names.** `.s3t12` sets the colours for "token 12 at position 3".

The script only puts the last 8 characters into class names, reads 13 computed colours back and samples. In
headless Chrome 153 it matches a plain JavaScript run of the same weights to about 0.005 (top character 40 of 40) at
about 40 ms per character, roughly 1,000 times slower than a plain JavaScript loop over the same weights (85 to 770
times in the page's scaling test with bigger random models). The stylesheet is 683 KB for 21K weights, which is the
catch: CSS is a terrible weight format. `window.selfTest()` runs the comparison.

Rebuild it with numpy only (about two minutes on a laptop CPU):

```
curl -L https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt -o shakespeare.txt
python3 tools/train_css.py shakespeare.txt 40000                 # writes model.json
python3 tools/compile_css.py model.json tools/css_template.html css/index.html
```

`tools/check_css.cjs` runs the self-test in headless Chrome against a local server.

## The one with no script

[`no-js/`](no-js/) is the css model with the remaining JavaScript replaced by CSS, so the page has no script tag
and still writes text by itself.

- **The clock is an animation** stepping a registered integer through 0, 1, 2, 3.
- **The memory is a latch** made of two 1 ms animations that are paused except on one clock phase each (the trick
  from Lyra Rebane's x86CSS). The last 8 characters, a random seed and the text so far live in it.
- **Sampling is Gumbel noise** made from the seed with `sin()`, `mod()` and `log()`, added to the logits.
- **Argmax is colour maths**, then `if(style(--w4: color(srgb 0 1 0)): …)` turns the winning colour into a number.
  Asking whether a colour equals an exact colour is the only way found to get a number back out of one.
- **The text** is a custom property that gets one more string each tick, shown with `content`.

In headless Chrome 153 on a CPU it wrote 0.8 characters a second, and at temperature 0 all 37 characters of a
45-second run matched a Python run of the same weights. `python3 tools/compile_nojs.py css/model.json
no-js/index.html` rebuilds it from [`tools/nojs_template.html`](tools/nojs_template.html).

## The transform one

[`cards/`](cards/) runs the same model (it reads `css/model.json`) with the matrix maths done by the transform
engine. A `transform` list is a product of 4×4 matrices, and the computed `transform` is that product multiplied
out to one `matrix3d()`.

- **A neuron is a transform list.** Every matrix has an input in its depth slot and two constants in its
  perspective row. Multiplying them down the list adds up input × weight in the two slots that tilt the element,
  so each card ends up tilted by two neurons. A layer-1 list is 74 matrices, a layer-2 list is 194.
- **The constants are differences of neighbouring weights**, worked out at build time, because an input gets
  multiplied by every constant after it. The bias is one more input fixed at 1.
- **The cards on the page are the calculation.** The script reads the result out of the same `transform` that
  tilts each card. The walls show the tilt scaled down (`scaleZ()` on the parent) so it stays on screen.
- **ReLU is not a transform.** A transform list is linear, so the script copies 192 numbers, as text, from the
  first wall's computed transforms into variables on the second, where each is used as `max(0, var(--h5))`.

So: transforms do every multiply, add and bias in both layers; class selectors do the embedding lookup; CSS
`max()` does the ReLU; JavaScript sets class names, copies the 192 numbers across, reads 19 matrices back and
samples. In headless Chrome 153 it matches a plain JavaScript run to about 0.0007 on logits from −270 to 13 (top
character 40 of 40; the limit is that Chrome prints a computed matrix with six significant digits) at about 40 ms
per character, around a thousand times slower than the JavaScript loop. The stylesheet is 812 KB: 10,790
`matrix3d()` functions for 21K weights. `window.selfTest()` runs the comparison.

```
python3 tools/compile_cards.py css/model.json tools/cards_template.html cards/index.html
```


## The audio one

[`audio/`](audio/) runs the `css/` model as a Web Audio graph in an `OfflineAudioContext`. One render per character,
with no script touching the numbers between the layers.

- **The weights are a sound file.** `audio/weights.wav` is mono, 8 kHz, 32-bit float, every weight divided by 16.
  `decodeAudioData` returns it bit for bit, as long as the decoding context runs at 8 kHz too.
- **A matrix multiply is a `ConvolverNode`.** Each neuron's weights are a 72-sample slot of the impulse response,
  written back to front. The dot product is the last sample of the slot; the rest is junk.
- **ReLU is a `WaveShaperNode`** with the three-point curve `[0, 0, 1]`, after `GainNode`s bring the signal inside
  the −1…1 the node clamps to.
- **A click track picks out the answers.** A `GainNode` whose gain is driven by a track that is 1 on every 72nd
  sample mutes the junk, and layer 2's impulse response is spaced the same 72 samples apart, so layer 1 feeds
  layer 2 directly and the 37 logits come out as the last 37 samples.

The script builds the graph, copies 8 embedding rows into the input buffer, reads 37 samples and samples a
character. In headless Chrome 153 it matches a plain JavaScript run to about 0.0002 on logits as large as 400 (top
character 40 of 40) at about 13 ms per character, a few hundred times slower than the plain loop.
`window.selfTest()` runs the comparison and the WAV check. Playback is there but nobody has heard it yet: the test
browser has no speakers.

Rebuild the sound file from the CSS page's model:

```
python3 tools/export_audio.py css/model.json audio/weights.wav audio/layout.json
```


## The filter one

[`filter/`](filter/) is a digit classifier, not a language model. Its forward pass is one SVG `<filter>` with
126 primitives, applied to a canvas with `ctx.filter = 'url(#net)'`.

- **A layer is `feConvolveMatrix`.** A kernel, a `bias`, and a result that is a colour, so it is clamped to 0..1.
  The clamp is the activation function.
- **Max pooling is `feMorphology`.** `dilate` with radius 1 is the largest value in each 3×3 window.
- **A hidden unit is a big kernel worked out at one pixel**, by giving the primitive a 1×1 output area. `feOffset`
  moves the pixel to where the next layer reads it, and `feTile` makes the 8 copies of the input.
- **The ten scores are ten pixels.** The script draws the 14×14 input, and reads those pixels back.

The network is 8 kernels of 5×5, a 3×3 max, 48 hidden units (6 per feature map) and 10 outputs: 10,154 weights.
Filter pictures are 8 bits per channel, `feConvolveMatrix` takes at most 256 kernel entries, and Chrome stores
kernels of 28 entries or more at 8 bits each. The network was trained with all of that in place, so the filter
loses almost nothing. On the 10,000 MNIST test digits, in headless Chrome 153 on a CPU:

| | of 10,000 |
|---|---|
| plain JavaScript, same weights | 9,824 (98.24%) |
| the filter | 9,822 (98.22%) |
| same answer from both | 9,996 |
| largest difference in a score (scores are 0 to 1) | 0.019 |

A JavaScript version that rounds each layer to 8 bits, as the filter has to, is never more than one 8-bit step
(0.0039) from the filter and gives the same answer on all 10,000. The filter takes about 7 ms a digit, about 40 times
slower than the plain JavaScript loop. `window.selfTest()` on the page runs the comparison on the first 1,000 test digits.
Filters ran in software here; a GPU path was not tested and could round differently.

Rebuild it (about 15 minutes on two CPU cores; the trainer downloads MNIST into the folder you name):

```
pip install torch numpy
python3 tools/train_filter.py mnist 12      # writes filter/model.json and filter/test.json
python3 tools/compile_filter.py filter/model.json tools/filter_template.html filter/index.html
```

`tools/check_filter.py` runs the self-test in headless Chrome against a local server.


## The layout one

[`layout/`](layout/) runs the css model with no `calc()` and no script arithmetic. Every number is a box's size.

- **Multiply is `aspect-ratio`.** A box whose height is an input and whose aspect ratio is a weight has to be
  input × weight wide.
- **Add is a flex row.** The boxes for one neuron sit side by side; the row's width is the sum. Terms that count
  against the neuron go in a second row.
- **Subtract and ReLU are leftover space.** The second row is placed inside the first one's width and a `flex: 1`
  box gets what is left, which can't be less than zero.
- **Argmax is a grid column.** 37 bars share one `max-content` column; a container query on the room beside each
  bar gives a dot a size only where that room is zero.
- **A `ResizeObserver` carries widths between stages** and reports which dot appeared. Its callbacks cascade inside
  one frame, so a character is finished when the browser has nothing left to resize.

- **The dice are floats.** Sampling adds Gumbel noise to every score. Each die is 256 floats stacked into a staircase
  that draws the Gumbel curve; a block is pushed down a random number of steps and layout squeezes it into the room
  beside the step it lands on. The die's width is a box whose `aspect-ratio` is the temperature, so the same pass
  scales the noise.

The script does none of the model's sums. It writes each weight into a box as text (a leading minus sign decides
which row), copies widths from one stage to the next, and asks for 37 random bytes per character. The 256 step
widths of the dice are a constant table in the page, `100 - 10 * (2 - ln(-ln((k + 0.5) / 256)))` percent. A plain
JavaScript copy of the model exists only as the checker in the race.

In headless Chrome 153 the dot landed on the same character as plain JavaScript 20 times out of 20 with scores
within 0.005, at about 0.7 seconds a character for 44,564 boxes: some 20,000 times slower than the JavaScript loop.
The page builds its boxes from `css/model.json` at load, so there is nothing to compile.

## The lorem one

[`lorem/`](lorem/) is the layout machine grown into a transformer, and the joke is the point: you always pour
lorem ipsum into a page layout, so this page layout writes its own. Lorem ipsum is a mangled passage of Cicero's
*De Finibus Bonorum et Malorum* (45 BC), so the model is trained on the five books of *De Finibus* (about 47,000
words, from the Latin Library): one attention layer with two heads, rotary positions, a 96-neuron feed-forward layer
and 320 word pieces, 31K weights in all. It trained in 70 seconds on two CPU cores (ahead of time, not on the page). On text it never saw it scores 3.62 nats
a piece, against 5.39 for a model that only knows how common each piece is.

On top of the moves from `layout/`:

- **Weights become heights.** Sums are columns: a box `n` wide with `aspect-ratio: 1 / w` is `n × w` tall. Both
  stretchy leftovers are kept, so a sum can come out negative.
- **Rotation is constants.** Rotary positions need cos and sin of an angle that depends only on the position, so
  they are box shapes set by a position class. The angles repeat every 64 positions, so a 16-slot ring never shifts.
- **Two live numbers multiply with `cqw`.** The box is one number wide and is a size container; inside it, a box is
  the other number in `cqw`, so its height is the product.
- **Division is `flex-grow`.** Attention shares are `relu(score) / (1 + total)`: each slot grows by its score next
  to a sink that grows by 1. The model was trained with that rule instead of the usual exponential, and without
  layer norms, so that it would fit.
- **Holding back copies.** The residual connections let later stages start on half-new inputs, so a few copies wait
  for the stage before to report. Each big stage is laid out once, and a piece is done when a frame passes with
  nothing resized.

In headless Chrome 153 the boxes picked the same piece as a plain JavaScript copy 24 times out of 24, with every
score within 0.012, at a bit over half a second a piece for 66,368 boxes: roughly 4,000 times slower than
JavaScript. It also runs in Safari on iOS. `tools/train_lorem.py` trains it and `tools/export_lorem.py` writes
`lorem/model.json`.

## The font one

[`font/`](font/) is LLM Sans: a language model stored in a font as contextual rules. As you type, it draws the words it
expects next, see-through, and finishes the one you are in the middle of. How many it shows is a slider in the font, next to
weight, width, slant and serif. The guess has its own set. [The specimen](font/specimen/index.html) shows them all. No WebAssembly, no script. It isn't a neural network. It looks at the last one to four words and says
what tended to come next. The name still holds up: *sans* means "without", so it's an LLM, sans the LLM.

- **Words become single glyphs.** The first and last letters are marked, then a ligature joins the letters of any of
  4,000 known words. The space is filed as a "ligature" so later rules can be told to look past it.
- **A guess is an invisible glyph that gets swapped.** The font adds a question glyph, and one of 300,000 contextual
  substitutions turns it into a word: after these words, this. A shaper goes left to right and lets each step see
  earlier swaps, so each guess knows about the ones before it.
- **Half-typed words are guessed first and checked after.** The question goes in front of the letters. If the answer
  starts with them, a ligature of answer and letters draws your part solid and the rest faint. If not, the letters alone
  become the commonest word that starts that way.
- **The model runs twice.** Once for the word being typed, and once for everything after it: going left to right, every
  answer is a word that answers the next question. Rules are indexed by the last word, so each step only tries a few.
- **The last rule turns words back into letters.** So only the letters change with the weight, width, slant and serif
  sliders. The serif one turns [Roboto Flex](https://github.com/TypeNetwork/Roboto-Flex) into
  [Roboto Serif](https://github.com/googlefonts/RobotoSerif), two fonts that were never drawn to do that:
  [`tools/letters.py`](tools/letters.py) traces every letter in both and works out which points go together.
- **The transparency is real where it can be.** Newer colour fonts can say "the text's colour, at 45%", in Chrome, Edge and
  Firefox. For Safari there's a second set of ghosts cut into fine lines that blur into grey.
- **Ghosts have no width**, so the cursor doesn't move. Each is attached to the end of the last one with mark positioning,
  the way accents stack.
- **The axis picks which rules run.** It has no outlines to blend; it uses feature variations to swap in a rule that adds
  more questions.
- **No glyph may start with a space.** Safari makes any glyph whose text starts with a space exactly one space wide. An
  early version joined each word to the space before it, and in Safari the words piled up on top of each other.
- **A last rule does nothing on purpose.** It ties every glyph to the one before it. While you type, Chrome reshapes only
  the end of the line, and without this rule the new letters can't see the words. `tools/check_font.cjs` tests it.

Run through HarfBuzz (the shaper Chrome uses) on 423 bits of text at ten slider settings, the font drew the same letters in the
same places as a plain Python copy of the model every time. `window.selfTest()` compares drawn pixels in the browser. It learned from 380 million words of film and TV subtitles and AI-written chats, and its guess was the right next word 15.3% of the time on things people
really typed to a chatbot, which it had never seen. It is all one feature,
`calt`, so `font-variant-ligatures: no-contextual` turns it into a plain font.

[llama.ttf](https://github.com/fuglede/llama.ttf) got a neural network into a font first, with a HarfBuzz WebAssembly
feature that is off by default. [Shellvetica](https://eieio.games/shellvetica/), a Unix shell in a font, is what set
this one off.

`tools/build_font.sh` rebuilds it from nothing. [`font/README.md`](font/README.md) says how, and how to change it.

The font is under the [Open Font License](font/OFL.txt), like the Roboto fonts it's drawn from.

## Run it

```
python3 -m http.server
```

Then open http://localhost:8000. Everything is tested in Chrome. The canvas pages need a float16 2D canvas, so a
recent Chrome or Edge; the no-script page needs CSS `if()`, so Chrome or Edge 137+; the lorem page also runs in
Safari on iOS. The rest haven't been tried outside Chrome.

`window.selfTest()` in the console on any page runs that page's check against a plain JavaScript (or numpy) copy of
the same model.

## How it did

Headless Chrome 153, CPU only, no GPU:

| check | chat | stories |
|---|---|---|
| greedy tokens matching the numpy reference | 14 of 14 | 60 of 60 |
| largest logit error | 0.07 on values up to 21 | 0.022 on values up to 14.5 |
| speed with the live tiles and clocks on | about 14 tokens/s | about 20 tokens/s |
| canvas multiplies per token | 22 | 36 |
| download | 5.9 MB | 743 KB |

The chat model's weights are full precision, so its pictures hold 8 bits of magnitude per weight with one scale per
row. Against the original float weights that costs a logit error of about 0.06 and no change in the greedy tokens.
The chat reference itself matches Hugging Face transformers to 0.00001.

A plain JavaScript loop does the same multiply about 25 times faster. The canvas is here because you can watch it.

The rotary positions are done by CSS transforms ([`lib/clocks.js`](lib/clocks.js)): each pair of numbers is a
zero-size element placed with `translate` inside an element with `rotate`, and `getBoundingClientRect()` reads the
answer. The elements are the dots on the clock faces next to the live tiles. Against `Math.cos`/`Math.sin` the
worst error is 0.0006% to 0.003% of the longest pair on a clock (it grows with how far the clocks sit from the corner
of the window), and it costs about 5 ms a token on chat and 7 ms on stories. `M.ropeEngine = 'js'` switches it off;
`window.rotaryTest()` and `window.rotaryCost()` measure it.

Still plain JavaScript: the norms, attention over the cache, the tokenizers and, on the stories
page, sampling. The chat page picks its token with layout: the candidates are boxes in a flex row whose widths are
their probabilities, and a hit test says which box a randomly placed needle is on ([`lib/pick.js`](lib/pick.js);
`window.samplingTest()` checks it against the JavaScript sampler). Not tried yet on the canvas pages: Safari,
phones, a machine with a real GPU.

## Formatting

The hand-written pages, `lib/` and the templates are formatted with Prettier (print width 120, single quotes); the
Python tools with `ruff format`. The four big generated pages (`css/`, `no-js/`, `cards/`, `filter/`) are built from
the templates in `tools/` and aren't formatted by hand, so edit the template and rebuild.

## Rebuilding the weights

The exporters in [`tools/`](tools/) turn a checkpoint into `model.json` (the pictures, the tokenizer and a
reference run):

```
pip install torch sentencepiece tokenizers safetensors pillow numpy
python3 tools/export_stories.py path/to/tiny-tiny-stories stories/model.json
python3 tools/export_chat.py path/to/TinyChat-1776K chat/model.json
```

Each first argument is a folder holding that model's files from its Hugging Face repo. Add `--check` to the chat
exporter (needs `transformers`) to compare the numpy reference with the real model.

The notes on everything else that was tried on the way (CSS `calc()`, CSS layout, a Web Audio convolver, a
flexbox softmax) are in [lm-experiments](https://github.com/KealJones/lm-experiments/tree/main/experiments/gradient-decent).
