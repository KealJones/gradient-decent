// LLM Sans in any text box, on any page:
//
//   <script type="module" src="https://kealjones.com/gradient-decent/font/llm-sans.js"></script>
//   <llm-sans><textarea></textarea></llm-sans>
//
// The text box stays an ordinary one, with only what was typed in it. Style <llm-sans> like any element. The font's sliders are
// CSS variables, listed in llm-sans.css: <llm-sans style="--WRDS: 5; --SERF: 100">. After changing the look from a script, call
// its place(). Changes to the text or the width are noticed without that.
//
// The font guesses at the end of every line it is given, and a wrapped box is many lines. So the box itself has WRDS at 0, and
// the end of the text is drawn once more as a single line with WRDS turned up, placed so both end at the same spot, and cropped
// so only the guess shows. This script never knows what the guess says.
let styled = Promise.resolve();
if (!document.querySelector('link[href*="llm-sans.css"]')) {
  const link = document.createElement('link');
  link.rel = 'stylesheet';
  link.href = new URL('llm-sans.css', import.meta.url);
  styled = new Promise((done) => (link.onload = done));
  document.head.append(link);
}

class LLMSans extends HTMLElement {
  #box;
  #copy;
  #guess;
  #frame;

  connectedCallback() {
    this.#box ??= this.querySelector('textarea');
    if (!this.#box) return;
    if (!this.#copy) {
      this.#box.classList.add('llm');
      [this.#copy, this.#guess] = ['copy', 'guess'].map((name) => {
        const div = document.createElement('div');
        div.className = `llm ${name}`;
        div.ariaHidden = 'true';
        return this.appendChild(div);
      });
    }
    // Scripts that empty a box after sending, form resets and frameworks don't say so. Looking once a frame catches them all.
    let text, width;
    const look = () => {
      if (text !== this.#box.value || width !== this.clientWidth) {
        this.place();
        text = this.#box.value;
        width = this.clientWidth;
      }
      this.#frame = requestAnimationFrame(look);
    };
    styled.then(() => {
      if (!this.isConnected) return;
      cancelAnimationFrame(this.#frame);
      look();
      document.fonts.load("20px 'LLM Sans'").then(() => this.place());
    });
  }

  disconnectedCallback() {
    cancelAnimationFrame(this.#frame);
  }

  place() {
    const [box, copy, guess] = [this.#box, this.#copy, this.#guess];
    if (!box) return;
    const text = box.value;
    const style = getComputedStyle(box);
    const size = parseFloat(style.fontSize);
    const line = parseFloat(style.lineHeight) || 1.2 * size; // it can be "normal"
    // The page may style its text boxes, so take over what decides where lines break.
    for (const e of [copy, guess]) Object.assign(e.style, { fontSize: style.fontSize, lineHeight: `${line}px` });
    copy.style.padding = style.padding;
    copy.style.borderWidth = style.borderWidth;
    // The copy wraps exactly like the box, so an empty mark at its end is where the text ends.
    const mark = document.createElement('span');
    mark.textContent = '\u200b';
    copy.replaceChildren(text, mark);
    box.style.height = `${copy.offsetHeight + line}px`; // always a spare line at the bottom

    // The last few words are all the model looks at. Start at a word so it never sees half of one.
    guess.textContent = text.match(/(?:\S+[^\S\n]+){0,8}\S*$/)[0];
    const width = guess.getBoundingClientRect().width - parseFloat(getComputedStyle(guess).paddingRight);
    const start = copy.getBoundingClientRect();
    const end = mark.getBoundingClientRect();
    let x = end.left - start.left;
    let y = end.top + end.height / 2 - start.top - line / 2;
    // Near the right edge the next word would wrap, so the guess does too. The rest of a half-typed word stays put.
    const margin = parseFloat(style.paddingLeft) + parseFloat(style.borderLeftWidth);
    if (copy.offsetWidth - margin - x < 4 * size && !/[a-z]$/i.test(text)) {
      x = margin;
      y += line;
    }
    guess.style.transform = `translate(${x - width}px, ${y}px)`;
    guess.style.clipPath = `inset(-1em -200em -1em ${width}px)`;
  }
}
customElements.define('llm-sans', LLMSans);
