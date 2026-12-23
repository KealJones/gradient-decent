// Shows LLM Sans's guess only at the end of a text box that wraps. Use with llm-sans.css:
//   <div class="pad" style="--WRDS: 3"><textarea class="llm"></textarea></div>
//   const place = ghostText(pad, box); // call place() after changing the text, the size or a slider
//
// The font guesses at the end of every line it is given, and a wrapped box is many lines. So the box itself has WRDS at 0, and
// the end of the text is drawn once more as a single line with WRDS turned up, placed so both end at the same spot, and cropped
// so only the guess shows. This script never knows what the guess says.
export function ghostText(pad, box) {
  const [copy, guess] = ['copy', 'guess'].map((name) => {
    const div = document.createElement('div');
    div.className = `llm ${name}`;
    div.ariaHidden = 'true';
    return pad.appendChild(div);
  });
  const place = () => {
    const text = box.value;
    // The copy wraps exactly like the box, so an empty mark at its end is where the text ends.
    const mark = document.createElement('span');
    mark.textContent = '\u200b';
    copy.replaceChildren(text, mark);
    const style = getComputedStyle(box);
    const line = parseFloat(style.lineHeight);
    box.style.height = `${copy.offsetHeight + line}px`; // always a spare line at the bottom

    // The last few words are all the model looks at. Start at a word so it never sees half of one.
    guess.textContent = text.match(/(?:\S+[^\S\n]+){0,8}\S*$/)[0];
    const width = guess.getBoundingClientRect().width - parseFloat(getComputedStyle(guess).paddingRight);
    const edge = pad.getBoundingClientRect();
    const end = mark.getBoundingClientRect();
    let x = end.left - edge.left;
    let y = end.top + end.height / 2 - edge.top - line / 2;
    // Near the right edge the next word would wrap, so the guess does too. The rest of a half-typed word stays put.
    const margin = parseFloat(style.paddingLeft);
    const room = pad.clientWidth - margin - x;
    if (room < 4 * parseFloat(style.fontSize) && !/[a-z]$/i.test(text)) {
      x = margin;
      y += line;
    }
    guess.style.transform = `translate(${x - width}px, ${y}px)`;
    guess.style.clipPath = `inset(-1em -200em -1em ${width}px)`;
  };
  box.addEventListener('input', place);
  addEventListener('resize', place);
  return place;
}
