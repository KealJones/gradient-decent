// Checks LLM Sans in headless Chrome and WebKit (Safari's engine, though not Apple's own text shaper).
// Usage (from the repo root): python3 -m http.server 8000 & node tools/check_font.cjs
const { chromium, webkit } = require('playwright');
const page = `<style>
  @font-face { font-family: L; src: url(/font/LLMSans.ttf) }
  * { font: 24px L; caret-color: transparent; outline: 0; border: 0; margin: 0; padding: 0 }
  input, textarea, div { display: block; width: 1250px; height: 40px; white-space: pre }
</style><input><textarea></textarea><div contenteditable></div><span></span>`;

async function check(name, browser) {
  let bad = 0;
  const say = (ok, what) => (console.log(ok ? 'ok ' : 'BAD', name, what), (bad += !ok));
  const p = await browser.newPage({ viewport: { width: 1300, height: 400 } });
  await p.route('**/x.html', (r) => r.fulfill({ contentType: 'text/html', body: page }));

  // Type by hand, then compare what is drawn with the same text drawn fresh. Chrome reshapes only what changed while
  // you type, which once made the font forget everything before the dots.
  for (const sel of ['input', 'textarea', 'div'])
    for (const text of ['The cat', 'The cat saw ....', 'Wait... the cat saw . . .', 'I want to ..... and then ....']) {
      await p.goto('http://localhost:8000/x.html');
      await p.evaluate(() => document.fonts.load('24px L'));
      await p.click(sel);
      for (const c of text) {
        await p.keyboard.type(c);
        await p.waitForTimeout(25);
      }
      const clip = { x: 0, y: 0, width: 1300, height: 130 };
      const typed = await p.screenshot({ clip });
      for (const size of ['25px', '24px']) {
        await p.evaluate(
          (s) => document.querySelectorAll('input,textarea,div').forEach((e) => (e.style.fontSize = s)),
          size,
        );
        await p.waitForTimeout(60);
      }
      say(typed.equals(await p.screenshot({ clip })), `typed in ${sel}: ${text}`);
    }

  // The ghost must not move the cursor.
  const width = (text, off) =>
    p.evaluate(
      ([t, o]) => {
        const s = document.querySelector('span');
        s.style.cssText = `position:absolute;white-space:pre;font-variant-ligatures:${o ? 'no-contextual' : 'normal'}`;
        s.textContent = t;
        return s.getBoundingClientRect().width;
      },
      [text, off],
    );
  say((await width('The dog')) === (await width('The dog', true)), 'the ghost has no width');

  // Draws dots and the words they should become, and compares pixels. Safari once piled the words on top of each other.
  await p.goto('http://localhost:8000/font/');
  await p.waitForTimeout(500);
  const { same, of } = await p.evaluate(() => selfTest());
  say(same === of, `selfTest ${same} of ${of}`);
  await browser.close();
  return bad;
}

(async () => {
  const bad =
    (await check('chrome', await chromium.launch({ channel: 'chrome' }))) +
    (await check('webkit', await webkit.launch()));
  console.log(bad, 'wrong');
  process.exitCode = bad ? 1 : 0;
})();
