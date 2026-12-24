// Checks LLM Sans in headless Chrome, WebKit and Firefox (Safari's engine, though not Apple's own text shaper).
// Usage (from the repo root): python3 -m http.server 8000 & node tools/check_font.cjs
const { chromium, firefox, webkit } = require('playwright');
const page = `<style>
  @font-face { font-family: L; src: url(/font/LLMSans.ttf) }
  * { font: 24px L; caret-color: transparent; outline: 0; border: 0; margin: 0; padding: 0 }
  input, textarea, div { display: block; width: 1250px; height: 40px; white-space: pre; font-variation-settings: 'WRDS' 5 }
</style><input><textarea></textarea><div contenteditable></div><span></span>`;

async function check(name, browser) {
  let bad = 0;
  const say = (ok, what) => (console.log(ok ? 'ok ' : 'BAD', name, what), (bad += !ok));
  const p = await browser.newPage({ viewport: { width: 1300, height: 400 } });
  await p.route('**/x.html', (r) => r.fulfill({ contentType: 'text/html', body: page }));
  const clip = { x: 0, y: 0, width: 1300, height: 130 };
  const restyle = async (property, value) => {
    await p.evaluate(
      ([k, v]) => document.querySelectorAll('input,textarea,div').forEach((e) => e.style.setProperty(k, v)),
      [property, value],
    );
    await p.waitForTimeout(60);
  };

  // Type by hand, then compare what is drawn with the same text drawn fresh. Chrome reshapes only what changed while
  // you type, which once made the font forget everything before that.
  for (const sel of ['input', 'textarea', 'div'])
    for (const text of [
      'The cat',
      'Hello, how are y',
      'Hello, how are you',
      'I want to pl',
      'Wait... the cat saw a ',
    ]) {
      await p.goto('http://localhost:8000/x.html');
      await p.evaluate(() => document.fonts.load('24px L'));
      await p.click(sel);
      for (const c of text) {
        await p.keyboard.type(c);
        await p.waitForTimeout(25);
      }
      const typed = await p.screenshot({ clip });
      await restyle('font-size', '25px');
      await restyle('font-size', '24px');
      say(typed.equals(await p.screenshot({ clip })), `typed in ${sel}: ${text}`);
    }

  // Every step of the axis must add something to the picture.
  const seen = [];
  for (let n = 0; n <= 12; n++) {
    await restyle('font-variation-settings', `'WRDS' ${n}`);
    seen.push((await p.screenshot({ clip })).toString('base64'));
  }
  say(new Set(seen).size === 13, `axis has ${new Set(seen).size} different steps of 13`);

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
  for (const text of ['The dog', 'Hello, how are y'])
    say(Math.abs((await width(text)) - (await width(text, true))) < 0.1, `the ghost has no width: ${text}`);

  // <llm-sans> on somebody else's page, with styles of its own, added late and emptied by a script.
  const theirs = `<!doctype html><style>.theirs { font: 700 15px/normal Arial; padding: 6px 12px; border: 3px solid; }</style>
    <script type="module" src="http://localhost:8000/font/llm-sans.js"></script><main style="width: 260px"></main>`;
  await p.route('**/theirs.html', (r) => r.fulfill({ contentType: 'text/html', body: theirs }));
  await p.goto('http://localhost:8000/theirs.html');
  await p.evaluate(() => {
    document.querySelector('main').innerHTML = '<llm-sans><textarea class="theirs"></textarea></llm-sans>';
  });
  await p.waitForFunction(() => document.fonts.check("20px 'LLM Sans'") && document.querySelector('.guess'));
  await p.fill('textarea', 'I would like to know how you are doing today, and what happened to the');
  await p.waitForTimeout(300);
  const [value, tail] = await p.evaluate(() => [
    document.querySelector('textarea').value,
    document.querySelector('.guess').textContent,
  ]);
  say(value.endsWith('happened to the') && value.endsWith(tail) && tail, `<llm-sans> follows the text: ${tail}`);
  if (process.env.SHOT)
    await p.screenshot({ path: `${process.env.SHOT}_${name}.png`, clip: { x: 0, y: 0, width: 300, height: 170 } });
  const guess = (css) =>
    p.evaluate((c) => {
      document.querySelector('llm-sans').style.cssText = c;
      return getComputedStyle(document.querySelector('.guess')).fontVariationSettings.match(/"wght" (\d+)/)[1];
    }, css);
  const weights = [
    await guess('--wght: 700'),
    await guess('--wght: 700; --guess-wght: 200'),
    await guess('--guess-wght: 200'),
  ];
  say(weights.join() === '700,200,200', `the guess matches until told otherwise: ${weights}`);
  await p.evaluate(() => (document.querySelector('textarea').value = ''));
  await p.waitForTimeout(300);
  say(
    (await p.evaluate(() => document.querySelector('.guess').textContent)) === '',
    '<llm-sans> notices a script emptying it',
  );

  // Draws text, and the same text with the expected ghost typed into it, and compares pixels.
  await p.goto('http://localhost:8000/font/');
  await p.waitForTimeout(500);
  const { same, of, wrong } = await p.evaluate(() => selfTest());
  say(same === of, `selfTest ${same} of ${of} ${wrong.slice(0, 5).join(' / ')}`);
  await browser.close();
  return bad;
}

(async () => {
  const bad =
    (await check('chrome', await chromium.launch({ channel: 'chrome' }))) +
    (await check('webkit', await webkit.launch())) +
    (await check('firefox', await firefox.launch()));
  console.log(bad, 'wrong');
  process.exitCode = bad ? 1 : 0;
})();
