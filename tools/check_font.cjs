// Types into the font by hand in headless Chrome, then compares what is drawn with the same text drawn fresh. Chrome
// reshapes only what changed while you type, which once made the font forget everything before the dots.
// Usage (from the repo root): python3 -m http.server 8000 & node tools/check_font.cjs
const { chromium } = require('playwright');
(async () => {
  const b = await chromium.launch({ channel: 'chrome' });
  const p = await b.newPage({ viewport: { width: 1300, height: 400 } });
  await p.route('**/x.html', (r) =>
    r.fulfill({
      contentType: 'text/html',
      body: `<style>@font-face{font-family:L;src:url(/font/LLMSans.ttf)}*{font:24px L;caret-color:transparent;outline:0;border:0;margin:0;padding:0}input,textarea,div{display:block;width:1250px;height:40px;white-space:pre}</style><input><textarea></textarea><div contenteditable></div>`,
    }),
  );
  let bad = 0;
  for (const sel of ['input', 'textarea', 'div'])
    for (const t of ['The cat saw ....', 'Wait... the cat saw . . .', 'I want to ..... and then ....']) {
      await p.goto('http://localhost:8000/x.html');
      await p.evaluate(() => document.fonts.load('24px L'));
      await p.click(sel);
      for (const c of t) {
        await p.keyboard.type(c);
        await p.waitForTimeout(25);
      }
      const clip = { x: 0, y: 0, width: 1300, height: 130 };
      const a = await p.screenshot({ clip });
      await p.evaluate(() => {
        document.body.style.fontSize = '1px';
        for (const e of document.querySelectorAll('input,textarea,div')) {
          e.style.fontSize = '25px';
          e.offsetWidth;
        }
      });
      await p.waitForTimeout(60);
      await p.evaluate(() => {
        for (const e of document.querySelectorAll('input,textarea,div')) {
          e.style.fontSize = '24px';
        }
      });
      await p.waitForTimeout(60);
      const z = await p.screenshot({ clip });
      const ok = a.equals(z);
      if (!ok) bad++;
      console.log(ok ? 'ok ' : 'BAD', sel, t);
    }
  console.log(bad, 'wrong');
  await b.close();
  process.exitCode = bad ? 1 : 0;
})();
