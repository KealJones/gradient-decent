"""Counts words in a pile of children's stories and bakes the result into a font as ligature rules (font/).

Usage: python3 tools/make_font.py corpus.txt "Inter[opsz,wght].ttf" font
Needs: pip install fonttools brotli uharfbuzz. Writes <out>/LLMSans.ttf, .woff2 and test.json.

The model: look at the last 1 to 4 words, say the next one. The font: a dot after a space becomes the next word, and so
does every dot that follows it. One left-to-right pass of a contextual substitution does it, and the pass sees the words it has already
swapped in, so the font reads its own writing.
"""

import json
import re
import sys
from collections import Counter, defaultdict

from fontTools.subset import Subsetter
from fontTools.ttLib import TTFont, newTable
from fontTools.ttLib.tables import otTables as ot
from fontTools.ttLib.tables._g_l_y_f import Glyph, GlyphComponent
from fontTools.varLib.instancer import instantiateVariableFont

NAME = 'LLM Sans'
VOCAB = 4000  # words the font knows
RULES = 110_000  # substitution rules it may spend
MAX_CTX = 4  # most words a rule looks back at
# Dice. A font can't roll any, so each dot takes the next of these four fixed rolls, over and over.
ROLLS = [0.08, 0.62, 0.3, 0.85]
K = len(ROLLS)
ENDS = '.!?'
PUNCT = {'.': 'period', ',': 'comma', '!': 'exclam', '?': 'question'}
LETTERS = 'abcdefghijklmnopqrstuvwxyz'
LETTER = '<letter>'  # context token: a word the font doesn't know


# ---- The model ------------------------------------------------------------------------------------------------------


def tokenize(text):
    text = text.replace('\u2019', "'").replace('<|endoftext|>', ' ')
    return re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)*|[.,!?]", text)


def pick(counter, roll):
    """Keep the likeliest words that cover 60% of the counts, then let the fixed roll choose among them."""
    ranked = sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))
    total, kept, mass = sum(counter.values()), [], 0
    for word, n in ranked:
        kept.append((word, n * n))  # squared: a low temperature
        mass += n
        if mass >= 0.6 * total:
            break
    goal = roll * sum(n for _, n in kept)
    for word, n in kept:
        goal -= n
        if goal <= 0:
            return word
    return kept[-1][0]


class Model:
    def __init__(self, tokens):
        low = Counter(t.lower() for t in tokens)
        self.vocab = [w for w, _ in low.most_common() if w not in PUNCT][:VOCAB]
        self.known = set(self.vocab) | set(PUNCT)
        # Names and "I" keep their capital in the middle of a sentence.
        mid = Counter(b for a, b in zip(tokens, tokens[1:]) if a not in ENDS)
        self.proper = {w for w in self.vocab if mid[w.capitalize()] > mid[w]}
        ids = [t if t in self.known else None for t in (t.lower() for t in tokens)]
        table = [defaultdict(Counter) for _ in range(MAX_CTX + 1)]
        for i, w in enumerate(ids):
            if w is None:
                continue
            for n in range(1, MAX_CTX + 1):
                ctx = tuple(ids[max(0, i - n) : i])
                if len(ctx) < n or None in ctx:
                    break
                table[n][ctx][w] += 1
        after_unknown = Counter(b for a, b in zip(ids, ids[1:]) if a is None and b)
        # Shortest contexts first; a rule is only worth having where it disagrees with the shorter one it would beat.
        self.rules = {(LETTER,): [pick(after_unknown, r) for r in ROLLS], (): ['once'] * K}
        for (w,), c in table[1].items():
            self.rules[(w,)] = [pick(c, r) for r in ROLLS]
        spent = K * len(self.rules)
        wanted = [(sum(c.values()), ctx, c) for n in range(2, MAX_CTX + 1) for ctx, c in table[n].items()]
        wanted = [x for x in wanted if x[0] >= 4]
        wanted.sort(key=lambda x: (-x[0], len(x[1]), x[1]))
        for _, ctx, c in wanted:
            picks = [pick(c, r) for r in ROLLS]
            extra = sum(p != self.predict(ctx[1:], k) for k, p in enumerate(picks))
            if extra and spent + extra <= RULES:
                self.rules[ctx] = picks
                spent += extra

    def predict(self, ctx, roll):
        for n in range(min(MAX_CTX, len(ctx)), -1, -1):
            hit = self.rules.get(tuple(ctx[len(ctx) - n :]))
            if hit:
                return hit[roll]

    def write(self, prompt, dots):
        """What the font should show, as plain Python. Used only to check the font."""
        words = [t.lower() if t.lower() in self.known else LETTER for t in tokenize(prompt)]
        out = prompt
        for i in range(dots):
            tail = words[-MAX_CTX:]
            if LETTER in tail:  # nothing before an unknown word counts
                cut = len(tail) - tail[::-1].index(LETTER)
                tail = tail[cut:] or [LETTER]
            w = self.predict(tail, i % K)
            cap = w in self.proper or not words or words[-1] in ENDS
            out += w if w in PUNCT else (' ' if out else '') + (w.capitalize() if cap else w)
            words.append(w)
        return out


# ---- The font -------------------------------------------------------------------------------------------------------


def coverage(names, order):
    c = ot.Coverage()
    c.glyphs = sorted(set(names), key=order.__getitem__)
    return c


def lookup(kind, subtables):
    """Wrapped as an extension lookup so its offsets are 32-bit: the tables are far bigger than 64 KB."""
    wrapped = []
    for st in subtables:
        ext = ot.ExtensionSubst()
        ext.Format, ext.ExtensionLookupType, ext.ExtSubTable = 1, kind, st
        wrapped.append(ext)
    lk = ot.Lookup()
    lk.LookupType, lk.LookupFlag, lk.SubTable, lk.SubTableCount = 7, 0, wrapped, len(wrapped)
    return lk


def swap(mapping):
    st = ot.SingleSubst()
    st.mapping = mapping
    return lookup(1, [st])


def ligatures(mapping):
    by_first = defaultdict(list)
    for seq, out in sorted(mapping.items(), key=lambda kv: -len(kv[0])):
        lig = ot.Ligature()
        lig.LigGlyph, lig.Component, lig.CompCount = out, list(seq[1:]), len(seq)
        by_first[seq[0]].append(lig)
    st = ot.LigatureSubst()
    st.ligatures = dict(by_first)
    return st


def record(index):
    r = ot.SubstLookupRecord()
    r.SequenceIndex, r.LookupListIndex = 0, index
    return r


def chain(order, before, glyphs, after, index=None):
    """One rule: if `glyphs` has `before` on its left and `after` on its right, run lookup `index` (or do nothing)."""
    st = ot.ChainContextSubst()
    st.Format = 3
    st.BacktrackCoverage = [coverage(g, order) for g in before]
    st.InputCoverage = [coverage(glyphs, order)]
    st.LookAheadCoverage = [coverage(g, order) for g in after]
    st.BacktrackGlyphCount, st.InputGlyphCount, st.LookAheadGlyphCount = len(before), 1, len(after)
    st.SubstLookupRecord = [] if index is None else [record(index)]
    st.SubstCount = len(st.SubstLookupRecord)
    return st


def build(model, base):
    # Inter at its display size, which is as close to Helvetica as an open font gets. Latin only, no features.
    font = instantiateVariableFont(TTFont(base), {'opsz': 32, 'wght': 400})
    keep = Subsetter()
    keep.options.layout_features, keep.options.hinting = [], False
    keep.options.name_IDs, keep.options.notdef_outline = [0, 1, 2, 3, 4, 5, 6, 13, 14], True
    keep.populate(unicodes=[*range(0x20, 0x7F), *range(0xA0, 0x180), *range(0x2010, 0x2027)])
    keep.subset(font)
    for t in ('GSUB', 'GPOS', 'GDEF', 'STAT', 'gasp', 'prep'):
        if t in font:
            del font[t]
    glyf, hmtx, cmap = font['glyf'], font['hmtx'], font.getBestCmap()
    # Straight and curly apostrophes, and both kinds of space, are the same thing to the model.
    apostrophe, space, dot = cmap[0x27], cmap[0x20], cmap[0x2E]
    for table in font['cmap'].tables:
        if table.isUnicode():
            table.cmap[0x2019], table.cmap[0xA0] = apostrophe, space

    names = font.getGlyphOrder()

    def add(name, parts, indent=0):
        """A glyph made of other glyphs set side by side, after an optional indent."""
        x = indent
        g = Glyph()
        g.numberOfContours, g.components = -1, []
        for part in parts:
            c = GlyphComponent()
            c.glyphName, c.x, c.y, c.flags = part, x, 0, 0x4
            g.components.append(c)
            x += hmtx[part][0]
        glyf.glyphs[name] = g
        g.recalcBounds(glyf)
        hmtx[name] = (x, g.xMin)
        names.append(name)

    # Letters that start a word, end a word, or are a whole word. They look the same; they're notes to later rules.
    plain = [cmap[ord(c)] for c in LETTERS + LETTERS.upper()] + [apostrophe]
    for tag in ('.s', '.e', '.b'):
        for g in plain:
            add(g + tag, [g])
    # The dots, numbered 0 to 3 so each knows which roll of the dice is its own.
    phases = [f'dot{k}' for k in range(K)]
    for p in phases:
        add(p, [dot])

    def spell(word):
        return [apostrophe if c == "'" else cmap[ord(c)] for c in word]

    # Four pictures of each word: with or without a capital, with or without the space before it.
    forms, sticks = defaultdict(list), {}
    for w in model.vocab:
        for cap in (False, True):
            seq = spell(w.capitalize() if cap else w)
            tight, spaced = f'{w}.{int(cap)}', f'{w}.{int(cap)}.sp'
            if len(seq) == 1:
                marked = [seq[0] + '.b']
            else:
                marked = [seq[0] + '.s', *seq[1:-1], seq[-1] + '.e']
            add(tight, seq)
            add(spaced, [tight], hmtx[space][0])
            sticks[(space, *marked)] = spaced
            sticks[tuple(marked)] = tight
            forms[w] += [tight, spaced]
    for p in PUNCT:
        forms[p] = [cmap[ord(p)]]
    font.setGlyphOrder(names)
    glyf.glyphOrder = names
    font['maxp'].numGlyphs = len(names)
    order = {g: i for i, g in enumerate(names)}
    starts, ends = [g + '.s' for g in plain], [g + '.e' for g in plain]
    alones = [g + '.b' for g in plain]
    forms[LETTER] = plain + starts + ends + alones

    # ---- Rules that run on every text, in this order. Numbers below refer to places in `lookups`. ----
    lookups = [None] * 9
    helpers = []

    def helper(lk):
        helpers.append(lk)
        return len(lookups) + len(helpers) - 1

    # 0. After a space, "…" is three dots (phones and Macs like to make that swap as you type).
    st = ot.MultipleSubst()
    st.mapping = {cmap[0x2026]: [dot] * 3}
    split = helper(lookup(2, [st]))
    lookups[0] = lookup(6, [chain(order, [[space, dot]], [cmap[0x2026]], [], split)])
    # 1. Number the dots that should become words: 0 1 2 3 0 1 2 3 … A dot counts if it follows a space or a numbered dot
    #    (with or without a space between). So "end." and "wait..." are left alone, and so are " .5" and " .com".
    number = [helper(swap({dot: p})) for p in phases]
    rules = [chain(order, [[phases[k - 1]]], [dot], [], number[k]) for k in range(K)]
    rules += [chain(order, [[space], [phases[k - 1]]], [dot], [], number[k]) for k in range(K)]
    rules.append(chain(order, [[space]], [dot], [plain + [cmap[ord(d)] for d in '0123456789']]))
    rules.append(chain(order, [[space]], [dot], [], number[0]))

    lookups[1] = lookup(6, rules)
    # 2. A numbered dot swallows the space before it, because the word it becomes brings its own.
    st = ligatures({(space, p): p for p in phases})
    lookups[2] = lookup(4, [st])
    # 3. Mark the first letter of every word (a letter with a letter on its left is not one).
    first = helper(swap({g: g + '.s' for g in plain}))
    lookups[3] = lookup(6, [chain(order, [plain + starts], plain, []), chain(order, [], plain, [], first)])
    # 4. Mark the last letter. A first letter that is also last is a whole word.
    last = helper(swap({**{g: g + '.e' for g in plain}, **{g + '.s': g + '.b' for g in plain}}))
    both = plain + starts
    lookups[4] = lookup(6, [chain(order, [], both, [both]), chain(order, [], both, [], last)])
    # 5. Known words become single glyphs. One-letter words are a swap when there's no space to join.
    lookups[5] = lookup(4, [ligatures({k: v for k, v in sticks.items() if len(k) > 1})])
    lookups[6] = swap({k[0]: v for k, v in sticks.items() if len(k) == 1})

    # 7. The language model. Each rule reads "after these words, this dot becomes that word".
    say = {}

    def saying(glyph):
        if glyph not in say:
            say[glyph] = helper(swap({p: glyph for p in phases}))
        return say[glyph]

    by_last = defaultdict(list)
    for ctx, picks in model.rules.items():
        for k, w in enumerate(picks):
            if len(ctx) > 1 and model.predict(ctx[1:], k) == w:
                continue
            if w in PUNCT:
                out = forms[w][0]
            else:
                cap = w in model.proper or not ctx or ctx[-1] in ENDS
                out = f'{w}.{int(cap)}' + ('.sp' if ctx else '')
            by_last[ctx[-1] if ctx else ''].append((-len(ctx), ctx, k, saying(out)))
    chunks, chunk = [], []
    for w in [*(w for w in by_last if w), '']:
        rows = sorted(by_last[w])
        # shortcut: rules for one last word stay whole unless huge; every subtable must stay under 64 KB
        for i in range(0, len(rows), 1800):
            part = rows[i : i + 1800]
            if len(chunk) + len(part) > 1800:
                chunks.append(chunk)
                chunk = []
            chunk = chunk + part
    chunks.append(chunk)
    lookups[7] = lookup(6, [context_table(c, forms, phases, order) for c in chunks])

    # 8. Every glyph "depends" on the one before it. This swaps nothing, but it marks the whole line as one piece, so an app
    #    that saves time by reshaping only what changed has to start again from the first word.
    lookups[8] = lookup(6, [chain(order, [names], names, [])])

    gsub = newTable('GSUB')
    gsub.table = t = ot.GSUB()
    t.Version = 0x00010000
    t.LookupList = ot.LookupList()
    t.LookupList.Lookup = lookups + helpers
    t.LookupList.LookupCount = len(t.LookupList.Lookup)
    # ccmp ("glyph composition") because apps don't let you switch it off.
    feature = ot.FeatureRecord()
    feature.FeatureTag, feature.Feature = 'ccmp', ot.Feature()
    feature.Feature.FeatureParams = None
    feature.Feature.LookupListIndex = list(range(len(lookups)))
    feature.Feature.LookupCount = len(lookups)
    t.FeatureList = ot.FeatureList()
    t.FeatureList.FeatureRecord, t.FeatureList.FeatureCount = [feature], 1
    t.ScriptList = ot.ScriptList()
    t.ScriptList.ScriptRecord = []
    for tag in ('DFLT', 'latn'):
        s = ot.ScriptRecord()
        s.ScriptTag, s.Script = tag, ot.Script()
        s.Script.DefaultLangSys = lang = ot.DefaultLangSys()
        lang.ReqFeatureIndex, lang.LookupOrder = 0xFFFF, None
        lang.FeatureIndex, lang.FeatureCount = [0], 1
        s.Script.LangSysRecord, s.Script.LangSysCount = [], 0
        t.ScriptList.ScriptRecord.append(s)
    t.ScriptList.ScriptCount = 2
    font['GSUB'] = gsub
    font['post'].formatType = 3.0  # no glyph names in the file
    for n in font['name'].names:
        old = {1: NAME, 3: f'{NAME} 1.0', 4: NAME, 6: NAME.replace(' ', '') + '-Regular', 16: NAME}.get(n.nameID)
        if old:
            n.string = old
    return font, sum(len(v) for v in by_last.values()), len(names)


def context_table(rows, forms, phases, order):
    """A block of rules. Words are numbered so that all four pictures of a word count as the same word."""
    st = ot.ChainContextSubst()
    st.Format = 2
    st.Coverage = coverage(phases, order)
    number = {}
    for _, ctx, _, _ in rows:
        for w in ctx:
            number.setdefault(w, len(number) + 1)
    st.BacktrackClassDef, st.InputClassDef, st.LookAheadClassDef = ot.ClassDef(), ot.ClassDef(), ot.ClassDef()
    st.BacktrackClassDef.classDefs = {g: n for w, n in number.items() for g in forms[w]}
    st.InputClassDef.classDefs = {p: k + 1 for k, p in enumerate(phases)}
    st.LookAheadClassDef.classDefs = {}
    st.ChainSubClassSet = [None]
    for k in range(K):
        rules = []
        for _, ctx, roll, index in rows:
            if roll != k:
                continue
            r = ot.ChainSubClassRule()
            r.Backtrack = [number[w] for w in reversed(ctx)]  # nearest word first
            r.Input, r.LookAhead, r.SubstLookupRecord = [], [], [record(index)]
            r.BacktrackGlyphCount, r.InputGlyphCount = len(ctx), 1
            r.LookAheadGlyphCount, r.SubstCount = 0, 1
            rules.append(r)
        s = ot.ChainSubClassSet()
        s.ChainSubClassRule, s.ChainSubClassRuleCount = rules, len(rules)
        st.ChainSubClassSet.append(s if rules else None)
    st.ChainSubClassSetCount = len(st.ChainSubClassSet)
    return st


# ---- The check ------------------------------------------------------------------------------------------------------


def shaped(hb_font, hb, text, spelled):
    """Runs the text through HarfBuzz (what Chrome uses) and spells out the glyphs that come back."""
    buf = hb.Buffer()
    buf.add_str(text)
    buf.guess_segment_properties()
    hb.shape(hb_font, buf)
    return ''.join(spelled[i.codepoint] for i in buf.glyph_infos)


def main():
    corpus, base, out = sys.argv[1:4]
    import uharfbuzz as hb

    tokens = tokenize(open(corpus, encoding='utf-8').read())
    cut = len(tokens) * 19 // 20
    model = Model(tokens[:cut])
    held = [t.lower() if t.lower() in model.known else LETTER for t in tokens[cut:]]
    tries = [(held[max(0, i - MAX_CTX) : i], held[i]) for i in range(MAX_CTX, len(held))]
    tries = [(c, w) for c, w in tries if LETTER not in c]
    right = sum(model.predict(c, 0) == w for c, w in tries) / len(tries)
    font, rules, glyphs = build(model, base)
    path = f'{out}/LLMSans.ttf'
    font.save(path)

    # Spell every glyph, to turn what the shaper returns back into text.
    names = font.getGlyphOrder()
    letter = {g: chr(c) for c, g in font.getBestCmap().items() if c not in (0xA0, 0x2019)}
    spelled = [letter.get(n, letter.get(n.rsplit('.', 1)[0], '')) for n in names]
    for w in model.vocab:
        for cap in (0, 1):
            text = w.capitalize() if cap else w
            for tail, s in (('', text), ('.sp', ' ' + text)):
                spelled[font.getGlyphID(f'{w}.{cap}{tail}')] = s
    hb_font = hb.Font(hb.Face(hb.Blob.from_file_path(path)))
    prompts = ['', 'Once upon a time', 'once upon a', 'The dog', 'the cat', 'Lily', 'He was very', 'I want to',
               'Tom said', 'She', 'The dragon', 'One day', 'My mom', 'The robot', 'They', 'a zxqv', "I don't",
               'The end.', 'It was', 'the big red ball']  # fmt: skip
    prompts += [' '.join(tokens[cut + i * 997 : cut + i * 997 + 3 + i % 4]) for i in range(180)]
    prompts = [re.sub(r' ([.,!?])', r'\1', p) for p in prompts]
    tests, wrong = [], 0
    for p in prompts:
        typed = p + ' ' + '.' * 24
        want, got = model.write(p, 24), shaped(hb_font, hb, typed, spelled)
        if got != want:
            wrong += 1
            print('MISMATCH', repr(p), '\n  want', want, '\n  got ', got)
        tests.append([typed, want])
    # Text without a dot to fill in must be left alone.
    for t in [
        'It is .5 or .com, ok. Yes.',
        'Wait... what? Well\u2026 ok.',
        'Hello there. The cat sat.. Then a zebra? "Yes," I\'m Bob\'s 3 dogs!',
        'then others: rethink',
    ]:
        assert shaped(hb_font, hb, t, spelled) == t, shaped(hb_font, hb, t, spelled)
    assert shaped(hb_font, hb, 'The cat \u2026', spelled) == model.write('The cat', 3)
    for typed, dots in (('The cat .', 1), ('The cat ..', 2), ('The cat . . . . . .', 6), ('The cat . ...', 4)):
        assert shaped(hb_font, hb, typed, spelled) == model.write('The cat', dots), typed
    json.dump({'dots': 24, 'tests': tests}, open(f'{out}/test.json', 'w'), indent=0)
    font.flavor = 'woff2'
    font.save(f'{out}/LLMSans.woff2')
    for _, w in tests[:20]:
        print(w)
    print(f'{len(tests) - wrong} of {len(tests)} prompts match the plain model')
    print(f'{cut:,} words read, {rules:,} rules, {glyphs:,} glyphs, next word right {right:.1%} of the time')
    assert not wrong


if __name__ == '__main__':
    main()
