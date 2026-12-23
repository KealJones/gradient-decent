"""Bakes counts of which word follows which into a font as contextual rules (font/).

Usage: python3 tools/make_font.py counts "Inter[opsz,wght].ttf" test.txt font
Needs: pip install fonttools brotli uharfbuzz numpy shapely. `counts` comes from count_words.cpp; test.txt is text it never saw,
one piece per line. Writes <out>/LLMSans.ttf, .woff2 and test.json.

The model: look at the last 1 to 4 words, say the next one. The font: after the last word on a line it draws the words it
expects next, see-through and taking up no room. If the last word is only half typed, it draws the rest of it first.
How many words it shows is a variable font axis, WRDS.
"""

import json
import re
import struct
import sys
from collections import defaultdict

import numpy as np
from fontTools.fontBuilder import FontBuilder
from fontTools.otlLib import builder as otl
from fontTools.pens.basePen import BasePen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.subset import Subsetter
from fontTools.ttLib import TTFont, newTable
from fontTools.ttLib.tables import otTables as ot
from fontTools.ttLib.tables._c_m_a_p import CmapSubtable
from fontTools.ttLib.tables._g_l_y_f import Glyph, GlyphComponent
from fontTools.ttLib.tables.DefaultTable import DefaultTable
from fontTools.varLib import featureVars
from fontTools.varLib.instancer import instantiateVariableFont
from shapely import MultiPolygon, Polygon, box, unary_union
from shapely.affinity import rotate
from shapely.geometry.polygon import orient

NAME = 'LLM Sans'
RULES = 300_000  # about how many rules it may spend
MAX_CTX = 4  # most words a rule looks back at
MAX_WORDS = 12  # the top of the WRDS axis
LONGEST = 15  # longest half-typed word it will try to finish
ENDS = '.!?'
# A font can only say "ink" or "no ink", so ghosts are cut into diagonal slivers too fine to see: this far apart (the
# letters are 2048 units tall), and this much of it ink.
PITCH, INK = 28, 0.45
PUNCT = {'.': 'period', ',': 'comma', '!': 'exclam', '?': 'question'}
LETTERS = 'abcdefghijklmnopqrstuvwxyz'
LETTER = '<letter>'  # context token: a word the font doesn't know
# The two questions the model answers. After a space, or in the middle of a word, punctuation is not a useful answer.
NEXT, NEXT_WORD = 0, 1
FIRST_PRIVATE = 0xF0000  # ghosts can also be typed directly, from here up; only the check uses that


# ---- The model ------------------------------------------------------------------------------------------------------


def tokenize(text):
    text = text.replace('\u2019', "'").replace('<|endoftext|>', ' ')
    return re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)*|[.,!?]", text)


class Model:
    def __init__(self, counts, budget=RULES):
        rows = [line.rstrip('\n').split('\t') for line in open(f'{counts}/vocab.tsv')]
        self.vocab = [w for w, _, _ in rows]
        self.known = set(self.vocab) | set(PUNCT)
        self.proper = {w for w, _, capital in rows if capital == '1'}  # names and "I"
        # The commonest word for every beginning that isn't a word itself.
        self.finish = {}
        for w in self.vocab:
            for n in range(1, len(w)):
                if w[:n] not in self.known:
                    self.finish.setdefault(w[:n], w)
        self.words = [None, *PUNCT, *self.vocab]  # by number, as count_words.cpp numbers them
        tables = [self.best(counts, n) for n in range(1, MAX_CTX + 1)]
        # A rule is worth as many right answers as it adds over the shorter rule it would beat. Find the price at which
        # the budget runs out.
        low, high = 1, 100_000
        while low < high:
            price = (low + high) // 2
            if self.choose(tables, price) > budget:
                low = price + 1
            else:
                high = price
        self.choose(tables, low)
        self.guessed = self.answers(NEXT_WORD)
        self.guessed_after_end = self.answers(NEXT_WORD, True)

    def best(self, counts, n):
        """For every context of n words: its followers, and the likeliest one for each question."""
        data = np.fromfile(f'{counts}/{n}.bin', '<u8').reshape(-1, 2)
        ctx, word, count = data[:, 0] >> 12, (data[:, 0] & 4095).astype(int), data[:, 1].astype(int)
        first = np.flatnonzero(np.r_[True, ctx[1:] != ctx[:-1]])
        last = np.r_[first[1:], len(ctx)]
        out = []
        for question in (NEXT, NEXT_WORD):
            c = np.where(word < 5, 0, count) if question == NEXT_WORD else count
            top = np.maximum.reduceat(c, first)
            at = np.flatnonzero(c == np.repeat(top, last - first))
            group = np.searchsorted(first, at, 'right') - 1
            _, keep = np.unique(group, return_index=True)
            out.append((top, word[at[keep]]))
        return ctx[first], first, last, word, count, out

    def choose(self, tables, price):
        """Fills in the rules, shortest contexts first, and returns how many there are."""
        numbers = [{(): 5 + self.vocab.index('i'), (0,): 5 + self.vocab.index('and')} for _ in range(2)]
        every_word = range(1, len(self.words))
        for n, (ctx, first, last, word, count, bests) in enumerate(tables, 1):
            for question, (top, answer) in enumerate(bests):
                rules = numbers[question]
                worth = np.flatnonzero(top >= (1 if n == 1 else price))
                found = {}
                for i in worth.tolist():
                    packed = int(ctx[i])
                    key = tuple(packed >> 12 * k & 4095 for k in range(n - 1, -1, -1))
                    a = int(answer[i])
                    if n > 1:
                        for k in range(1, n + 1):  # what a shorter rule would say
                            old = rules.get(key[k:])
                            if old:
                                break
                        if old == a:
                            continue
                        at = first[i] + np.searchsorted(word[first[i] : last[i]], old)
                        had = count[at] if at < last[i] and word[at] == old else 0
                        if top[i] - had < price:
                            continue
                    found[key] = a
                rules.update(found)
        for rules in numbers:
            for w in every_word:  # every word needs an answer
                rules.setdefault((w,), 5)
        name = lambda i: self.words[i] or LETTER
        self.rules = [{tuple(map(name, ctx)): self.words[a] for ctx, a in rules.items()} for rules in numbers]
        return sum(map(len, self.rules))

    def predict(self, ctx, question):
        for n in range(min(MAX_CTX, len(ctx)), -1, -1):
            hit = self.rules[question].get(tuple(ctx[len(ctx) - n :]))
            if hit:
                return hit

    def score(self, lines):
        """How often its answer is right after at least one word it knows: the next word or mark, and the next word when
        there is one."""
        right, asked = [0, 0], [0, 0]
        for line in lines:
            ctx = []
            for t in tokenize(line):
                t = t.lower() if t.lower() in self.known else LETTER
                if ctx and ctx[-1] != LETTER:
                    for q in (NEXT, NEXT_WORD) if t not in PUNCT else (NEXT,):
                        asked[q] += 1
                        right[q] += self.predict(ctx, q) == t
                ctx = [LETTER] if t == LETTER else [*ctx, t][-MAX_CTX:]
        return right[0] / asked[0], right[1] / asked[1]

    def spell(self, w, ctx):
        """The word as it should look after ctx."""
        return w.capitalize() if w in self.proper or not ctx or ctx[-1] in ENDS else w

    def answers(self, question, after_end=False):
        """Every word the rules can answer with (after a full stop, ! or ?)."""
        return {w for ctx, w in self.rules[question].items() if ctx and (not after_end or ctx[-1] in ENDS)}

    def endings(self, w, capital):
        """How many letters of a word can be typed when the font finishes it. There isn't room for every beginning of every
        word, so a capital is only expected on names, at the start of a sentence, or on the commonest word."""
        sure = w in self.guessed and (not capital or w in self.proper or w in self.guessed_after_end)
        return [n for n in range(1, min(len(w), LONGEST)) if sure or self.finish.get(w[:n]) == w]

    def ghost(self, text, count):
        """What the font should draw after some text, as plain Python: a list of (word, how it looks, letters already
        typed). Used only to check the font."""
        words = [t.lower() if t.lower() in self.known else LETTER for t in tokenize(text)]
        out = []

        def tail():
            t = words[-MAX_CTX:]
            if LETTER in t:  # nothing before an unknown word counts
                t = t[len(t) - t[::-1].index(LETTER) :] or [LETTER]
            return t

        if text[-1:].isalpha():
            start = tokenize(text)[-1]
            last = words.pop()
            guess = self.predict(tail(), NEXT_WORD)
            if not (guess.startswith(start.lower()) and len(start) in self.endings(guess, start[0].isupper())):
                guess = None if last != LETTER else self.finish.get(start.lower())
                if not guess and last == LETTER:
                    return []
            words.append(guess or last)
            if guess:
                out.append((guess, start + guess[len(start) :], len(start)))
        if not count:
            return []
        while words and len(out) < count:
            w = self.predict(tail(), NEXT_WORD if text.endswith(' ') and not out else NEXT)
            out.append((w, self.spell(w, words), 0))
            words.append(w)
        return out


# ---- Small pieces of a font ------------------------------------------------------------------------------------------


class Rules:
    """The font's list of lookups. Each one is a pass over the text that swaps glyphs."""

    def __init__(self, order):
        self.order, self.lookups = order, []

    def coverage(self, names):
        c = ot.Coverage()
        c.glyphs = sorted(set(names), key=self.order.__getitem__)
        return c

    def add(self, kind, subtables, skip_spaces=False):
        """Wrapped as an extension lookup so its offsets are 32-bit: the tables are far bigger than 64 KB."""
        lk = ot.Lookup()
        lk.LookupType, lk.SubTable, lk.SubTableCount = 7, [], len(subtables)
        lk.LookupFlag = 4 if skip_spaces else 0  # 4 means "ignore ligatures", which is what the space is filed under
        for st in subtables:
            ext = ot.ExtensionSubst()
            ext.Format, ext.ExtensionLookupType, ext.ExtSubTable = 1, kind, st
            lk.SubTable.append(ext)
        self.lookups.append(lk)
        return len(self.lookups) - 1

    def swap(self, mapping):
        st = ot.SingleSubst()
        st.mapping = mapping
        return self.add(1, [st])

    def expand(self, mapping):
        """One glyph becomes several. Split up, because one table can't reach past 64 KB."""
        items, tables = sorted(mapping.items(), key=lambda kv: self.order[kv[0]]), []
        for i in range(0, len(items), 4000):
            tables.append(ot.MultipleSubst())
            tables[-1].mapping = dict(items[i : i + 4000])
        return self.add(2, tables)

    def join(self, mapping):
        """Several glyphs become one. Split up, because one table can't reach past 64 KB."""
        by_first = defaultdict(list)
        for seq, out in sorted(mapping.items(), key=lambda kv: -len(kv[0])):
            lig = ot.Ligature()
            lig.LigGlyph, lig.Component, lig.CompCount = out, list(seq[1:]), len(seq)
            by_first[seq[0]].append(lig)
        tables, room = [], 0
        for first, ligs in by_first.items():
            size = 8 + sum(8 + 2 * len(x.Component) for x in ligs)
            if size > room:
                tables.append(ot.LigatureSubst())
                tables[-1].ligatures, room = {}, 60_000
            tables[-1].ligatures[first] = ligs
            room -= size
        return self.add(4, tables)

    def when(self, before, glyphs, after, then=None):
        """One rule: a glyph from `glyphs` with these on its left and these on its right goes through lookup `then`, or is
        left alone. The first rule that fits wins."""
        st = ot.ChainContextSubst()
        st.Format = 3
        st.BacktrackCoverage = [self.coverage(g) for g in before]
        st.InputCoverage = [self.coverage(glyphs)]
        st.LookAheadCoverage = [self.coverage(g) for g in after]
        st.BacktrackGlyphCount, st.InputGlyphCount, st.LookAheadGlyphCount = len(before), 1, len(after)
        st.SubstLookupRecord = [] if then is None else [self.record(then)]
        st.SubstCount = len(st.SubstLookupRecord)
        return st

    @staticmethod
    def record(index, place=0):
        r = ot.SubstLookupRecord()
        r.SequenceIndex, r.LookupListIndex = place, index
        return r

    def model(self, rows, forms, markers):
        """A block of the model's rules. Words are numbered so that every picture of a word counts as the same word.

        A rule matches the last word and the question after it, with the earlier words on its left. Starting from the last
        word lets the shaper jump straight to the rules for that word instead of trying them all."""
        st = ot.ChainContextSubst()
        st.Format = 2
        before, last = {}, {}
        for _, ctx, _, _ in rows:
            last.setdefault(ctx[-1], len(last) + len(markers) + 1)
            for w in ctx[:-1]:
                before.setdefault(w, len(before) + 1)
        st.Coverage = self.coverage([g for w in last for g in forms[w]])
        st.BacktrackClassDef, st.InputClassDef, st.LookAheadClassDef = ot.ClassDef(), ot.ClassDef(), ot.ClassDef()
        st.BacktrackClassDef.classDefs = {g: n for w, n in before.items() for g in forms[w]}
        st.InputClassDef.classDefs = {g: n for w, n in last.items() for g in forms[w]}
        st.InputClassDef.classDefs.update({m: q + 1 for q, some in enumerate(markers) for m in some})
        st.LookAheadClassDef.classDefs = {}
        sets = defaultdict(list)
        for _, ctx, question, then in rows:
            r = ot.ChainSubClassRule()
            r.Backtrack = [before[w] for w in reversed(ctx[:-1])]  # nearest word first
            r.Input, r.LookAhead, r.SubstLookupRecord = [question + 1], [], [self.record(then, 1)]
            r.BacktrackGlyphCount, r.InputGlyphCount = len(ctx) - 1, 2
            r.LookAheadGlyphCount, r.SubstCount = 0, 1
            sets[last[ctx[-1]]].append(r)
        st.ChainSubClassSet = []
        for n in range(len(last) + len(markers) + 1):
            if n in sets:
                st.ChainSubClassSet.append(ot.ChainSubClassSet())
                st.ChainSubClassSet[-1].ChainSubClassRule = sets[n]
                st.ChainSubClassSet[-1].ChainSubClassRuleCount = len(sets[n])
            else:
                st.ChainSubClassSet.append(None)
        st.ChainSubClassSetCount = len(st.ChainSubClassSet)
        return st


class Outline(BasePen):
    """Collects a glyph's outline as polygons, with the curves cut into short straight lines."""

    def __init__(self, glyphs):
        super().__init__(glyphs)
        self.rings = []

    def _moveTo(self, p):
        self.rings.append([p])

    def _lineTo(self, p):
        self.rings[-1].append(p)

    def _qCurveToOne(self, c, p):
        a = self.rings[-1][-1]
        for t in (i / 8 for i in range(1, 9)):
            self.rings[-1].append(tuple((1 - t) ** 2 * x + 2 * t * (1 - t) * y + t * t * z for x, y, z in zip(a, c, p)))

    def shape(self):
        ink, holes = [], []
        for ring in self.rings:
            clockwise = sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(ring, ring[1:] + ring[:1])) < 0
            (ink if clockwise else holes).append(Polygon(ring).buffer(0))
        return unary_union(ink) - unary_union(holes)


def slivers(glyphs, name):
    """A letter cut into fine diagonal lines."""
    outline = Outline(glyphs)
    glyphs[name].draw(outline)
    bars = MultiPolygon([box(-4000, y, 4000, y + PITCH * INK) for y in range(-4000, 4000, PITCH)])
    cut = outline.shape() & rotate(bars, 45, origin=(0, 0))
    pen = TTGlyphPen(None)
    for piece in getattr(cut, 'geoms', [cut]):
        if piece.geom_type != 'Polygon' or piece.area < 20:
            continue
        piece = orient(piece, -1)
        for ring in (piece.exterior, *piece.interiors):
            points = list(dict.fromkeys((round(x), round(y)) for x, y in ring.coords))
            if len(points) > 2:
                pen.moveTo(points[0])
                for p in points[1:]:
                    pen.lineTo(p)
                pen.closePath()
    return pen.glyph()


def share(data, original, copies):
    """Points one lookup's subtables at another's, in the finished GSUB bytes. The model runs up to 13 times, and
    this way it is only in the file once."""
    data = bytearray(data)
    u16 = lambda at: struct.unpack_from('>H', data, at)[0]
    base = u16(8)

    def places(index):
        at = base + u16(base + 2 + 2 * index)
        return [at + u16(at + 6 + 2 * i) for i in range(u16(at + 4))]

    for copy in copies:
        for a, b in zip(places(original), places(copy), strict=True):
            target = a + struct.unpack_from('>I', data, a + 4)[0]
            assert target > b
            struct.pack_into('>HI', data, b + 2, u16(a + 2), target - b)
    return bytes(data)


# ---- The font -------------------------------------------------------------------------------------------------------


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
    apostrophe, space = cmap[0x27], cmap[0x20]
    names = font.getGlyphOrder()

    def add(name, typed=(), ghost=(), indent=0):
        """A glyph made of letters set side by side: typed ones first, then see-through ones that take up no room.
        Returns how far right the last one reaches."""
        g, x, width = Glyph(), indent, 0
        g.numberOfContours, g.components = (-1, []) if typed or ghost else (0, [])
        for part in [*typed, *(p + '.faint' for p in ghost)]:
            c = GlyphComponent()
            c.glyphName, c.x, c.y, c.flags = part, x, 0, 0x4
            x += hmtx[part][0]
            if not part.endswith('.faint'):
                width = x
            g.components.append(c)
        glyf.glyphs[name] = g
        g.recalcBounds(glyf)
        hmtx[name] = (width, getattr(g, 'xMin', 0))
        names.append(name)
        return x

    # Letters that start a word (.s), end one (.e) or are a whole one (.b), and the same for the last word on the line if
    # nothing follows it (.z, .y). They all look the same; they're notes to later rules.
    plain = [cmap[ord(c)] for c in LETTERS + LETTERS.upper()] + [apostrophe]
    marks = [cmap[ord(p)] for p in PUNCT]
    for tag in ('.s', '.e', '.b', '.z', '.y'):
        for g in plain:
            add(g + tag, [g])
    outlines = font.getGlyphSet()
    for g in plain + marks:
        glyf.glyphs[g + '.faint'] = slivers(outlines, g)
        glyf.glyphs[g + '.faint'].recalcBounds(glyf)
        hmtx[g + '.faint'] = (hmtx[g][0], glyf.glyphs[g + '.faint'].xMin)
        names.append(g + '.faint')
    # Invisible questions for the model: what comes next, which word comes next, which word is being typed, and (after a
    # finished word) what comes next.
    ask, ask_word, ask_typed, ask_later = '_ask', '_ask.word', '_ask.typed', '_ask.later'
    for g in (ask, ask_word, ask_typed, ask_later):
        add(g)

    # What the model can answer decides which pictures are needed.
    shown = model.answers(NEXT) | model.answers(NEXT_WORD)
    shown_after_end = model.answers(NEXT, True) | model.answers(NEXT_WORD, True)
    guessed = model.guessed | {model.rules[NEXT_WORD][()]}

    def look_of(w):
        return w.capitalize() if w in model.proper else w

    def spell(word):
        return [apostrophe if c == "'" else cmap[ord(c)] for c in word]

    def marked(seq, last):
        return (seq[0] + ('.y' if last else '.b'),) if len(seq) == 1 else (
            seq[0] + '.s', *seq[1:-1], seq[-1] + ('.z' if last else '.e'))  # fmt: skip

    forms = {}  # every picture of a word
    whole, last_whole, partial, private = {}, {}, {}, []
    ghost_end, partial_end = {}, {}  # how far right each ghost reaches
    for w in model.vocab:
        first = len(names)
        for look in (w, w.capitalize()):
            seq = spell(look)
            add(look + '.typed', seq)
            whole[marked(seq, False)] = last_whole[marked(seq, True)] = look + '.typed'
            capital = look != w
            if (w in shown and look == look_of(w)) or (w in shown_after_end and capital):
                ghost_end[look + '.ghost'] = add(look + '.ghost', ghost=seq, indent=hmtx[space][0])
                private.append(look + '.ghost')
            for n in model.endings(w, capital):
                name = f'{look}.{n}'
                partial_end[name] = add(name, seq[:n], seq[n:])
                partial[w, marked(seq[:n], True)] = name
                private.append(name)
        forms[w] = names[first:]
    for p, g in zip(PUNCT, marks):
        ghost_end[g + '.hint'] = add(g + '.hint', ghost=[g])
        private.append(g + '.hint')
        forms[p] = [g, g + '.hint']
    for w in guessed:
        add(w + '.guess')
    starts, ends, alones = ([g + t for g in plain] for t in ('.s', '.e', '.b'))
    forms[LETTER] = plain + starts + ends + alones
    assert len(names) == len(set(names)) < 65_000, len(names)

    font.setGlyphOrder(names)
    glyf.glyphOrder = names
    font['maxp'].numGlyphs = len(names)
    order = {g: i for i, g in enumerate(names)}

    # ---- The rules, in the order they run ----
    rules = Rules(order)
    letters, typed = plain + starts, [x + '.typed' for w in model.vocab for x in (w, w.capitalize())]
    # Swaps used by the rules below. These come first in the list but never run by themselves.
    start = rules.swap({g: g + '.s' for g in plain})
    end = rules.swap({**{g: g + '.e' for g in plain}, **{g + '.s': g + '.b' for g in plain}})
    final = rules.swap({**{g + '.e': g + '.z' for g in plain}, **{g + '.b': g + '.y' for g in plain}})
    insert = rules.expand({g + t: [ask_typed, g + t] for g in plain for t in ('.s', '.y')})
    done = typed + marks + ends + alones
    follow = rules.expand({g: [g, ask] for g in done})
    follow_word = rules.expand({g: [g, ask_word] for g in done})
    follow_partial = rules.expand({g: [g, ask_later] for g in partial_end})
    # What each answer does to a question. Two answers share a swap, one for each kind of question, to keep the list short.
    say = [{}, {}]
    swaps = [{} for _ in range(max(len(shown), len(guessed)))]
    ghost_of = {w: PUNCT[w] + '.hint' if w in PUNCT else look_of(w) + '.ghost' for w in shown}
    for i, w in enumerate(sorted(model.answers(NEXT))):
        swaps[i][ask] = ghost_of[w]
        say[NEXT][w] = i
    for i, w in enumerate(sorted(guessed)):
        swaps[i][ask_typed] = w + '.guess'
        if w in ghost_of:
            swaps[i][ask_word] = ghost_of[w]
        say[NEXT_WORD][w] = i
    base_index = len(rules.lookups)
    for mapping in swaps:
        rules.swap(mapping)
    capitals = rules.swap(
        {w + '.ghost': w.capitalize() + '.ghost' for w in shown_after_end - model.proper - set(PUNCT)}
    )

    run = []
    # Find the first and last letter of every word, and notice if the last one is the end of the line.
    run.append(rules.add(6, [rules.when([letters], plain, []), rules.when([], plain, [], start)]))
    run.append(rules.add(6, [rules.when([], letters, [letters]), rules.when([], letters, [], end)]))
    run.append(rules.add(6, [rules.when([], ends + alones, [names]), rules.when([], ends + alones, [], final)]))
    # Known words become single glyphs. One-letter words are a swap.
    run.append(rules.join({k: v for k, v in whole.items() if len(k) > 1}))
    run.append(rules.swap({k[0]: v for k, v in whole.items() if len(k) == 1}))
    # The word at the end of the line may be half typed. Ask what it is, from the words before it...
    zs, ys = [g + '.z' for g in plain], [g + '.y' for g in plain]
    asking = [rules.when([], starts, [plain] * n + [zs], insert) for n in range(LONGEST)]
    run.append(rules.add(6, [rules.when([], ys, [], insert), *asking]))
    by_last = defaultdict(list)
    for question, answers in enumerate(model.rules):
        for ctx, w in answers.items():
            if ctx:
                by_last[ctx[-1]].append((-len(ctx), ctx, question, base_index + say[question][w]))
    chunks, room, words = [], 0, set()
    for block in by_last.values():
        for row in sorted(block):  # longest context first
            new = {('last', row[1][-1]), *row[1][:-1]} - words
            size = 24 + 18 * len(new)
            if size > room:  # every subtable must stay under 64 KB
                chunks.append([])
                room, words, size = 56_000, set(), 24 + 18 * len(row[1])
            chunks[-1].append(row)
            words |= {('last', row[1][-1]), *row[1][:-1]}
            room -= size
    think = rules.add(6, [rules.model(c, forms, [[ask], [ask_word, ask_typed]]) for c in chunks], skip_spaces=True)
    run.append(think)
    nothing_before = base_index + say[NEXT_WORD][model.rules[NEXT_WORD][()]]
    run.append(rules.add(6, [rules.when([], [ask_typed], [], nothing_before)]))
    # ...and if the letters so far fit the guess, draw the rest of it.
    run.append(rules.join({(w + '.guess', *seq): g for (w, seq), g in partial.items() if w in guessed}))
    # If not: a whole word is a whole word, and any other beginning gets the commonest word that starts that way.
    for seq_start, w in model.finish.items():
        for look in (seq_start, seq_start.capitalize()):
            seq = marked(spell(look), True)
            if (w, seq) in partial:
                last_whole.setdefault(seq, partial[w, seq])
    run.append(rules.join({k: v for k, v in last_whole.items() if len(k) > 1}))
    run.append(rules.swap({k[0]: v for k, v in last_whole.items() if len(k) == 1}))
    # Ask what comes next, once for every word to show. If there's a space already it has to be a word. A half-typed word
    # already used one up.
    after_space = [rules.when([], done, [[space], names]), rules.when([], done, [[space]], follow_word)]
    after_space = rules.add(6, after_space)
    nothing_after = [rules.when([], done, [names]), rules.when([], done, [], follow)]
    after_whole = rules.add(6, nothing_after, skip_spaces=True)
    after_partial = rules.add(6, [rules.when([], partial_end, [], follow_partial)])
    repeat = {
        n: rules.expand({ask: [ask] * n, ask_word: [ask_word] + [ask] * (n - 1), ask_later: [ask] * (n - 1)}) for n in range(2, MAX_WORDS + 1)
    }  # fmt: skip
    # The model again, once for every word to show. Each run answers the first question left, and sees the answers before it.
    again = []
    for n in range(MAX_WORDS):
        some = names[n * len(chunks) : (n + 1) * len(chunks)]
        again.append(rules.add(1, [stand_in(g) for g in some], skip_spaces=True))
    # Words after a full stop get a capital.
    stops = [g for p in ENDS for g in forms[p]]
    small = [w + '.ghost' for w in shown_after_end - model.proper - set(PUNCT)]
    capital = rules.add(6, [rules.when([stops], small, [], capitals)])
    # Every glyph "depends" on the one before it. This swaps nothing, but it marks the whole line as one piece, so an app
    # that saves time by reshaping only what changed has to start again from the first word.
    tie = rules.add(6, [rules.when([names], names, [])])

    lists = {0: [tie], 1: [*run, after_space, after_whole, again[0], capital, tie]}
    for n in range(2, MAX_WORDS + 1):
        lists[n] = [*run, after_space, after_whole, after_partial, repeat[n], *again[:n], capital, tie]
    add_features(font, rules.lookups, lists, think, again)
    # Spaces and guesses are filed as ligatures so that the model can be told to look past them. Ghosts are marks.
    classes = {space: 2, **{w + '.guess': 2 for w in guessed}, **{g: 3 for g in ghost_end}}
    font['GDEF'] = gdef = newTable('GDEF')
    gdef.table = ot.GDEF()
    gdef.table.Version = 0x00010000
    gdef.table.GlyphClassDef = ot.ClassDef()
    gdef.table.GlyphClassDef.classDefs = classes
    gdef.table.AttachList = gdef.table.LigCaretList = gdef.table.MarkAttachClassDef = None
    add_positions(font, ghost_end, partial_end, order)

    for table in font['cmap'].tables:
        if table.isUnicode():
            # Curly apostrophes and no-break spaces are the same thing to the model.
            table.cmap[0x2019], table.cmap[0xA0] = apostrophe, space
    wide = CmapSubtable.newSubtable(12)  # the only kind that reaches the private characters
    wide.platformID, wide.platEncID, wide.language = 3, 10, 0
    wide.cmap = {**font.getBestCmap(), **{FIRST_PRIVATE + i: g for i, g in enumerate(private)}}
    font['cmap'].tables = [t for t in font['cmap'].tables if t.format != 12] + [wide]
    font['post'].formatType = 3.0  # no glyph names in the file
    for n in font['name'].names:
        old = {1: NAME, 3: f'{NAME} 3.0', 4: NAME, 6: NAME.replace(' ', '') + '-Regular', 16: NAME}.get(n.nameID)
        if old:
            n.string = old
    axis = ('WRDS', 0, 1, MAX_WORDS, 'Words ahead')
    fb = FontBuilder(font=font)
    fb.setupFvar([axis], [])
    fb.setupGvar({g: [] for g in names})  # the outlines never change, only the rules
    fb.setupStat([dict(tag='WRDS', name='Words ahead', values=[dict(value=1, name='One', flags=2)])])
    return font, private


def stand_in(glyph):
    """Holds a place for share() to fill in. Each has to be different, or they get stored as one."""
    st = ot.SingleSubst()
    st.mapping = {glyph: glyph}
    return st


def add_features(font, lookups, lists, think, again):
    """Everything is one feature, calt ("contextual alternates"): on by default, and with it off this is plain Inter. The
    axis picks which list of rules the feature uses."""
    t = ot.GSUB()
    t.Version = 0x00010001
    t.LookupList = ot.LookupList()
    t.LookupList.Lookup, t.LookupList.LookupCount = lookups, len(lookups)
    feature = ot.FeatureRecord()
    feature.FeatureTag, feature.Feature = 'calt', ot.Feature()
    feature.Feature.FeatureParams = None
    feature.Feature.LookupListIndex, feature.Feature.LookupCount = lists[1], len(lists[1])
    t.FeatureList = ot.FeatureList()
    t.FeatureList.FeatureRecord, t.FeatureList.FeatureCount = [feature], 1
    t.ScriptList = scripts([0])
    records = []
    for n, used in lists.items():
        if n == 1:
            continue
        # The axis runs from -1 (0 words) through 0 (1 word) to 1 (the most).
        low, high = (-1, -0.5) if n == 0 else ((x - 1) / (MAX_WORDS - 1) for x in (n - 0.5, min(n + 0.499, MAX_WORDS)))
        where = featureVars.buildConditionTable(0, low, high)
        swap = featureVars.buildFeatureTableSubstitutionRecord(0, used)
        records.append(featureVars.buildFeatureVariationRecord([where], [swap]))
    t.FeatureVariations = featureVars.buildFeatureVariations(records)
    font['GSUB'] = gsub = newTable('GSUB')
    gsub.table = t
    raw = DefaultTable('GSUB')
    raw.data = share(gsub.compile(font), think, again)
    font['GSUB'] = raw


def scripts(features):
    out = ot.ScriptList()
    out.ScriptRecord = []
    for tag in ('DFLT', 'latn'):
        s = ot.ScriptRecord()
        s.ScriptTag, s.Script = tag, ot.Script()
        s.Script.DefaultLangSys = lang = ot.DefaultLangSys()
        lang.ReqFeatureIndex, lang.LookupOrder = 0xFFFF, None
        lang.FeatureIndex, lang.FeatureCount = features, len(features)
        s.Script.LangSysRecord, s.Script.LangSysCount = [], 0
        out.ScriptRecord.append(s)
    out.ScriptCount = 2
    return out


def add_positions(font, ghost_end, partial_end, order):
    """Ghosts have no width, so each has to be hung on the end of the one before it, the way accents stack."""
    zero = otl.buildAnchor(0, 0)
    hooks = {g: (0, zero) for g in ghost_end}

    def lookup(kind, ends, make):
        lk = ot.Lookup()
        lk.LookupType, lk.LookupFlag, lk.SubTable = 9, 0, []
        ends = sorted(ends.items(), key=lambda kv: order[kv[0]])
        for i in range(0, len(ends), 4000):
            ext = ot.ExtensionPos()
            ext.Format, ext.ExtensionLookupType = 1, kind
            ext.ExtSubTable = make(hooks, {g: {0: otl.buildAnchor(x, 0)} for g, x in ends[i : i + 4000]}, order)
            lk.SubTable.append(ext)
        lk.SubTableCount = len(lk.SubTable)
        return lk

    def on_ghost(marks, ends, order):
        st = otl.buildMarkBasePosSubtable(marks, ends, order)
        out = ot.MarkMarkPos()
        out.Format, out.ClassCount = 1, 1
        out.Mark1Coverage, out.Mark2Coverage, out.Mark1Array = st.MarkCoverage, st.BaseCoverage, st.MarkArray
        out.Mark2Array = ot.Mark2Array()
        out.Mark2Array.Mark2Record = []
        for b in st.BaseArray.BaseRecord:
            r = ot.Mark2Record()
            r.Mark2Anchor = b.BaseAnchor
            out.Mark2Array.Mark2Record.append(r)
        out.Mark2Array.Mark2Count = len(out.Mark2Array.Mark2Record)
        return out

    t = ot.GPOS()
    t.Version = 0x00010000
    t.LookupList = ot.LookupList()
    t.LookupList.Lookup = [lookup(4, partial_end, otl.buildMarkBasePosSubtable), lookup(6, ghost_end, on_ghost)]
    t.LookupList.LookupCount = 2
    t.FeatureList = ot.FeatureList()
    t.FeatureList.FeatureRecord, t.FeatureList.FeatureCount = [], 2
    for i, tag in enumerate(('mark', 'mkmk')):
        f = ot.FeatureRecord()
        f.FeatureTag, f.Feature = tag, ot.Feature()
        f.Feature.FeatureParams, f.Feature.LookupListIndex, f.Feature.LookupCount = None, [i], 1
        t.FeatureList.FeatureRecord.append(f)
    t.ScriptList = scripts([0, 1])
    font['GPOS'] = newTable('GPOS')
    font['GPOS'].table = t


# ---- The check ------------------------------------------------------------------------------------------------------


def main():
    counts, base, test, out = sys.argv[1:5]
    import uharfbuzz as hb

    model = Model(counts)
    lines = open(test, encoding='utf-8').read().splitlines()
    font, private = build(model, base)
    path = f'{out}/LLMSans.ttf'
    font.save(path)
    print(f'{sum(map(len, model.rules)):,} rules, {len(font.getGlyphOrder()):,} glyphs')
    print(
        'right on the test text: next word or mark {:.1%}, next word after a space {:.1%}'.format(*model.score(lines))
    )

    # Run text through HarfBuzz (what Chrome uses) and compare the glyphs that come back, and where they land, with what
    # the plain model says.
    names, hmtx, glyf = font.getGlyphOrder(), font['hmtx'], font['glyf']
    hb_font = hb.Font(hb.Face(hb.Blob.from_file_path(path)))
    ghosts, reach = set(private), {}
    for g in private:
        c = glyf[g].components[-1]
        reach[g] = c.x + hmtx[c.glyphName][0]

    def picture(word, look, start):
        if word in PUNCT:
            return PUNCT[word] + '.hint'
        return f'{look}.{start}' if start else look + '.ghost'

    def drawn(text, count):
        hb_font.set_variations({'WRDS': count})
        buf = hb.Buffer()
        buf.add_str(text)
        buf.guess_segment_properties()
        hb.shape(hb_font, buf)
        pen, found = 0, []
        for i, p in zip(buf.glyph_infos, buf.glyph_positions):
            if names[i.codepoint] in ghosts:
                found.append((names[i.codepoint], pen + p.x_offset))
            pen += p.x_advance
        return found, pen

    def expected(text, count):
        """Each ghost starts where the last one ended; the first starts at the end of what's typed."""
        want = [picture(*g) for g in model.ghost(text, count)]
        plain = drawn(text, 0)[1]
        at = plain - (hmtx[font.getBestCmap()[0x20]][0] if text.endswith(' ') else 0)
        spots = []
        for g in want:
            spots.append((g, at - hmtx[g][0]))
            at += reach[g] - hmtx[g][0]
        return spots, plain

    def loose(result):  # glyph positions may be off by a unit from rounding
        return [g for g, _ in result[0]], [round(x / 4) for _, x in result[0]] + [result[1]]

    prompts = ['Once upon a time', 'Once upon a', 'The dog', 'the cat ', 'Lily', 'He was very', 'I want to', 'Tom said',
               'Hello, how are ', 'Hello, how are y', 'Hello, how are yo', 'Hello, how are you', 'The dragon', 'My mom',
               'One d', 'The zxqv ', 'The zxqv', "I don't", 'The end.', 'It was ', 'the big red b', 'T', 'O']  # fmt: skip
    pieces = [t for t in map(tokenize, lines) if len(t) > 8]
    for i in range(400):
        words = pieces[i * 7 % len(pieces)][i % 3 : i % 3 + 3 + i % 4]
        text = re.sub(r' ([.,!?])', r'\1', ' '.join(words))
        prompts.append(text if i % 3 else text[: -1 - i % 2].rstrip("'") if len(words[-1]) > 3 else text + ' ')
    wrong = 0
    for count in (0, 1, 2, 3, MAX_WORDS):
        for text in prompts:
            want, got = expected(text, count), drawn(text, count)
            if loose(want) != loose(got):
                wrong += 1
                if wrong < 9:
                    print('MISMATCH', count, repr(text), '\n  want', want, '\n  got ', got)
    # For the check in the browser: the text, the part of it before the ghost, and the ghost as a private character. A ghost
    # that finishes a word draws the letters already typed too.
    code = {g: chr(FIRST_PRIVATE + i) for i, g in enumerate(private)}
    tests = []
    for text in prompts:
        ghost = model.ghost(text, 1)
        start = ghost[0][2] if ghost else 0
        before = text[:-start] if start else text.rstrip(' ')
        tests.append([text, before, code[picture(*ghost[0])] if ghost else ''])
    json.dump({'tests': tests}, open(f'{out}/test.json', 'w'), indent=0)
    font.flavor = 'woff2'
    font.save(f'{out}/LLMSans.woff2')
    for text in prompts[:23]:
        shown = [look[n:] if n else ('' if w in PUNCT else ' ') + look for w, look, n in model.ghost(text, MAX_WORDS)]
        print(f'{text}|{"".join(shown)}')
    print(f'{5 * len(prompts) - wrong} of {5 * len(prompts)} match the plain model')
    assert not wrong


if __name__ == '__main__':
    main()
