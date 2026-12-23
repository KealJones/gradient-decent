"""Counts words in a pile of children's stories and bakes the result into a font as contextual rules (font/).

Usage: python3 tools/make_font.py corpus.txt "Inter[opsz,wght].ttf" font
Needs: pip install fonttools brotli uharfbuzz. Writes <out>/LLMSans.ttf, .woff2 and test.json.

The model: look at the last 1 to 4 words, say the next one. The font: after the last word on a line it draws the words it
expects next, thin, slanted and taking up no room. If the last word is only half typed, it draws the rest of it first.
How many words it shows is a variable font axis, WRDS.
"""

import json
import re
import struct
import sys
from collections import Counter, defaultdict

from fontTools.fontBuilder import FontBuilder
from fontTools.otlLib import builder as otl
from fontTools.pens.recordingPen import DecomposingRecordingPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.subset import Subsetter
from fontTools.ttLib import TTFont, newTable
from fontTools.ttLib.tables import otTables as ot
from fontTools.ttLib.tables._c_m_a_p import CmapSubtable
from fontTools.ttLib.tables._g_l_y_f import Glyph, GlyphComponent
from fontTools.ttLib.tables.DefaultTable import DefaultTable
from fontTools.varLib import featureVars
from fontTools.varLib.instancer import instantiateVariableFont

NAME = 'LLM Sans'
VOCAB = 4000  # words the font knows
RULES = 110_000  # substitution rules it may spend
MAX_CTX = 4  # most words a rule looks back at
MAX_WORDS = 12  # the top of the WRDS axis
LONGEST = 15  # longest half-typed word it will try to finish
ENDS = '.!?'
PUNCT = {'.': 'period', ',': 'comma', '!': 'exclam', '?': 'question'}
LETTERS = 'abcdefghijklmnopqrstuvwxyz'
LETTER = '<letter>'  # context token: a word the font doesn't know
# The two questions the model answers. While a word is being typed, punctuation is not a useful answer.
NEXT, NEXT_WORD = 0, 1
FIRST_PRIVATE = 0xF0000  # ghosts can also be typed directly, from here up; only the check uses that


# ---- The model ------------------------------------------------------------------------------------------------------


def tokenize(text):
    text = text.replace('\u2019', "'").replace('<|endoftext|>', ' ')
    return re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)*|[.,!?]", text)


def answers(counter):
    """The likeliest token, and the likeliest one that isn't punctuation."""
    ranked = sorted(counter, key=lambda w: (-counter[w], w))
    return [ranked[0], next((w for w in ranked if w not in PUNCT), None)]


class Model:
    def __init__(self, tokens):
        low = Counter(t.lower() for t in tokens)
        self.vocab = [w for w, _ in low.most_common() if w not in PUNCT][:VOCAB]
        self.known = set(self.vocab) | set(PUNCT)
        # Names and "I" keep their capital in the middle of a sentence.
        mid = Counter(b for a, b in zip(tokens, tokens[1:]) if a not in ENDS)
        self.proper = {w for w in self.vocab if mid[w.capitalize()] > mid[w]}
        # The commonest word for every beginning that isn't a word itself.
        self.finish = {}
        for w in self.vocab:
            for n in range(1, len(w)):
                if w[:n] not in self.known:
                    self.finish.setdefault(w[:n], w)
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
        self.rules = {(): ['once', 'once'], (LETTER,): answers(after_unknown)}
        for ctx, c in table[1].items():
            self.rules[ctx] = [a or 'the' for a in answers(c)]
        spent = 2 * len(self.rules)
        wanted = [(sum(c.values()), ctx, c) for n in range(2, MAX_CTX + 1) for ctx, c in table[n].items()]
        wanted = [x for x in wanted if x[0] >= 3]
        wanted.sort(key=lambda x: (-x[0], len(x[1]), x[1]))
        for _, ctx, c in wanted:
            old = [self.predict(ctx[1:], q) for q in (NEXT, NEXT_WORD)]
            new = [a or b for a, b in zip(answers(c), old)]
            extra = sum(a != b for a, b in zip(new, old))
            if extra and spent + extra <= RULES:
                self.rules[ctx] = new
                spent += extra

    def predict(self, ctx, question):
        for n in range(min(MAX_CTX, len(ctx)), -1, -1):
            hit = self.rules.get(tuple(ctx[len(ctx) - n :]))
            if hit:
                return hit[question]

    def spell(self, w, ctx):
        """The word as it should look after ctx."""
        return w.capitalize() if w in self.proper or not ctx or ctx[-1] in ENDS else w

    def needed(self):
        """Every (context, question, answer) that needs a rule of its own in the font."""
        for ctx, both in self.rules.items():
            for q, w in enumerate(both):
                if len(ctx) < 2 or self.predict(ctx[1:], q) != w:
                    yield ctx, q, w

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
            if not (guess.startswith(start.lower()) and len(guess) > len(start)):
                guess = None if last != LETTER else self.finish.get(start.lower())
                if not guess and last == LETTER:
                    return []
            words.append(guess or last)
            if guess:
                out.append((guess, start + guess[len(start) :], len(start)))
        if not count:
            return []
        while words and len(out) < count:
            w = self.predict(tail(), NEXT)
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
    def record(index):
        r = ot.SubstLookupRecord()
        r.SequenceIndex, r.LookupListIndex = 0, index
        return r

    def model(self, rows, forms, markers):
        """A block of the model's rules. Words are numbered so that every picture of a word counts as the same word."""
        st = ot.ChainContextSubst()
        st.Format = 2
        st.Coverage = self.coverage(markers)
        number = {}
        for _, ctx, _, _ in rows:
            for w in ctx:
                number.setdefault(w, len(number) + 1)
        st.BacktrackClassDef, st.InputClassDef, st.LookAheadClassDef = ot.ClassDef(), ot.ClassDef(), ot.ClassDef()
        st.BacktrackClassDef.classDefs = {g: n for w, n in number.items() for g in forms[w]}
        st.InputClassDef.classDefs = {m: q + 1 for q, m in enumerate(markers)}
        st.LookAheadClassDef.classDefs = {}
        st.ChainSubClassSet = [None]
        for q in range(len(markers)):
            s = ot.ChainSubClassSet()
            s.ChainSubClassRule = []
            for _, ctx, question, then in rows:
                if question != q:
                    continue
                r = ot.ChainSubClassRule()
                r.Backtrack = [number[w] for w in reversed(ctx)]  # nearest word first
                r.Input, r.LookAhead, r.SubstLookupRecord = [], [], [self.record(then)]
                r.BacktrackGlyphCount, r.InputGlyphCount = len(ctx), 1
                r.LookAheadGlyphCount, r.SubstCount = 0, 1
                s.ChainSubClassRule.append(r)
            s.ChainSubClassRuleCount = len(s.ChainSubClassRule)
            st.ChainSubClassSet.append(s if s.ChainSubClassRule else None)
        st.ChainSubClassSetCount = len(st.ChainSubClassSet)
        return st


def share(data, original, copy):
    """Points one lookup's subtables at another's, in the finished GSUB bytes. The model runs twice, and this way it is
    only in the file once."""
    data = bytearray(data)
    u16 = lambda at: struct.unpack_from('>H', data, at)[0]
    base = u16(8)

    def places(index):
        at = base + u16(base + 2 + 2 * index)
        return [at + u16(at + 6 + 2 * i) for i in range(u16(at + 4))]

    for a, b in zip(places(original), places(copy), strict=True):
        target = a + struct.unpack_from('>I', data, a + 4)[0]
        assert target > b
        struct.pack_into('>HI', data, b + 2, u16(a + 2), target - b)
    return bytes(data)


# ---- The font -------------------------------------------------------------------------------------------------------


def build(model, base):
    # Inter at its display size, which is as close to Helvetica as an open font gets. Latin only, no features. The thin
    # one is for the ghosts.
    font = instantiateVariableFont(TTFont(base), {'opsz': 32, 'wght': 400})
    thin = instantiateVariableFont(TTFont(base), {'opsz': 32, 'wght': 200})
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
        """A glyph made of letters set side by side: typed ones first, then thin slanted ones that take up no room.
        Returns how far right the last one reaches."""
        g, x, width = Glyph(), indent, 0
        g.numberOfContours, g.components = (-1, []) if typed or ghost else (0, [])
        for part in [*typed, *(p + '.thin' for p in ghost)]:
            c = GlyphComponent()
            c.glyphName, c.x, c.y, c.flags = part, x, 0, 0x4
            x += hmtx[part][0]
            if part.endswith('.thin'):
                c.transform = [[1, 0], [0.2, 1]]
            else:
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
    outlines = thin.getGlyphSet()
    for g in plain + marks:
        shape, pen = DecomposingRecordingPen(outlines), TTGlyphPen(None)
        outlines[g].draw(shape)
        shape.replay(pen)
        glyf.glyphs[g + '.thin'] = pen.glyph()
        glyf.glyphs[g + '.thin'].recalcBounds(glyf)
        hmtx[g + '.thin'] = (thin['hmtx'][g][0], glyf.glyphs[g + '.thin'].xMin)
        names.append(g + '.thin')
    # Invisible questions for the model: what comes next, which word is being typed, and (after a finished word) next.
    ask, ask_word, ask_later = 'ask', 'ask.word', 'ask.later'
    for g in (ask, ask_word, ask_later):
        add(g)

    # What the model can answer decides which pictures are needed.
    rows = [(ctx, q, w, model.spell(w, ctx) if ctx else w) for ctx, q, w in model.needed()]
    shown = {(w, look) for _, q, w, look in rows if q == NEXT}
    guessed = {w for _, q, w, _ in rows if q == NEXT_WORD}
    finishable = guessed | set(model.finish.values())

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
            if (w, look) in shown:
                ghost_end[look + '.ghost'] = add(look + '.ghost', ghost=seq, indent=hmtx[space][0])
                private.append(look + '.ghost')
            if w in finishable:
                for n in range(1, min(len(seq), LONGEST)):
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
    insert = rules.expand({g + t: [ask_word, g + t] for g in plain for t in ('.s', '.y')})
    done = typed + marks + ends + alones
    follow = rules.expand({g: [g, ask] for g in done})
    follow_partial = rules.expand({g: [g, ask_later] for g in partial_end})
    say = {}
    for _, _, w, look in rows:
        if (w, look) not in say:
            swaps = {}
            if w in guessed:
                swaps[ask_word] = w + '.guess'
            if (w, look) in shown:
                swaps[ask] = PUNCT[w] + '.hint' if w in PUNCT else look + '.ghost'
            say[w, look] = rules.swap(swaps)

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
    for ctx, q, w, look in rows:
        by_last[ctx[-1] if ctx else ''].append((-len(ctx), ctx, q, say[w, look]))
    chunks = [[]]
    for w in [*(w for w in by_last if w), '']:
        block = sorted(by_last[w])  # longest context first
        for i in range(0, len(block), 1800):  # every subtable must stay under 64 KB
            if len(chunks[-1]) + len(block[i : i + 1800]) > 1800:
                chunks.append([])
            chunks[-1] += block[i : i + 1800]
    think = rules.add(6, [rules.model(c, forms, [ask, ask_word]) for c in chunks], skip_spaces=True)
    run.append(think)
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
    # Ask what comes next, once for every word to show. A half-typed word already used one up.
    nothing_after = [rules.when([], done, [names]), rules.when([], done, [], follow)]
    after_whole = rules.add(6, nothing_after, skip_spaces=True)
    after_partial = rules.add(6, [rules.when([], partial_end, [], follow_partial)])
    repeat = {
        n: rules.expand({ask: [ask] * n, ask_later: [ask] * (n - 1)}) for n in range(2, MAX_WORDS + 1)
    }  # fmt: skip
    # The model again. It goes left to right and sees its own answers, so each ghost knows about the ones before it.
    again = rules.add(1, [stand_in(g) for g in names[: len(chunks)]], skip_spaces=True)
    # Every glyph "depends" on the one before it. This swaps nothing, but it marks the whole line as one piece, so an app
    # that saves time by reshaping only what changed has to start again from the first word.
    tie = rules.add(6, [rules.when([names], names, [])])

    lists = {0: [tie], 1: [*run, after_whole, again, tie]}
    for n in range(2, MAX_WORDS + 1):
        lists[n] = [*run, after_whole, after_partial, repeat[n], again, tie]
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
        old = {1: NAME, 3: f'{NAME} 2.0', 4: NAME, 6: NAME.replace(' ', '') + '-Regular', 16: NAME}.get(n.nameID)
        if old:
            n.string = old
    axis = ('WRDS', 0, 1, MAX_WORDS, 'Words ahead')
    fb = FontBuilder(font=font)
    fb.setupFvar([axis], [])
    fb.setupGvar({g: [] for g in names})  # the outlines never change, only the rules
    fb.setupStat([dict(tag='WRDS', name='Words ahead', values=[dict(value=1, name='One', flags=2)])])
    return font, len(rows), private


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
    corpus, base, out = sys.argv[1:4]
    import uharfbuzz as hb

    tokens = tokenize(open(corpus, encoding='utf-8').read())
    cut = len(tokens) * 19 // 20
    model = Model(tokens[:cut])
    held = [t.lower() if t.lower() in model.known else LETTER for t in tokens[cut:]]
    tries = [(held[max(0, i - MAX_CTX) : i], held[i]) for i in range(MAX_CTX, len(held))]
    tries = [(c, w) for c, w in tries if LETTER not in c]
    right = sum(model.predict(c, NEXT) == w for c, w in tries) / len(tries)
    font, rules, private = build(model, base)
    path = f'{out}/LLMSans.ttf'
    font.save(path)
    print(f'{cut:,} words read, {rules:,} rules, {len(font.getGlyphOrder()):,} glyphs, next word right {right:.1%}')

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
    for i in range(400):
        words = tokens[cut + i * 487 : cut + i * 487 + 3 + i % 4]
        text = re.sub(r' ([.,!?])', r'\1', ' '.join(words))
        prompts.append(text if i % 3 else text[: -1 - i % 2] if len(words[-1]) > 3 else text + ' ')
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
