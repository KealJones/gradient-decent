"""Bakes counts of which word follows which into a font as contextual rules (font/).

Usage: python3 tools/make_font.py counts fonts test.txt font
Needs: pip install fonttools brotli uharfbuzz numpy numba "shapely>=2.1". `counts` comes from count_words.cpp; `fonts` is a
folder with RobotoFlex.ttf and RobotoSerif.ttf; test.txt is text it never saw, one piece per line. Writes <out>/LLMSans.ttf,
.woff2, test.json, and LLMSansLetters.woff2, which has the letters but no model.

The model: look at the last 1 to 4 words, say the next one. The font: after the last word on a line it draws the words it
expects next, see-through and taking up no room. If the last word is only half typed, it draws the rest of it first.
How many words it shows is a slider in the font, WRDS. The other sliders change the letters, which letters.py draws.

While the model runs, every word is one invisible glyph. The last rule turns the words back into letters, so only the letters
have to know about weight, width and the rest.
"""

import json
import re
import sys
from collections import defaultdict

import numpy as np
from fontTools.colorLib.builder import buildCOLR, buildCPAL
from fontTools.fontBuilder import FontBuilder
from fontTools.otlLib import builder as otl
from fontTools.pens.recordingPen import DecomposingRecordingPen
from fontTools.subset import Subsetter
from fontTools.ttLib import TTFont, newTable
from fontTools.ttLib.tables import otTables as ot
from fontTools.ttLib.tables._c_m_a_p import CmapSubtable
from fontTools.ttLib.tables._g_l_y_f import Glyph, GlyphCoordinates
from fontTools.ttLib.tables.ttProgram import Program
from fontTools.ttLib.tables.TupleVariation import TupleVariation
from fontTools.varLib import featureVars
from fontTools.varLib.builder import buildVarDevTable, buildVarIdxMap
from fontTools.varLib.instancer import instantiateVariableFont
from fontTools.varLib.iup import iup_delta_optimize
from fontTools.varLib.models import VariationModel, normalizeLocation
from fontTools.varLib.varStore import OnlineVarStoreBuilder
from letters import INK, OPTICAL, SLANT, Letters, see_through, solid_ghost

NAME = 'LLM Sans'
RULES = 300_000  # about how many rules it may spend
MAX_CTX = 4  # most words a rule looks back at
MAX_WORDS = 12  # the top of the WRDS axis
LONGEST = 15  # longest half-typed word it will try to finish
ENDS = '.!?'
# The sliders: tag, bottom, default, top, name. The ones in capitals are this font's own. The G ones only move the ghost, and
# they add to the main slider of the same kind, so at 0 the ghost matches what you type.
AXES = [
    ('wght', 100, 400, 1000, 'Weight'),
    ('wdth', 25, 100, 151, 'Width'),
    ('slnt', -12, 0, 0, 'Slant'),
    ('SERF', 0, 0, 100, 'Serif'),
    ('WRDS', 0, 1, MAX_WORDS, 'Words ahead'),
    ('GINK', 0, 50, 100, 'Ghost ink'),
    ('GWGT', -300, 0, 600, 'Ghost weight'),
    ('GWDT', -75, 0, 51, 'Ghost width'),
    ('GSLN', -12, 0, 12, 'Ghost slant'),
    ('GSRF', -100, 0, 100, 'Ghost serif'),
]
TAGS = [a[0] for a in AXES]
STYLES = {'Thin': 100, 'Light': 300, 'Regular': 400, 'Bold': 700, 'Black': 1000}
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
        for i in range(0, len(items), 1500):
            tables.append(ot.MultipleSubst())
            tables[-1].mapping = dict(items[i : i + 1500])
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


class Drawings:
    """Puts letters from letters.py into the font's outline tables, along with how they change as the sliders move."""

    def __init__(self, font):
        self.glyf, self.hmtx, self.gvar = font['glyf'], font['hmtx'], {}
        self.widths, self.models = {}, {}

    def model(self, letter):
        key = tuple(tuple(sorted(at.items())) for at, _, _ in letter.masters)
        if key not in self.models:
            self.models[key] = VariationModel([at for at, _, _ in letter.masters], TAGS)
        return self.models[key]

    def add(self, name, letter, ghost=False, coarse=False):
        """`coarse` rounds the changes to 6 units, about a 300th of a letter's height, which makes them pack much smaller."""
        model = self.model(letter)
        rings = letter.masters[0][1]
        g = Glyph()
        g.numberOfContours = len(rings)
        ends = [int(n) for n in np.cumsum([len(r) for r in rings]) - 1] if rings else []
        drawn = [np.round(np.vstack(m[1])) if rings else np.zeros((0, 2)) for m in letter.masters]
        if rings:
            curved = np.concatenate(letter.smooth()) if not ghost else np.zeros(len(drawn[0]), bool)
            g.endPtsOfContours, g.program = ends, Program()
            g.program.fromBytecode(b'')
            g.coordinates = GlyphCoordinates([tuple(map(int, p)) for p in drawn[0]])
            g.flags = bytearray(int(not c) for c in curved)
            g.flags[0] |= 0x40  # says strokes may overlap, or a Mac can leave gaps where they do
        self.glyf.glyphs[name] = g
        g.recalcBounds(self.glyf)
        widths = [round(m[2]) for m in letter.masters]
        self.widths[name] = model, widths
        self.hmtx[name] = (0 if ghost else widths[0], getattr(g, 'xMin', 0))
        # After the outline come four extra points; the second one is where the next letter starts.
        extra = [np.array([[0, 0], [0 if ghost else w, 0], [0, 0], [0, 0]]) for w in widths]
        deltas = model.getDeltas([np.vstack([d, e]) for d, e in zip(drawn, extra)])
        self.gvar[name] = changes = []
        for where, d in list(zip(model.supports, deltas))[1:]:
            d = [tuple(map(int, p)) for p in (np.round(d / 6) * 6 if coarse else np.round(d))]
            if any(p != (0, 0) for p in d):
                least = iup_delta_optimize(
                    d, [*map(tuple, drawn[0]), *map(tuple, extra[0])], ends, tolerance=3 if coarse else 0.5
                )
                changes.append(TupleVariation(where, least if any(p is None for p in least) else d))

    def width(self, name, at):
        """How wide a letter is at some slider position."""
        model, widths = self.widths[name]
        return model.interpolateFromMasters(at, widths)

    def finish(self, font):
        """Writes the tables, and returns a way to make an anchor that moves with a letter's right edge."""
        font['gvar'] = gvar = newTable('gvar')
        gvar.version, gvar.reserved = 1, 0
        gvar.variations = {g: self.gvar.get(g, []) for g in font.getGlyphOrder()}
        stores = []
        for _ in range(2):
            store, places = OnlineVarStoreBuilder(TAGS), {}
            for name, (model, widths) in self.widths.items():
                store.setModel(model)
                places[name] = store.storeMasters(widths)[1]
            stores.append((store.finish(), places))
        (widths, places), (anchors, spots) = stores
        font['HVAR'] = hvar = newTable('HVAR')
        hvar.table = t = ot.HVAR()
        t.Version, t.VarStore, t.LsbMap, t.RsbMap = 0x00010000, widths, None, None
        fixed = 0xFFFFFFFF
        moves = [places.get(g, fixed) if self.hmtx[g][0] else fixed for g in font.getGlyphOrder()]
        t.AdvWidthMap = buildVarIdxMap(moves, font.getGlyphOrder())

        def anchor(name):
            still = spots[name] == fixed
            return otl.buildAnchor(self.widths[name][1][0], 0, deviceX=None if still else buildVarDevTable(spots[name]))

        return anchors, anchor


# ---- The font -------------------------------------------------------------------------------------------------------


def build(model, fonts):
    # Start from Roboto Flex for the measurements, then draw every letter again. Latin only, no features.
    font = TTFont(f'{fonts}/RobotoFlex.ttf')
    font = instantiateVariableFont(font, {**{a.axisTag: a.defaultValue for a in font['fvar'].axes}, 'opsz': OPTICAL})
    keep = Subsetter()
    keep.options.layout_features, keep.options.hinting = [], False
    keep.options.name_IDs, keep.options.notdef_outline = [0, 1, 2, 3, 4, 5, 6, 13, 14], True
    keep.populate(unicodes=[*range(0x20, 0x7F), *range(0xA0, 0x180), *range(0x2010, 0x2027)])
    keep.subset(font)
    for t in ('GSUB', 'GPOS', 'GDEF', 'STAT', 'gasp', 'prep', 'fpgm', 'cvt ', 'avar', 'MVAR', 'HVAR', 'fvar', 'gvar'):
        if t in font:
            del font[t]
    hmtx, cmap, draw = font['hmtx'], font.getBestCmap(), Drawings(font)
    apostrophe, space = cmap[0x27], cmap[0x20]
    names = font.getGlyphOrder()

    def add(name):
        """An invisible glyph with no width."""
        g = Glyph()
        g.numberOfContours = 0
        font['glyf'].glyphs[name], hmtx[name] = g, (0, 0)
        names.append(name)

    # Letters that start a word (.s), end one (.e) or are a whole one (.b), and the same for the last word on the line if
    # nothing follows it (.z, .y). They're notes to later rules.
    plain = [cmap[ord(c)] for c in LETTERS + LETTERS.upper()] + [apostrophe]
    marks = [cmap[ord(p)] for p in PUNCT]
    for tag in ('.s', '.e', '.b', '.z', '.y'):
        for g in plain:
            add(g + tag)
    # The letters themselves, and a see-through copy of those the model uses. A letter whose serif version can't grow out of the
    # sans one has two drawings, and swaps.
    letters_of, gap = Letters(fonts), 'gap.faint'
    swap_typed, swap_ghost = {}, {}

    def add_ghost(name, letter):
        names.extend((name, name + '.solid'))
        draw.add(name, see_through(letter), ghost=True, coarse=True)
        draw.add(name + '.solid', solid_ghost(letter), ghost=True)

    for code, g in sorted(cmap.items()):
        if g in draw.widths:
            continue
        letter, fancy = letters_of.draw(code)
        draw.add(g, letter)
        if fancy:
            names.append(g + '.serif')
            draw.add(g + '.serif', fancy)
            swap_typed[g] = g + '.serif'
        if g in plain + marks:
            add_ghost(g + '.faint', letter)
            if fancy:
                add_ghost(g + '.faint.serif', fancy)
                swap_ghost[g + '.faint'] = g + '.faint.serif'
        if g == space:
            add_ghost(gap, letter)
    faint = [g for g in names if '.faint' in g and not g.endswith('.solid')]
    spelled = {
        g + t: [g] for g in plain for t in ('.s', '.e', '.b', '.z', '.y')
    }  # how each word glyph turns into letters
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
    ghosts, partials = [], []
    for w in model.vocab:
        first = len(names)
        for look in (w, w.capitalize()):
            seq = spell(look)
            add(look + '.typed')
            spelled[look + '.typed'] = seq
            whole[marked(seq, False)] = last_whole[marked(seq, True)] = look + '.typed'
            capital = look != w
            if (w in shown and look == look_of(w)) or (w in shown_after_end and capital):
                add(look + '.ghost')
                spelled[look + '.ghost'] = [gap, *(g + '.faint' for g in seq)]
                ghosts.append(look + '.ghost')
                private.append(look + '.ghost')
            for n in model.endings(w, capital):
                name = f'{look}.{n}'
                add(name)
                spelled[name] = [*seq[:n], *(g + '.faint' for g in seq[n:])]
                partials.append(name)
                partial[w, marked(seq[:n], True)] = name
                private.append(name)
        forms[w] = names[first:]
    for p, g in zip(PUNCT, marks):
        hint = PUNCT[p] + '.hint'
        add(hint)
        spelled[hint] = [g + '.faint']
        ghosts.append(hint)
        private.append(hint)
        forms[p] = [g, hint]
    for w in guessed:
        add(w + '.guess')
    starts, ends, alones = ([g + t for g in plain] for t in ('.s', '.e', '.b'))
    forms[LETTER] = plain + starts + ends + alones
    assert len(names) == len(set(names)) < 65_000, len(names)

    font.setGlyphOrder(names)
    font['glyf'].glyphOrder = names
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
    follow_partial = rules.expand({g: [g, ask_later] for g in partials})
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
    after_partial = rules.add(6, [rules.when([], partials, [], follow_partial)])
    repeat = {
        n: rules.expand({ask: [ask] * n, ask_word: [ask_word] + [ask] * (n - 1), ask_later: [ask] * (n - 1)}) for n in range(2, MAX_WORDS + 1)
    }  # fmt: skip
    # The model again. Going left to right, every word followed by a question answers it, and the answer is a word too, so it
    # answers the next question, and so on.
    every_form = [g for some in forms.values() for g in some]
    answer = rules.add(6, [rules.when([], every_form, [[ask, ask_word]], think)], skip_spaces=True)
    # Words after a full stop get a capital.
    stops = [g for p in ENDS for g in forms[p]]
    small = [w + '.ghost' for w in shown_after_end - model.proper - set(PUNCT)]
    capital = rules.add(6, [rules.when([stops], small, [], capitals)])
    # Every glyph "depends" on the one before it. This swaps nothing, but it marks the whole line as one piece, so an app
    # that saves time by reshaping only what changed has to start again from the first word.
    tie = rules.add(6, [rules.when([names], names, [])])

    # The model is done. Turn the words back into letters.
    unpack = rules.expand(spelled)
    swaps = [rules.swap(swap_typed), rules.swap(swap_ghost), rules.swap({g: g + '.solid' for g in faint if g != gap})]

    lists = {0: [unpack, tie], 1: [*run, after_space, after_whole, answer, capital, unpack, tie]}
    for n in range(2, MAX_WORDS + 1):
        lists[n] = [*run, after_space, after_whole, after_partial, repeat[n], answer, capital, unpack, tie]
    add_features(font, rules.lookups, lists, swaps)
    varying, anchor = draw.finish(font)
    # Spaces and guesses are filed as ligatures so that the model can be told to look past them. Ghosts are marks.
    classes = {
        space: 2,
        **{w + '.guess': 2 for w in guessed},
        **{g: 3 for g in [*ghosts, *faint, *(g + '.solid' for g in faint)]},
    }
    font['GDEF'] = gdef = newTable('GDEF')
    gdef.table = ot.GDEF()
    gdef.table.Version = 0x00010003
    gdef.table.GlyphClassDef = ot.ClassDef()
    gdef.table.GlyphClassDef.classDefs = classes
    gdef.table.AttachList = gdef.table.LigCaretList = gdef.table.MarkAttachClassDef = None
    gdef.table.MarkGlyphSetsDef, gdef.table.VarStore = None, varying
    add_positions(font, {g + s: anchor(g) for g in faint for s in ('', '.solid')}, order)
    add_transparency(font, [g for g in faint if g != 'gap.faint'])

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
        old = {1: NAME, 3: f'{NAME} 4.1', 4: NAME, 6: NAME.replace(' ', '') + '-Regular', 16: NAME}.get(n.nameID)
        if old:
            n.string = old
    owners = 'The Roboto Flex Project Authors (https://github.com/TypeNetwork/Roboto-Flex), Copyright 2020 The Roboto Serif Project'
    font['name'].setName(
        f'Copyright 2017 {owners} Authors (https://github.com/googlefonts/RobotoSerif)', 0, 3, 1, 0x409
    )
    about = (
        'Roboto Flex, with a slider that turns it into Roboto Serif, and a language model that guesses the next words.'
    )
    font['name'].setName(about, 10, 3, 1, 0x409)
    font['OS/2'].usWeightClass, font['OS/2'].usWidthClass = 400, 5
    fb = FontBuilder(font=font)
    base = {a[0]: a[2] for a in AXES}
    fb.setupFvar(
        AXES,
        [
            dict(stylename=f'Serif {n}' if serif else n, location={**base, 'wght': w, 'SERF': serif})
            for serif in (0, 100)
            for n, w in STYLES.items()
        ],
    )
    weights = [dict(value=w, name=n, flags=2 * (w == 400)) for n, w in STYLES.items()]
    fb.setupStat(
        [
            dict(tag=tag, name=name, values=weights if tag == 'wght' else [dict(value=normal, name='Normal', flags=2)])
            for tag, _, normal, _, name in AXES
        ]
    )
    return font, private, spelled, draw, swap_typed


def add_features(font, lookups, lists, swaps):
    """Everything is one feature, calt ("contextual alternates"): on by default, and with it off this is a plain font. The
    WRDS slider picks which list of rules the feature uses, and the serif and ink sliders add the swaps."""
    t = ot.GSUB()
    t.Version = 0x00010001
    t.LookupList = ot.LookupList()
    t.LookupList.Lookup, t.LookupList.LookupCount = lookups, len(lookups)
    typed, ghost, solid = swaps
    serif, ghost_serif, ink = (TAGS.index(t) for t in ('SERF', 'GSRF', 'GINK'))
    # The ghost's serif slider adds to the main one, so there are four ways the two can stand.
    ways = [
        ([(serif, 0, 0.4999), (ghost_serif, 0.5, 1)], [ghost]),
        ([(serif, 0.5, 1), (ghost_serif, -1, -0.5)], [typed]),
        ([(serif, 0.5, 1)], [typed, ghost]),
        ([], []),
    ]
    # With the ink all the way up there's nothing to see through, so use the whole letters, not the ones made of lines.
    ways = [([*more, (ink, 0.98, 1)], [*extra, solid]) for more, extra in ways] + ways
    feature = ot.FeatureRecord()
    feature.FeatureTag, feature.Feature = 'calt', ot.Feature()
    feature.Feature.FeatureParams = None
    feature.Feature.LookupListIndex, feature.Feature.LookupCount = lists[1], len(lists[1])
    t.FeatureList = ot.FeatureList()
    t.FeatureList.FeatureRecord, t.FeatureList.FeatureCount = [feature], 1
    t.ScriptList = scripts([0])
    records = []
    for n, used in lists.items():
        # The axis runs from -1 (0 words) through 0 (1 word) to 1 (the most).
        low, high = (n - 1.5) / (MAX_WORDS - 1), (min(n + 0.499, MAX_WORDS) - 1) / (MAX_WORDS - 1)
        low, high = {0: (-1, -0.5), 1: (-0.4999, high)}.get(n, (low, high))
        for more, extra in ways:
            if n == 1 and not extra:
                continue  # that's the default
            where = [featureVars.buildConditionTable(*c) for c in ((TAGS.index('WRDS'), low, high), *more)]
            swap = featureVars.buildFeatureTableSubstitutionRecord(0, sorted([*used, *extra]))
            records.append(featureVars.buildFeatureVariationRecord(where, [swap]))
    t.FeatureVariations = featureVars.buildFeatureVariations(records)
    font['GSUB'] = newTable('GSUB')
    font['GSUB'].table = t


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


def add_transparency(font, faint):
    """Apps that know the newer kind of colour font (Chrome, Edge, Firefox) get a properly see-through letter: the text's own
    colour, let through by the ink slider. Safari doesn't know it yet, and draws the letter made of slivers."""
    store = OnlineVarStoreBuilder(TAGS)
    store.setModel(VariationModel([{}, {'GINK': -1}, {'GINK': 1}], TAGS))
    low, normal, high = INK
    _, change = store.storeMasters([round(x * 16384) for x in (normal, low, high)])
    text_colour = 0xFFFF
    paint = {
        'Format': ot.PaintFormat.PaintVarSolid,
        'PaletteIndex': text_colour,
        'Alpha': normal,
        'VarIndexBase': change,
    }
    layers = {g: {'Format': ot.PaintFormat.PaintGlyph, 'Glyph': g + '.solid', 'Paint': paint} for g in faint}
    font['COLR'] = buildCOLR(layers, version=1, glyphMap=font.getReverseGlyphMap(), varStore=store.finish())
    font['CPAL'] = buildCPAL([[(0, 0, 0, 1)]])  # the table has to be there, but nothing uses it


def add_positions(font, ends, order):
    """See-through letters have no width, so each has to be hung on the end of the one before it, the way accents stack. `ends`
    has the anchor at the end of each letter."""
    hook = {g: (0, otl.buildAnchor(0, 0)) for g in ends}
    st = otl.buildMarkBasePosSubtable(hook, {g: {0: a} for g, a in ends.items()}, order)
    pos = ot.MarkMarkPos()
    pos.Format, pos.ClassCount = 1, 1
    pos.Mark1Coverage, pos.Mark2Coverage, pos.Mark1Array = st.MarkCoverage, st.BaseCoverage, st.MarkArray
    pos.Mark2Array = ot.Mark2Array()
    pos.Mark2Array.Mark2Record = []
    for b in st.BaseArray.BaseRecord:
        pos.Mark2Array.Mark2Record.append(ot.Mark2Record())
        pos.Mark2Array.Mark2Record[-1].Mark2Anchor = b.BaseAnchor
    pos.Mark2Array.Mark2Count = len(pos.Mark2Array.Mark2Record)
    lk = ot.Lookup()
    lk.LookupType, lk.LookupFlag, lk.SubTable, lk.SubTableCount = 6, 0, [pos], 1
    t = ot.GPOS()
    t.Version = 0x00010000
    t.LookupList = ot.LookupList()
    t.LookupList.Lookup, t.LookupList.LookupCount = [lk], 1
    f = ot.FeatureRecord()
    f.FeatureTag, f.Feature = 'mkmk', ot.Feature()
    f.Feature.FeatureParams, f.Feature.LookupListIndex, f.Feature.LookupCount = None, [0], 1
    t.FeatureList = ot.FeatureList()
    t.FeatureList.FeatureRecord, t.FeatureList.FeatureCount = [f], 1
    t.ScriptList = scripts([0])
    font['GPOS'] = newTable('GPOS')
    font['GPOS'].table = t


def letters_only(path, swaps):
    """The same letters and sliders without the model: a small, quick font for pages that move every letter by itself."""
    font = TTFont(path)
    for t in ('GSUB', 'GPOS', 'GDEF', 'COLR', 'CPAL', 'STAT'):
        del font[t]
    order = font.getGlyphOrder()
    keep = Subsetter()
    keep.options.name_IDs, keep.options.notdef_outline, keep.options.glyph_names = ['*'], True, True
    unicodes = [c for c in font.getBestCmap() if c < FIRST_PRIVATE]
    keep.populate(unicodes=unicodes, gids=list(swaps.values()))
    keep.subset(font)
    font = instantiateVariableFont(font, {a[0]: a[2] for a in AXES[4:]})
    fancy = {order[a]: order[b] for a, b in swaps.items()}  # the file has no glyph names, so these are numbers
    featureVars.addFeatureVariations(font, [([{'SERF': (0.5, 1)}], fancy)], 'rclt')
    for n in font['name'].names:
        if n.nameID in (1, 3, 4, 6, 16):
            n.string = str(n).replace(NAME, f'{NAME} Letters').replace('LLMSans-', 'LLMSansLetters-')
    return font


# ---- The check ------------------------------------------------------------------------------------------------------


def check_slant(path, glyphs, slanted, upright):
    """A slanted letter has to be exactly the upright one, leaning, at any weight, width and serif."""
    font = TTFont(path)
    for at in ({}, {'wght': 1000}, {'wght': 900, 'SERF': 100}, {'wght': 150, 'wdth': 40, 'SERF': 43}):
        shapes = []
        for more in (upright, slanted):
            pens = [DecomposingRecordingPen(glyphs_at := font.getGlyphSet(location={**at, **more})) for _ in glyphs]
            for pen, g in zip(pens, glyphs):
                glyphs_at[font.getGlyphName(g)].draw(pen)
            shapes.append(np.array([p for pen in pens for _, points in pen.value for p in points if p]))
        want = shapes[0] + np.outer(shapes[0][:, 1], (SLANT, 0))
        assert np.abs(want - shapes[1]).max() < 12, (slanted, at, np.abs(want - shapes[1]).max())


def main():
    counts, fonts, test, out = sys.argv[1:5]
    import uharfbuzz as hb

    model = Model(counts)
    lines = open(test, encoding='utf-8').read().splitlines()
    font, private, spelled, draw, swaps = build(model, fonts)
    path = f'{out}/LLMSans.ttf'
    font.save(path)
    small = letters_only(path, {font.getGlyphID(a): font.getGlyphID(b) for a, b in swaps.items()})
    small.flavor = 'woff2'
    small.save(f'{out}/LLMSansLetters.woff2')
    print(f'{sum(map(len, model.rules)):,} rules, {len(font.getGlyphOrder()):,} glyphs')
    print(
        'right on the test text: next word or mark {:.1%}, next word after a space {:.1%}'.format(*model.score(lines))
    )

    # Run text through HarfBuzz (what Chrome uses) and compare the glyphs that come back, and where they land, with what
    # the plain model says.
    names, cmap = font.getGlyphOrder(), font.getBestCmap()
    hb_font = hb.Font(hb.Face(hb.Blob.from_file_path(path)))

    def picture(word, look, start):
        if word in PUNCT:
            return PUNCT[word] + '.hint'
        return f'{look}.{start}' if start else look + '.ghost'

    def drawn(text, at):
        """Every glyph and where it lands."""
        hb_font.set_variations(at)
        buf = hb.Buffer()
        buf.add_str(text)
        buf.guess_segment_properties()
        hb.shape(hb_font, buf)
        pen, found = 0, []
        for i, p in zip(buf.glyph_infos, buf.glyph_positions):
            if not names[i.codepoint].endswith('.guess'):  # a wrong guess stays behind, but it's invisible
                found.append((names[i.codepoint], pen + p.x_offset))
            pen += p.x_advance
        return found, pen

    def expected(text, at):
        """The typed letters one after another, then the ghosts, each starting where the last one ended. A guess at the next
        word starts before a typed space, not after it."""
        spot = normalizeLocation(at, {a[0]: a[1:4] for a in AXES})
        fancy = {'': at.get('SERF', 0) >= 50, '.faint': at.get('SERF', 0) + at.get('GSRF', 0) >= 50}

        def look(g):
            kind = '.faint' if '.faint' in g else ''
            g = g + '.serif' if fancy[kind] and g + '.serif' in draw.widths else g
            return g + '.solid' if kind and at.get('GINK') == 100 and g != 'gap.faint' else g

        ghost = model.ghost(text, at['WRDS'])
        typed = [look(cmap[ord(c)]) for c in text]
        pen, out = 0, []
        for g in typed:
            out.append((g, pen))
            pen += round(draw.width(g, spot))
        last = out.pop() if text.endswith(' ') else None
        end = last[1] if last else pen
        for g in ghost:
            for part in spelled[picture(*g)][g[2] :]:
                out.append((look(part), end))
                end += round(draw.width(look(part), spot))
        return out + ([last] if last else []), pen

    def same(want, got):  # each letter may be off by a unit from rounding
        a, b = want[0], got[0]
        near = all(abs(x - y) <= 1 + n for n, ((_, x), (_, y)) in enumerate(zip(a, b)))
        return [g for g, _ in a] == [g for g, _ in b] and near and abs(want[1] - got[1]) <= 1 + len(a)

    prompts = ['Once upon a time', 'Once upon a', 'The dog', 'the cat ', 'Lily', 'He was very', 'I want to', 'Tom said',
               'Hello, how are ', 'Hello, how are y', 'Hello, how are yo', 'Hello, how are you', 'The dragon', 'My mom',
               'One d', 'The zxqv ', 'The zxqv', "I don't", 'The end.', 'It was ', 'the big red b', 'T', 'O']  # fmt: skip
    pieces = [t for t in map(tokenize, lines) if len(t) > 8]
    for i in range(400):
        words = pieces[i * 7 % len(pieces)][i % 3 : i % 3 + 3 + i % 4]
        text = re.sub(r' ([.,!?])', r'\1', ' '.join(words))
        prompts.append(text if i % 3 else text[: -1 - i % 2].rstrip("'") if len(words[-1]) > 3 else text + ' ')
    wrong = 0
    settings = [
        *({'WRDS': n} for n in (0, 1, 2, 3, MAX_WORDS)),
        {'WRDS': 2, 'wght': 830, 'wdth': 60, 'SERF': 100},
        {'WRDS': 3, 'wght': 100, 'wdth': 151, 'slnt': -12, 'SERF': 30, 'GSRF': 70, 'GWGT': 500},
        {'WRDS': 1, 'wght': 220, 'SERF': 90, 'GSRF': -100, 'GWDT': -60, 'GINK': 80, 'GSLN': 5},
        {'WRDS': 0, 'wght': 1000, 'SERF': 60},
        {'WRDS': 2, 'GINK': 100, 'GSRF': 100, 'slnt': -12, 'GSLN': 12},
    ]
    check_slant(path, [font.getGlyphID(cmap[ord(c)]) for c in 'RagQe&2'], {'slnt': -12}, {})
    whole = [font.getGlyphID(cmap[ord(c)] + '.faint.solid') for c in 'RagQe']
    check_slant(path, whole, {'GSLN': -12}, {})
    check_slant(path, whole, {'slnt': -12, 'GSLN': -12}, {})
    for at in settings:
        for text in prompts:
            want, got = expected(text, at), drawn(text, at)
            if not same(want, got):
                wrong += 1
                if wrong < 9:
                    print('MISMATCH', at, repr(text), '\n  want', want, '\n  got ', got)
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
    for text in prompts[:23]:
        shown = [look[n:] if n else ('' if w in PUNCT else ' ') + look for w, look, n in model.ghost(text, MAX_WORDS)]
        print(f'{text}|{"".join(shown)}')
    print(f'{len(settings) * len(prompts) - wrong} of {len(settings) * len(prompts)} match the plain model')
    assert not wrong
    font.flavor = 'woff2'
    font.save(f'{out}/LLMSans.woff2')


if __name__ == '__main__':
    main()
