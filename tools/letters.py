"""Draws the letters of LLM Sans: Roboto Flex, with a slider that turns it into Roboto Serif.

Those are two separate fonts, and nothing says which point on one letter goes with which point on the other. So this traces
each letter's edge as a row of closely spaced points, pairs the rows up by where the points are and which way the edge is
heading, and keeps the pairs. After that a slider just moves every point toward its partner.

Used by make_font.py. All positions are in 2048 units to the em, and all slider positions are "normalized": 0 is the
default, 1 the top and -1 the bottom.
"""

import itertools
import math

import numpy as np
from numba import njit
from fontTools.pens.basePen import BasePen
from fontTools.ttLib import TTFont
from shapely import Polygon, box, constrained_delaunay_triangles
from shapely.geometry.polygon import orient

CURVE, LINE = 6, 4  # points per curve and per straight line
OPTICAL = 48  # both fonts are drawn a bit differently for every size; this is the size to copy
REDRAWN = 'Q$'  # the serif one is built too differently to turn into nicely, so it swaps halfway
STEP = 45  # longest gap between points on a straight edge
CORNER = 130  # how much of the straight edge next to a corner counts as the corner
SLANT = math.tan(math.radians(12))
# Every letter is drawn at all of these, first as a sans and then as a serif.
WEIGHTS_AND_WIDTHS = list(itertools.product((0, -1, 1), (0, -1, 1)))
# See-through letters are cut into diagonal slivers this far apart. INK is how much of each is left, at the bottom, default
# and top of its slider.
PITCH, INK = 52, (0.12, 0.45, 1)


class Tracer(BasePen):
    def __init__(self, glyphs):
        super().__init__(glyphs)
        self.rings = []

    def _moveTo(self, p):
        self.rings.append([p])

    def _lineTo(self, p):
        a = self.rings[-1][-1]
        self.rings[-1] += [tuple(x + (y - x) * i / LINE for x, y in zip(a, p)) for i in range(1, LINE + 1)]

    def _qCurveToOne(self, c, p):
        a = self.rings[-1][-1]
        for t in (i / CURVE for i in range(1, CURVE + 1)):
            self.rings[-1].append(tuple((1 - t) ** 2 * x + 2 * t * (1 - t) * y + t * t * z for x, y, z in zip(a, c, p)))

    def _closePath(self):
        if self.rings[-1][0] != self.rings[-1][-1]:
            self._lineTo(self.rings[-1][0])


def area(ring):
    x, y = np.asarray(ring).T
    return (x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2


class Face:
    """One of the source fonts. `where` turns a normalized weight and width into that font's own sliders."""

    def __init__(self, path, where):
        self.font = TTFont(path)
        self.scale = 2048 / self.font['head'].unitsPerEm
        self.cmap, self.where, self.sets = self.font.getBestCmap(), where, {}

    def trace(self, code, weight=0, width=0):
        spot = self.where(weight, width)
        key = tuple(sorted(spot.items()))
        if key not in self.sets:
            self.sets[key] = self.font.getGlyphSet(location=spot) if spot else self.font.getGlyphSet()
        glyph, pen = self.sets[key][self.cmap[code]], Tracer(self.sets[key])
        glyph.draw(pen)
        return [np.array(r[:-1]) * self.scale for r in pen.rings if len(r) > 3], glyph.width * self.scale

    def edges(self, code):
        """The visible edge of a letter, with overlapping pieces merged. Each point is written as where it sits on the
        original outlines, so the same point can be found at any other weight and width."""
        rings, _ = self.trace(code)
        shapes = [Polygon(r).buffer(0) for r in rings]
        # Biggest first, so the c goes back into the hole of a copyright sign.
        order, shape = sorted(range(len(rings)), key=lambda i: -shapes[i].area), Polygon()
        for n, i in enumerate(order):
            backwards = area(rings[i]) * area(rings[order[0]]) < 0
            if backwards and any(shapes[k].contains(shapes[i].representative_point()) for k in order[:n]):
                shape = shape - shapes[i]
            else:
                shape = shape | shapes[i]
        known = {(round(x, 3), round(y, 3)): ((i, j, 0.0),) for i, r in enumerate(rings) for j, (x, y) in enumerate(r)}
        out = []
        for piece in getattr(shape, 'geoms', [shape]):
            piece = orient(piece, -1)
            for edge in (piece.exterior, *piece.interiors):
                ring = [
                    known.get((round(x, 3), round(y, 3))) or locate(rings, (x, y)) for x, y in list(edge.coords)[:-1]
                ]
                ring = [p for p in ring if p]
                if len(ring) > 2 and Polygon(edge).area > 30:
                    out.append(fill_in(ring, [spot(rings, p) for p in ring]))
        return out

    def place(self, code, edges, weight=0, width=0):
        rings, advance = self.trace(code, weight, width)
        return [settle(rings, ring) for ring in edges], advance


def locate(rings, point, near=0.5):
    """Which edges a point is on: (ring, edge, how far along)."""
    hits = []
    for i, a in enumerate(rings):
        d = np.roll(a, -1, 0) - a
        t = np.clip(((point - a) * d).sum(1) / np.maximum((d * d).sum(1), 1e-9), 0, 1)
        off = np.hypot(*(a + d * t[:, None] - point).T)
        mine = []
        for j in np.argsort(off):
            if off[j] >= near:
                break
            # An outline can cross itself (the bar of the e runs into its own bowl), so one ring can count twice.
            if all(min((j - k) % len(a), (k - j) % len(a)) > 2 for _, k, _ in mine):
                mine.append((i, int(j), float(t[j])))
        hits += mine
    return tuple(hits[:2])


def spot(rings, place):
    """Where a place is. Usually it's on one edge. Where two pieces of a letter overlap it's where their edges cross, and in
    the middle of a long straight edge it's partway between two other places."""
    if place[0] == 'between':
        _, a, b, t = place
        return spot(rings, a) * (1 - t) + spot(rings, b) * t
    if place[0] == 'meet':
        return meet(*(spot(rings, p) for p in place[1:]))
    if len(place) == 1:
        i, j, t = place[0]
        a = rings[i][j]
        return a + (rings[i][(j + 1) % len(rings[i])] - a) * t if t else a
    ends = [(rings[i][j], rings[i][(j + 1) % len(rings[i])], t) for i, j, t in place]
    middle = np.mean([a * (1 - t) + b * t for a, b, t in ends], 0)
    if len(ends) == 2:
        (a, b, _), (c, d, _) = ends
        u, v = b - a, d - c
        cross = u[0] * v[1] - u[1] * v[0]
        if abs(cross) > 0.05 * np.hypot(*u) * np.hypot(*v):
            hit = a + u * ((c - a)[0] * v[1] - (c - a)[1] * v[0]) / cross
            if np.hypot(*(hit - middle)) < 250:
                return hit
    return middle


def ahead(rings, i, a, b):
    """How far it is from a to b along outline i, going the short way round."""
    n = len(rings[i])
    return (b - a + n / 2) % n - n / 2


def along(rings, place):
    """Which outline a place is on, and how far along it. None if it's on two at once."""
    if place[0] == 'between':
        a, b = along(rings, place[1]), along(rings, place[2])
        if a and b and a[0] == b[0] and abs(ahead(rings, a[0], a[1], b[1])) < 12:
            return a[0], a[1] + ahead(rings, a[0], a[1], b[1]) * place[3]
        return None
    if place[0] == 'meet':
        return None
    return (place[0][0], place[0][1] + place[0][2]) if len(place) == 1 else None


def crossing(rings, place, reach=10):
    """Where two outlines cross, looking a little way along both. Gives the point and how far along each one it is."""
    (i, j, t), (k, m, u) = place
    best = None
    for da in range(-reach, reach + 1):
        a, b = rings[i][(j + da) % len(rings[i])], rings[i][(j + da + 1) % len(rings[i])]
        for db in range(-reach, reach + 1):
            if i == k and abs((j + da) - (m + db)) < 2:
                continue
            c, d = rings[k][(m + db) % len(rings[k])], rings[k][(m + db + 1) % len(rings[k])]
            ux, uy, vx, vy, wx, wy = b[0] - a[0], b[1] - a[1], d[0] - c[0], d[1] - c[1], c[0] - a[0], c[1] - a[1]
            cross = ux * vy - uy * vx
            if abs(cross) < 1e-6:
                continue
            p, q = (wx * vy - wy * vx) / cross, (wx * uy - wy * ux) / cross
            if -0.001 <= p <= 1.001 and -0.001 <= q <= 1.001:
                price = abs(da + p - t) + abs(db + q - u)
                if best is None or price < best[0]:
                    best = price, a + (b - a) * p, (i, j + da + p), (k, m + db + q)
    return best and best[1:]


def settle(rings, ring):
    """Finds every point of a ring at one weight and width.

    Where two strokes overlap, the spot where their edges cross slides along them as the weight changes. Points it slides past
    are hidden inside the other stroke now, so they are pulled back to the crossing. Otherwise they make a blot there."""
    points = np.array([spot(rings, p) for p in ring])
    n = len(ring)
    for x, place in enumerate(ring):
        if place[0] in ('between', 'meet') or len(place) != 2:
            continue
        found = crossing(rings, place)
        if not found:
            continue
        points[x] = found[0]
        for step in (-1, 1):
            first = along(rings, ring[(x + step) % n])
            if not first and ring[(x + step) % n][0] == 'between':  # the other end of a straight stretch
                first = along(rings, ring[(x + step) % n][2 if step > 0 else 1])
            if not first:
                continue
            # Which of the two outlines this side of the crossing runs along.
            sides = [(i, j + t, now) for (i, j, t), now in zip(place, found[1:]) if i == first[0]]
            if not sides:
                continue
            _, before, now = min(sides, key=lambda side: abs(ahead(rings, first[0], side[1], first[1])))
            way = np.sign(ahead(rings, first[0], before, first[1]))
            for k in range(1, min(40, n // 2)):
                here = along(rings, ring[(x + step * k) % n])
                if not here and ring[(x + step * k) % n][0] == 'between':
                    continue
                if not here or here[0] != first[0] or ahead(rings, first[0], now[1], here[1]) * way > 0:
                    break
                points[(x + step * k) % n] = found[0]
    return points


def fill_in(ring, points):
    """Adds places along long edges, so there is always something close by to pair with."""
    out = []
    for k, place in enumerate(ring):
        out.append(place)
        after = (k + 1) % len(ring)
        extra = int(np.hypot(*(points[after] - points[k])) / STEP)
        out += [('between', place, ring[after], n / (extra + 1)) for n in range(1, extra + 1)]
    return out


def corners(ring):
    """For every point, the corner it belongs to: itself, or the corner at the end of its straight edge if that's close.

    A serif has to grow out of one exact spot. If its points were paired with a stretch of the stem, it would start out as
    tall as that stretch, and a hairline letter would get boots."""
    n = len(ring)
    on = np.roll(ring, -1, 0) - ring
    heading = np.arctan2(on[:, 1], on[:, 0])
    turn = np.abs((heading - np.roll(heading, 1) + np.pi) % (2 * np.pi) - np.pi)
    sharp, home = np.flatnonzero(turn > 0.6), np.arange(n)
    for c in sharp:
        for step in (1, -1):
            run, k = [], c + step
            while turn[k % n] < 0.02 and len(run) < n:
                run.append(k % n)
                k += step
            size = np.hypot(*(ring[k % n] - ring[c]))
            for q in run:
                if np.hypot(*(ring[q] - ring[c])) < min(CORNER, 0.45 * size):
                    home[q] = c
    return home


def join_k(rings, points):
    """Roboto Serif's K is a stem and a chevron that don't touch. Everyone else's arm runs down into the stem, and a gap can't
    open up gradually without looking torn. So this makes the serif's arm longer, until it meets the stem like the others."""
    stem, arms = sorted((i for i, r in enumerate(points) if area(r) < 0), key=lambda i: points[i][:, 0].mean())
    a, b, pa, pb = rings[stem], rings[arms], points[stem], points[arms]
    # The chevron, starting where its blunt tip turns into the arm. The points of the tip itself are dropped.
    j = int(pb[:, 0].argmin())
    while pb[j % len(b)][0] < pb[:, 0].min() + 1:
        j += 1
    j %= len(b)
    b, pb = b[j:] + b[:j], np.roll(pb, -j, 0)
    while pb[len(b) - 1][0] < pb[:, 0].min() + 1:
        b, pb = b[:-1], pb[:-1]
    way, turn = np.roll(pb, -1, 0) - pb, pb - np.roll(pb, 1, 0)
    inward = turn[:, 0] * way[:, 1] - turn[:, 1] * way[:, 0] > 0.3 * np.hypot(*way.T) * np.hypot(*turn.T)
    c = min(np.flatnonzero(inward), key=lambda k: np.hypot(*(pb[k] - pb[0])))  # the crook between arm and leg
    # The stem's right side, which runs downwards.
    down = np.roll(pa, -1, 0) - pa
    side = np.flatnonzero((np.abs(down[:, 0]) < 1) & (down[:, 1] < -5) & (pa[:, 0] > pa[:, 0].mean()))
    side = side[np.abs(pa[side, 0] - np.median(pa[side, 0])) < 1]
    top, low = side[pa[side, 1].argmax()], (side[pa[side, 1].argmin()] + 1) % len(a)
    wall = a[top], a[low]
    tip = [('meet', b[0], b[1], *wall)]
    under = [('meet', b[c - 1], b[c], b[-2], b[-1]), ('meet', b[c - 1], b[c], *wall)]
    height = meet(pb[c - 1], pb[c], pb[-2], pb[-1])[1]
    while pb[len(b) - 1][1] > height - 5:
        b, pb = b[:-1], pb[:-1]
    one = [a[(low + k) % len(a)] for k in range((top - low) % len(a) + 1)] + tip + b + under
    return [one, *(r for k, r in enumerate(rings) if k not in (stem, arms))]


def meet(a, b, c, d):
    """Where the line through a and b crosses the line through c and d."""
    u, v, w = b - a, d - c, c - a
    return a + u * (w[0] * v[1] - w[1] * v[0]) / (u[0] * v[1] - u[1] * v[0])


def describe(ring, low, size):
    """Where each point is, as a fraction of the letter, and which way the edge is heading."""
    back, on = ring - np.roll(ring, 1, 0), np.roll(ring, -1, 0) - ring
    unit = lambda v: v / np.maximum(np.hypot(*v.T), 1e-9)[:, None]
    return (ring - low) / size, unit(unit(back) + unit(on))


def match(a, b, box_a, box_b):
    """Walks both rings at once and pairs the points up, at the lowest total cost. Returns pairs of positions."""
    (pa, ta), (pb, tb) = describe(a, *box_a), describe(b, *box_b)
    cost = ((pa[:, None] - pb[None]) ** 2).sum(2) * 6 + (1 - ta @ tb.T) * 0.1
    n, m, best, home = len(a), len(b), None, corners(a)
    # The middle of a straight stroke only pairs with edge that runs the same way. Serifs and round ends go to the corners.
    straight = np.abs(ta - np.roll(ta, 1, 0)).sum(1) + np.abs(ta - np.roll(ta, -1, 0)).sum(1) < 0.02
    cost += (straight & (home == np.arange(n)))[:, None] * np.maximum(1 - ta @ tb.T - 0.02, 0) * 2
    for i0 in (0, n // 3, 2 * n // 3):
        for j0 in np.argsort(cost[i0])[:4]:
            c = np.roll(cost, (-i0, -j0), (0, 1))
            price, path = walk(np.pad(c, ((0, 1), (0, 1)), 'wrap'))
            if best is None or price < best[0]:
                best = price, [(int(home[(i + i0) % n]), int((j + j0) % m)) for i, j in path]
    return best[1]


@njit
def walk(cost, wait=0.004):
    """The cheapest way through a grid from one corner to the other. `wait` is the price of one side standing still."""
    n, m = cost.shape
    total = np.full((n, m), np.inf)
    for i in range(n):
        for j in range(m):
            before = 0.0 if i == j == 0 else np.inf
            if i and j:
                before = total[i - 1, j - 1]
            if i:
                before = min(before, total[i - 1, j] + wait)
            if j:
                before = min(before, total[i, j - 1] + wait)
            total[i, j] = cost[i, j] + before
    i, j, path = n - 1, m - 1, []
    while i or j:
        path.append((i, j))
        both = total[i - 1, j - 1] if i and j else np.inf
        up = total[i - 1, j] if i else np.inf
        back = total[i, j - 1] if j else np.inf
        if both <= up and both <= back:
            i, j = i - 1, j - 1
        elif up <= back:
            i -= 1
        else:
            j -= 1
    return total[-1, -1], path[::-1]


def bounds(rings):
    points = np.vstack(rings)
    return points.min(0), np.maximum(np.ptp(points, 0), 1)


def partners(a, b):
    """For every ring of a letter, its ring in another font and the point pairs. None if the letters are built differently,
    like a one-storey and a two-storey g."""
    if sorted(area(r) < 0 for r in a) != sorted(area(r) < 0 for r in b):
        return None
    box_a, box_b, left, out = bounds(a), bounds(b), list(range(len(b))), {}
    for i in sorted(range(len(a)), key=lambda i: -abs(area(a[i]))):
        middle = (a[i].mean(0) - box_a[0]) / box_a[1]
        same = [j for j in left if (area(b[j]) < 0) == (area(a[i]) < 0)]
        j = min(same, key=lambda j: np.hypot(*(middle - (b[j].mean(0) - box_b[0]) / box_b[1])))
        left.remove(j)
        out[i] = j, match(a[i], b[j], box_a, box_b)
    return out


class Letter:
    """A glyph at every slider position it was drawn for: `masters` is a list of (position, rings, width)."""

    def __init__(self, masters):
        self.masters = masters

    def tidy(self):
        """Drops points that sit on a straight line at every position."""
        keeps = []
        for r in range(len(self.masters[0][1])):
            stack = np.stack([m[1][r] for m in self.masters])
            keep = [0]
            for k in range(1, stack.shape[1]):
                a, p, b = stack[:, keep[-1]], stack[:, k], stack[:, (k + 1) % stack.shape[1]]
                u, v = p - a, b - a
                off = np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]) / np.maximum(np.hypot(*v.T), 1)
                if (off > 0.8).any():
                    keep.append(k)
            keeps.append(keep)
        self.masters = [(at, [r[keep] for r, keep in zip(rings, keeps)], wide) for at, rings, wide in self.masters]
        return self

    def smooth(self):
        """For every ring, which points are part of a curve. A font can round those off, so big letters don't look faceted.
        A point is a corner if it's a corner at any position, or where a short edge meets a long one."""
        out = []
        for r in range(len(self.masters[0][1])):
            stack = np.stack([m[1][r] for m in self.masters])
            back, on = stack - np.roll(stack, 1, 1), np.roll(stack, -1, 1) - stack
            a, b = np.hypot(*back.transpose(2, 0, 1)), np.hypot(*on.transpose(2, 0, 1))
            turn = np.arccos(np.clip((back * on).sum(2) / np.maximum(a * b, 1e-9), -1, 1))
            sharp = (np.minimum(a, b) > 3) & ((turn > 0.5) | (np.maximum(a, b) > 4 * np.minimum(a, b)))
            out.append(~sharp.any(0))
        return out


class Letters:
    def __init__(self, folder):
        self.sans = Face(
            f'{folder}/RobotoFlex.ttf',
            lambda w, d: {'opsz': OPTICAL, 'wght': (400, 1000, 100)[w], 'wdth': (100, 151, 25)[d]},
        )
        self.serif = Face(
            f'{folder}/RobotoSerif.ttf',
            lambda w, d: {'opsz': OPTICAL, 'wght': (400, 900, 100)[w], 'wdth': (100, 150, 50)[d]},
        )

    def draw(self, code):
        """Returns the letter, and if it can't turn into its serif version gradually, that one as well."""
        sans, serif = self.sans, self.serif
        edges = sans.edges(code)
        plain = [sans.place(code, edges, w, d) for w, d in WEIGHTS_AND_WIDTHS]
        if code not in serif.cmap:
            return finish(plain, plain), None
        if not edges:
            return finish(plain, [([], serif.trace(code, w, d)[1]) for w, d in WEIGHTS_AND_WIDTHS]), None
        theirs = serif.edges(code)
        if chr(code) in 'Kk':
            joined = join_k(theirs, serif.place(code, theirs)[0])
            rings, _ = serif.trace(code)
            theirs = [fill_in(q, [spot(rings, p) for p in q]) for q in joined]
        fancy = [serif.place(code, theirs, w, d) for w, d in WEIGHTS_AND_WIDTHS]
        base = plain[0][0]
        pairs = partners(base, fancy[0][0])
        if not pairs or chr(code) in REDRAWN:
            # Nothing to pair up, so leave overlapping strokes overlapping, like the originals. Merging them can leave nicks.
            plain, fancy = ([face.trace(code, w, d) for w, d in WEIGHTS_AND_WIDTHS] for face in (sans, serif))
            return finish(plain, plain), finish(fancy, fancy)
        # Repeat a sans point as often as it has partners.
        rows = []
        for r, ring in enumerate(edges):
            j, both = pairs[r]
            hits, home = [[] for _ in ring], corners(base[r])
            # The walk starts partway round, so the first point's partners can be split between both ends.
            split = next((n for n, (i, _) in enumerate(both) if i != both[0][0]), 0)
            for i, k in both[split:] + both[:split]:
                hits[i].append(k)
            rows.append((r, j, *np.array([(i, k) for i in range(len(ring)) if home[i] == i for k in hits[i]]).T))
        plain = [([rings[r][mine] for r, _, mine, _ in rows], wide) for rings, wide in plain]
        fancy = [([rings[j][their] for _, j, _, their in rows], wide) for rings, wide in fancy]
        return finish(plain, fancy), None


def finish(plain, fancy):
    masters = []
    for serif, drawings in enumerate((plain, fancy)):
        for (w, d), (rings, wide) in zip(WEIGHTS_AND_WIDTHS, drawings):
            at = {k: v for k, v in (('wght', w), ('wdth', d), ('SERF', serif)) if v}
            masters.append((at, [r.copy() for r in rings], wide))
    # Slanted at every one of them. A point's height changes with weight and serif, and how far it leans goes by its height.
    return Letter(
        masters + [({**at, 'slnt': -1}, [lean(r) for r in rings], wide) for at, rings, wide in masters]
    ).tidy()


def lean(ring):
    return np.column_stack([ring[:, 0] + ring[:, 1] * SLANT, ring[:, 1]])


def mesh(rings):
    """Divides a letter into triangles whose corners are all on its edge. Each corner is written as a place on that edge."""
    where = {tuple(p.round(3)): ((i, j, 0.0),) for i, ring in enumerate(rings) for j, p in enumerate(ring)}
    out = []
    for triangle in constrained_delaunay_triangles(solid(rings)).geoms:
        corners = [
            where.get((round(x, 3), round(y, 3))) or locate(rings, (x, y), 5)[:1]
            for x, y in triangle.exterior.coords[:3]
        ]
        if all(corners):
            out.append(corners)
    return out


def solid(rings):
    shape = Polygon()
    for ring in sorted(rings, key=lambda r: -abs(area(r))):
        piece = Polygon(ring).buffer(0)
        shape = shape | piece if area(ring) < 0 else shape - piece
    return shape


def best_mesh(letter):
    """Triangles that suit one weight can fold over or stick out at another. So this makes them at a few different ones, and
    keeps those that cover the letter best at every weight, width and serif."""
    at = {tuple(m[0].items()): m[1] for m in letter.masters}
    light, black = (('wght', -1),), (('wght', 1),)
    serif = (('SERF', 1),)
    best = None
    for a, b, c in ((0, 0, 1), (0, 1, 0), (1, 1, 1), (1, 1, 0), (0, 1, 1), (1, 0, 0), (2, 1, 0)):
        for f in (0.5, 0.15, 0.85):
            keys = (light, a), ((), b), (black, c)
            rings = [
                sum(w * ((1 - f) * at[k][i] + f * at[k + serif][i]) for k, w in keys) / (a + b + c)
                for i in range(len(at[()]))
            ]
            triangles = mesh(rings)
            spill = 0
            for _, drawn, _ in letter.masters[: 2 * len(WEIGHTS_AND_WIDTHS)]:
                p = np.array([[spot(drawn, q) for q in t] for t in triangles])
                u, v = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
                whole = abs(sum(map(area, drawn)))
                spill = max(spill, abs(np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]).sum() / 2 / whole - 1))
            if best is None or spill < best[0]:
                best = spill, triangles
    return best[1]


def with_own_sliders(masters, exact=True):
    """Gives a see-through letter its own weight, width, slant and serif, which add to the main sliders and stop where they
    stop. Weight and width at opposite ends land partway. If it doesn't have to be exact, most mixes with slant are left out."""
    here = masters[0]
    out = [m for m in masters if 'slnt' not in m[0]]
    plain = {tuple(at.items()): (rings, wide) for at, rings, wide in out}

    def partway(end, t):
        return [a + (b - a) * t for a, b in zip(here[1], end[0])], here[2] + (end[1] - here[2]) * t

    for own, ghost, back in (('wght', 'GWGT', 0.5), ('wdth', 'GWDT', -0.32), ('SERF', 'GSRF', 0)):
        high = plain[(own, 1),]
        low = plain.get(((own, -1),), here[1:])
        both = partway(high if back > 0 else low, abs(back))
        out += [({ghost: -1}, *low), ({ghost: 1}, *high), ({own: 1, ghost: 1}, *high), ({own: 1, ghost: -1}, *both)]
        if own != 'SERF':
            out += [({own: -1, ghost: -1}, *low), ({own: -1, ghost: 1}, *both)]
    slanted = []
    for at, rings, wide in out:
        if exact or not at or (len(at) == 1 and not {'wdth', 'GWDT'} & set(at)):
            leaning = [lean(r) for r in rings]
            slanted += [
                ({**at, **way}, leaning, wide) for way in ({'slnt': -1}, {'GSLN': -1}, {'slnt': -1, 'GSLN': -1})
            ]
            slanted.append(({**at, 'slnt': -1, 'GSLN': 1}, rings, wide))
    return out + slanted


def solid_ghost(letter):
    """The whole letter with the ghost's sliders, for apps that can draw it properly see-through."""
    return Letter(with_own_sliders(letter.masters))


def see_through(letter):
    """The letter cut into slivers, for apps that can't. It has one more slider, for ink.

    The letter is divided into triangles whose corners are all on its edge, so the triangles stretch along with it. The lines
    are drawn once, on the heaviest version, where they'd otherwise get too coarse. Where a line crosses the side of a triangle
    it stays the same fraction of the way along that side. That way about the same share of the letter is ink everywhere."""
    drawn = {tuple(at.items()): rings for at, rings, _ in letter.masters}
    # Halfway to the serif letter, so that the serifs get lines too. They fold up to nothing on the sans.
    turn = np.array([[1, 1], [-1, 1]]) / math.sqrt(2)
    turned = [(a + b) / 2 @ turn.T for a, b in zip(drawn[('wght', 1),], drawn[('wght', 1), ('SERF', 1)], strict=True)]
    # Every side of every triangle, by the places at its ends.
    sides = {}
    for triangle in best_mesh(letter) if turned else ():
        for a, b in zip(triangle, triangle[1:] + triangle[:1]):
            a, b = sorted((a, b))
            sides[a, b] = *spot(turned, a), *spot(turned, b)
    keys, sides = list(sides), np.array(list(sides.values())).reshape(-1, 4)

    def crossings(y):
        """Every triangle side that a line crosses, left to right: (x, side, how far along the side)."""
        ax, ay, bx, by = sides.T
        with np.errstate(divide='ignore', invalid='ignore'):
            t = (y - ay) / (by - ay)
        hit = np.flatnonzero((t >= 0) & (t <= 1))
        return sorted((ax[k] + (bx[k] - ax[k]) * t[k], int(k), float(t[k])) for k in hit)

    slivers = []  # each corner is (place, place, how far from one to the other, and the same with least and most ink)
    low, high = (sides[:, 1::2].min(), sides[:, 1::2].max()) if len(sides) else (0, -PITCH)
    for n in range(math.floor(low / PITCH), math.ceil(high / PITCH) + 1):
        bottom, top = n * PITCH, (n + INK[1]) * PITCH
        lines = {y: crossings(y) for y in (bottom, top)}
        cut = solid(turned) & box(-9000, bottom, 9000, top)
        for piece in getattr(cut, 'geoms', [cut]):
            if piece.geom_type != 'Polygon' or piece.area < 15:
                continue
            sliver, edge = [], list(orient(piece, -1).exterior.coords)
            for (x, y), (x2, y2) in zip(edge, edge[1:]):
                line = next((v for v in lines if abs(v - y) < 0.01), None)
                if line is None:  # a corner of the letter itself
                    place = locate(turned, (x, y), 5)[:1]
                    sliver += [(place, place, 0, 0, 0)] if place else []
                    continue
                on = [min(lines[line], key=lambda c: abs(c[0] - x))] if lines[line] else []
                if abs(y2 - y) < 0.01:
                    between = [c for c in lines[line] if min(x, x2) + 0.5 < c[0] < max(x, x2) - 0.5]
                    on += between if x < x2 else between[::-1]
                for _, k, t in on:
                    slide = (0, 0)
                    if line == top:
                        rise = sides[k][3] - sides[k][1]
                        slide = [
                            np.clip(t + (ink - INK[1]) * PITCH / rise, 0, 1) - t if rise else 0 for ink in INK[::2]
                        ]
                    sliver.append((*keys[k], t, *slide))
            if len(sliver) > 2:
                slivers.append(sliver)

    def place(rings, ink=None):
        out = []
        for sliver in slivers:
            ends = np.array([[spot(rings, a), spot(rings, b)] for a, b, *_ in sliver])
            t = np.array([c[2] + (c[ink] if ink else 0) for c in sliver])[:, None]
            out.append(ends[:, 0] * (1 - t) + ends[:, 1] * t)
        return out

    masters = with_own_sliders([(at, place(rings), wide) for at, rings, wide in letter.masters], exact=False)
    _, rings, wide = letter.masters[0]
    return Letter([*masters, *(({'GINK': way}, place(rings, ink), wide) for way, ink in ((-1, 3), (1, 4)))]).tidy()
