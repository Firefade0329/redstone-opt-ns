"""Second model of the Java 1.20-1.21 redstone rules, written apart from this repository's own two.

It was compared with the official servers of 1.20.1, 1.20.4, 1.21.1, 1.21.4 and 1.21.11: the 91 cases in
``data/redstone_cases.json`` in 8 orientations each and 3,000 random lever-driven circuits, every game tick, without
a difference. (That comparison covers this file, not ``src``; ``test_measured_model.py`` ties the two together.)

``World.step(inputs)`` runs the ticks that are due and then changes the inputs. Scheduled ticks are sorted by
(priority, booking order), there is one pending tick per block, inputs are read again when the tick runs, and block
updates are handled depth first. ``dir`` of a repeater or comparator is its output direction; a torch hangs on
``pos - dir``.
"""
import random

VEC = {"D": (0, -1, 0), "U": (0, 1, 0), "N": (0, 0, -1), "S": (0, 0, 1), "W": (-1, 0, 0), "E": (1, 0, 0)}
OPP = {"D": "U", "U": "D", "N": "S", "S": "N", "W": "E", "E": "W"}
ALL = ("D", "U", "N", "S", "W", "E")
HORIZ = ("N", "E", "S", "W")
UPDATE_ORDER = ("W", "E", "D", "U", "N", "S")
SIDES = {"N": ("E", "W"), "S": ("W", "E"), "E": ("S", "N"), "W": ("N", "S")}
CONDUCTOR = {"SOLID", "TARGET"}
DIODE = {"REPEATER", "COMP_CMP", "COMP_SUB"}
ACTIVE = DIODE | {"TORCH"}


def add(p, d):
    v = VEC[d]
    return (p[0] + v[0], p[1] + v[1], p[2] + v[2])


def java_hash(p):
    h = ((p[1] + p[2] * 31) * 31 + p[0]) & 0xFFFFFFFF
    return (h ^ (h >> 16)) & 15


class Cell:
    __slots__ = ("type", "dir", "delay", "on", "power", "dot", "ext")

    def __init__(self, type, dir=None, delay=1, on=None, power=0, dot=False):
        self.type, self.dir, self.delay, self.power, self.dot = type, dir, delay, power, dot
        self.on = (type == "TORCH") if on is None else on
        self.ext = 0                        # external direct drive on a DUST cell

    def value(self):
        t = self.type
        if t == "DUST" or t in ("COMP_CMP", "COMP_SUB"):
            return self.power
        if t == "RS_BLOCK":
            return 15
        return 15 if self.on and t in ("TORCH", "REPEATER", "LEVER") else 0

    def copy(self):
        c = Cell(self.type, self.dir, self.delay, self.on, self.power, self.dot)
        c.ext = self.ext
        return c


AIR = Cell("AIR", on=False)


class World:
    def __init__(self, cells, rng=None):
        self.c = {p: c.copy() for p, c in cells.items()}
        self.rng = rng                      # None: position-dependent vanilla order; else shuffled ties
        self.time = 0
        self.sub = 0
        self.pending = {}                   # pos -> (trigger, prio, tie, sub)
        self.running = set()
        self.signal_on = True
        self.stack, self.layer, self.busy = [], [], False
        self.toggles = []                   # (pos, time) of torch turn-offs
        self.burnouts = []
        self.points = {p: self._pointing(p) for p, c in self.c.items() if c.type == "DUST"}

    def get(self, p):
        return self.c.get(p, AIR)

    # ---- static wire shape
    def _connects(self, p, d):
        c = self.get(p)
        if c.type == "DUST":
            return True
        if c.type == "REPEATER":
            return d is not None and c.dir in (d, OPP[d])
        return d is not None and c.type in ("TORCH", "RS_BLOCK", "TARGET", "COMP_CMP", "COMP_SUB", "LEVER")

    def _pointing(self, p):
        open_above = self.get(add(p, "U")).type not in CONDUCTOR
        con = {}
        for d in HORIZ:
            u = add(p, d)
            con[d] = (open_above and self.get(add(u, "U")).type == "DUST") or self._connects(u, d) or (
                self.get(u).type not in CONDUCTOR and self.get(add(u, "D")).type == "DUST")
        if self.get(p).dot and not any(con.values()):
            return con
        ns, ew = con["N"] or con["S"], con["E"] or con["W"]
        return {"N": con["N"] or not ew, "S": con["S"] or not ew, "E": con["E"] or not ns, "W": con["W"] or not ns}

    # ---- power queries; d is the direction from the reader to the source
    def _weak(self, p, d):
        c = self.get(p)
        t = c.type
        if t == "DUST":
            if not self.signal_on or d == "D" or c.power == 0:
                return 0
            return c.power if d == "U" or self.points[p][OPP[d]] else 0
        if t == "TORCH":
            return 15 if c.on and d != c.dir else 0
        if t in DIODE:
            return c.value() if OPP[c.dir] == d else 0
        return c.value() if t in ("RS_BLOCK", "LEVER") else 0

    def _strong(self, p, d):
        c = self.get(p)
        t = c.type
        if t == "DUST" or t in DIODE:
            return self._weak(p, d)
        if t == "TORCH":
            return self._weak(p, d) if d == "D" else 0
        if t == "LEVER":
            return 15 if c.on and d == "U" else 0
        return 0

    def signal(self, p, d):
        i = self._weak(p, d)
        if self.get(p).type in CONDUCTOR:
            for e in ALL:
                i = max(i, self._strong(add(p, e), e))
        return i

    # ---- block updates (depth first, as in 1.19+)
    def _push(self, item):
        if self.busy:
            self.layer.append(item)
            return
        self.busy = True
        self.stack.append(item)
        while self.stack or self.layer:
            while self.layer:
                self.stack.append(self.layer.pop())
            top = self.stack[-1]
            while not self.layer:
                p = top.pop(0)
                if not top:
                    self.stack.pop()
                self._neighbor_changed(p)
                if not top:
                    break
        self.busy = False

    def notify(self, p):
        self._push([p])

    def notify_around(self, p, skip=None):
        self._push([add(p, d) for d in UPDATE_ORDER if d != skip])

    # ---- block behaviour
    def _neighbor_changed(self, p):
        c = self.get(p)
        t = c.type
        if t == "DUST":
            self._update_wire(p, c)
        elif t == "TORCH":
            if c.on == self.torch_powered(p, c) and p not in self.running:
                self.schedule(p, 2, 0)
        elif t == "REPEATER":
            if not self.locked(p, c):
                want = self.rear(p, c) > 0
                if c.on != want and p not in self.running:
                    pr = -3 if self._prioritized(p, c) else (-2 if c.on else -1)
                    self.schedule(p, 2 * c.delay, pr)
        elif t in DIODE and p not in self.running:
            out, want = self.comp(p, c)
            if out != c.power or c.on != want:
                self.schedule(p, 2, -1 if self._prioritized(p, c) else 0)

    def wire_target(self, p):
        self.signal_on = False
        best = self.get(p).ext
        for d in ALL:
            best = max(best, self.signal(add(p, d), d))
        self.signal_on = True
        if best >= 15:
            return 15
        wire, open_above = 0, self.get(add(p, "U")).type not in CONDUCTOR
        for d in HORIZ:
            u = add(p, d)
            cand = [u]
            if self.get(u).type in CONDUCTOR:
                if open_above:
                    cand.append(add(u, "U"))
            else:
                cand.append(add(u, "D"))
            for q in cand:
                if self.get(q).type == "DUST":
                    wire = max(wire, self.get(q).power)
        return max(best, wire - 1)

    def _update_wire(self, p, c):
        new = self.wire_target(p)
        if new == c.power:
            return
        c.power = new
        spots = [p] + [add(p, d) for d in ALL]
        if self.rng:
            self.rng.shuffle(spots)
        else:
            spots.sort(key=java_hash)
        for q in spots:
            self.notify_around(q)

    def torch_powered(self, p, c):
        d = OPP[c.dir]
        return self.signal(add(p, d), d) > 0

    def rear(self, p, c):
        d = OPP[c.dir]
        u = add(p, d)
        i = self.signal(u, d)
        s = self.get(u)
        return max(i, s.power) if s.type == "DUST" else i

    def side(self, p, c, diodes_only):
        best = 0
        for d in SIDES[OPP[c.dir]]:
            q = add(p, d)
            s = self.get(q)
            if s.type in DIODE:
                best = max(best, self._strong(q, d))
            elif not diodes_only and s.type in ("DUST", "RS_BLOCK"):
                best = max(best, s.value())
        return best

    def locked(self, p, c):
        return self.side(p, c, True) > 0

    def comp(self, p, c):
        r, s = self.rear(p, c), self.side(p, c, False)
        if r == 0 or s > r:
            return 0, False
        if c.type == "COMP_SUB":
            return r - s, r > s
        return r, True

    def _prioritized(self, p, c):
        f = self.get(add(p, c.dir))
        return f.type in DIODE and OPP[f.dir] != c.dir

    def schedule(self, p, delay, prio):
        if p in self.pending:
            return
        tie = self.rng.random() if self.rng else 0
        self.pending[p] = (self.time + delay, prio, tie, self.sub)
        self.sub += 1

    def _front(self, p, c):
        f = add(p, c.dir)
        self.notify(f)
        self.notify_around(f, OPP[c.dir])

    def _torch_flip(self, p, c, on):
        c.on = on
        for d in ALL:
            self.notify_around(add(p, d))
        self.notify_around(p)

    def _recent(self, p):
        return sum(1 for q, w in self.toggles if q == p and self.time - w <= 60)

    def _run(self, p):
        c = self.get(p)
        t = c.type
        if t == "TORCH":
            powered = self.torch_powered(p, c)
            if c.on:
                if powered:
                    self._torch_flip(p, c, False)
                    self.toggles.append((p, self.time))
                    if self._recent(p) >= 8:
                        self.burnouts.append((p, self.time))
                        self.schedule(p, 160, 0)
            elif not powered and self._recent(p) < 8:
                self._torch_flip(p, c, True)
        elif t == "REPEATER":
            if self.locked(p, c):
                return
            want = self.rear(p, c) > 0
            if c.on and not want:
                c.on = False
                self._front(p, c)
            elif not c.on:
                c.on = True
                self._front(p, c)
                if not want:
                    self.schedule(p, 2 * c.delay, -2)
        elif t in DIODE:
            out, want = self.comp(p, c)
            old, c.power = c.power, out
            if old != out or t == "COMP_CMP":
                if c.on != want:
                    c.on = want
                    self._front(p, c)
                self._front(p, c)

    # ---- driving the world
    def block_ticks(self):
        """Advance one game tick and run every scheduled tick that is due."""
        self.time += 1
        due = sorted((v[1], v[2], v[3], p) for p, v in self.pending.items() if v[0] <= self.time)
        for *_, p in due:
            del self.pending[p]
        self.running = {x[3] for x in due}
        for *_, p in due:
            self.running.discard(p)
            self._run(p)

    def set_lever(self, p, on):
        c = self.c[p]
        if c.on != on:
            c.on = on
            self.notify_around(p)
            self.notify_around(add(p, "D"))

    def set_ext(self, p, value):
        c = self.c[p]
        if c.ext != value:
            c.ext = value
            self.notify(p)

    def poke_all(self):
        for p in list(self.c):
            self._neighbor_changed(p) if not self.busy else None

    def settle(self, limit=400):
        self.poke_all()
        for _ in range(limit):
            if not self.pending:
                return True
            self.block_ticks()
        return False
