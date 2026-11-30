"""Check the generated ring-oscillator GDS files: extract TFTs and nets from the geometry,
confirm every ring is the intended diode-load inverter loop, and run spacing/enclosure checks.

Usage:  python scripts/verify_ro_layouts.py layouts/ring_oscillators/*.gds
"""
import re
import sys
from collections import Counter, defaultdict

import klayout.db as db

from make_ro_layouts import DRIVER, LOADS

SD, IGZO, VIA, GATE = 1, 2, 3, 4
MIN_SPACE = 15.0       # um, same-layer spacing between different shapes (channel gaps excluded)
MIN_WIDTH = 7.0
ENC = 15.0


def regions(path):
    ly = db.Layout()
    ly.read(path)
    top = ly.top_cell()
    dbu = ly.dbu
    li = {n: ly.layer(n, 0) for n in (SD, IGZO, VIA, GATE)}
    # only the ring array (a sub-cell); the frame and alignment marks are top-level shapes
    assert len(list(top.each_child_cell())) == 1, "expected one array cell under the top cell"
    R = {}
    for n in li:
        r = db.Region()
        for inst in top.each_inst():
            r += db.Region(inst.cell.begin_shapes_rec(li[n])).transformed(inst.cplx_trans)
        R[n] = r.merged()
    labels = []
    it = top.begin_shapes_rec(li[SD])
    while not it.at_end():
        s = it.shape()
        if s.is_text():
            t = s.text.transformed(it.trans())
            labels.append((s.text_string, t.x, t.y))
        it.next()
    return ly, dbu, R, labels


class Nets:
    def __init__(self, R, dbu):
        self.dbu = dbu
        self.p1 = list(R[SD].each())
        self.p4 = list(R[GATE].each())
        self.parent = list(range(len(self.p1) + len(self.p4)))
        for v in R[VIA].each():
            c = v.bbox().center()
            a, b = self.find_poly(self.p1, c), self.find_poly(self.p4, c)
            if a is None or b is None:
                raise RuntimeError(f"via at {c.x*dbu},{c.y*dbu} not enclosed by both metals")
            self.union(a, len(self.p1) + b)

    @staticmethod
    def find_poly(polys, pt):
        for i, p in enumerate(polys):
            if p.bbox().contains(pt) and p.inside(pt):
                return i
        return None

    def root(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a, b):
        self.parent[self.root(a)] = self.root(b)

    def sd_net(self, pt):
        i = self.find_poly(self.p1, pt)
        return None if i is None else self.root(i)

    def gate_net(self, pt):
        i = self.find_poly(self.p4, pt)
        return None if i is None else self.root(len(self.p1) + i)


def check(path):
    ly, dbu, R, labels = regions(path)
    um = lambda v: v / dbu
    errs = []
    # drawn text (ring numbers, title) = S/D islands with no via, channel or pin label: not circuit
    chan_zone = (R[GATE] & R[IGZO]).sized(um(0.1))
    lab_pts = db.Region([db.Box(x - 1, y - 1, x + 1, y + 1) for _, x, y in labels])
    circuit = R[SD].interacting(R[VIA]) + R[SD].interacting(chan_zone) + R[SD].interacting(lab_pts)
    text = R[SD] - circuit
    R[SD] = circuit.merged()
    nets = Nets(R, dbu)

    # ---- label -> net
    name_of = {}
    for txt, x, y in labels:
        n = nets.sd_net(db.Point(x, y))
        if n is None:
            errs.append(f"label {txt} not on S/D metal")
            continue
        if n in name_of:
            errs.append(f"SHORT: {txt} and {name_of[n]} are the same net")
        name_of[n] = txt

    # ---- TFT extraction: channel = IGZO not under S/D, under gate
    chans = (R[IGZO] - R[SD]) & R[GATE]
    tfts = []
    for ch in chans.each():
        bb = ch.bbox()
        cx, cy = bb.center().x, bb.center().y
        e = um(0.05)
        top, bot = db.Point(cx, bb.top + e), db.Point(cx, bb.bottom - e)
        lft, rgt = db.Point(bb.left - e, cy), db.Point(bb.right + e, cy)
        if nets.sd_net(top) is not None and nets.sd_net(bot) is not None:
            W, L, a, b = bb.width() * dbu, bb.height() * dbu, nets.sd_net(top), nets.sd_net(bot)
        elif nets.sd_net(lft) is not None and nets.sd_net(rgt) is not None:
            W, L, a, b = bb.height() * dbu, bb.width() * dbu, nets.sd_net(lft), nets.sd_net(rgt)
        else:
            errs.append(f"channel at {cx*dbu:.1f},{cy*dbu:.1f} lacks two S/D contacts")
            continue
        if a == b:
            errs.append(f"TFT at {cx*dbu:.1f},{cy*dbu:.1f}: source and drain shorted")
        tfts.append(dict(W=round(W, 3), L=round(L, 3), a=a, b=b, g=nets.gate_net(bb.center()),
                         at=(cx * dbu, cy * dbu)))

    gnd = [n for n, t in name_of.items() if t == "GND"]
    if len(gnd) != 1:
        errs.append(f"expected one GND net, found {len(gnd)}")
    gnd = gnd[0] if gnd else None
    vdd = {int(t.split("_")[1]): n for n, t in name_of.items() if t.startswith("VDD_")}
    out = {int(t.split("_")[1]): n for n, t in name_of.items() if t.startswith("OUT_")}

    # ---- per-ring loop check
    by_ring = defaultdict(lambda: dict(load=[], drv=[]))
    vdd_ring = {n: r for r, n in vdd.items()}
    other = []
    for t in tfts:
        if t["a"] in vdd_ring or t["b"] in vdd_ring:
            d, s = (t["a"], t["b"]) if t["a"] in vdd_ring else (t["b"], t["a"])
            r = vdd_ring[d]
            if t["g"] != d:
                errs.append(f"ring {r}: load at {t['at']} gate not tied to VDD")
            by_ring[r]["load"].append(dict(t, src=s))
        elif gnd in (t["a"], t["b"]):
            dr = t["b"] if t["a"] == gnd else t["a"]
            by_ring[None]["drv"].append(dict(t, drn=dr))
        else:
            other.append(t)
    if other:
        errs.append(f"{len(other)} TFTs touch neither VDD nor GND")

    drivers = by_ring.pop(None, dict(drv=[]))["drv"]
    drv_by_gate = defaultdict(list)
    for d in drivers:
        drv_by_gate[d["g"]].append(d)
    stage_counts, sizes = {}, Counter()
    for r in sorted(vdd):
        loads = by_ring[r]["load"]
        nodes = {l["src"] for l in loads}
        if nodes & ({gnd} | set(vdd.values())):
            errs.append(f"ring {r}: an output node is shorted to VDD or GND")
        if len(nodes) != len(loads):
            errs.append(f"ring {r}: two loads share an output node")
        # walk the loop starting at OUT_r
        start = out.get(r)
        if start not in nodes:
            errs.append(f"ring {r}: OUT_{r:02d} is not a load source")
            continue
        node, seen = start, []
        while True:
            ds = drv_by_gate.get(node, [])
            if len(ds) != 1:
                errs.append(f"ring {r}: node drives {len(ds)} drivers")
                break
            nxt = ds[0]["drn"]
            if nxt not in nodes:
                errs.append(f"ring {r}: driver drain not on a load output")
                break
            seen.append(ds[0])
            node = nxt
            if node == start:
                break
            if len(seen) > len(loads):
                errs.append(f"ring {r}: loop does not close")
                break
        if len(seen) != len(loads):
            errs.append(f"ring {r}: loop has {len(seen)} drivers, {len(loads)} loads")
        stage_counts[r] = len(seen)
        for l in loads:
            sizes[("load", l["W"], l["L"])] += 1
        for d in seen:
            sizes[("driver", d["W"], d["L"])] += 1
    m = re.search(r"RO_(\d+)stage", path)
    if m:
        N = int(m.group(1))
        exp = {("driver",) + DRIVER: N * len(vdd), ("load",) + LOADS[N]: N * len(vdd)}
        if dict(sizes) != exp:
            errs.append(f"transistor sizes {dict(sizes)} != expected {exp}")
        if set(stage_counts.values()) != {N}:
            errs.append(f"stage counts {dict(Counter(stage_counts.values()))} != {N}")
        if len(vdd) != 21 or len(out) != 21:
            errs.append(f"found {len(vdd)} VDD and {len(out)} OUT terminals, expected 21 each")
    used = sum(stage_counts.values())
    if used != len(drivers):
        errs.append(f"{len(drivers) - used} drivers not in any ring")

    # ---- geometry checks
    if not (text & R[GATE]).is_empty() or text.interacting(R[SD].sized(um(MIN_SPACE))).count():
        errs.append("drawn text touches or crowds circuit metal")
    for name, n in (("S/D", SD), ("IGZO", IGZO), ("gate", GATE)):
        sp = R[n].space_check(um(MIN_SPACE))
        bad = [ep for ep in sp.each() if not chan_zone.interacting(db.Region(ep.bbox())).count()]
        if bad:
            b = bad[0].bbox()
            errs.append(f"{name} spacing < {MIN_SPACE} um at {len(bad)} places, e.g. ({b.left*dbu:.1f},{b.bottom*dbu:.1f})")
    for name, n in (("S/D", SD), ("gate", GATE)):
        w = R[n].width_check(um(MIN_WIDTH))
        if w.count():
            errs.append(f"{name} width < {MIN_WIDTH} um at {w.count()} places")
    for name, n in (("S/D", SD), ("gate", GATE)):
        if not (R[VIA].sized(um(ENC)) - R[n]).is_empty():
            errs.append(f"via enclosure by {name} < {ENC} um")
    if not (R[IGZO] - R[SD] - R[GATE]).is_empty():
        errs.append("IGZO outside gate and S/D (ungated / floating IGZO)")

    # ---- crossovers: S/D under gate metal, outside TFTs and vias, between different nets
    xo = (R[SD] & R[GATE]) - chan_zone.sized(um(3)) - R[VIA].sized(um(ENC + 1))
    kinds = Counter()
    for p in xo.each():
        c = p.bbox().center()
        a, b = nets.sd_net(c), nets.gate_net(c)
        if a == b:
            continue
        na = re.sub(r"_\d+", "", name_of.get(a, "node"))
        nb = re.sub(r"_\d+", "", name_of.get(b, "node"))
        kinds[f"{na}(S/D) x {nb}(gate) {p.area()*dbu*dbu:.0f} um2"] += 1

    return dict(errs=errs, tfts=len(tfts), stages=Counter(stage_counts.values()), rings=len(stage_counts),
                sizes=sizes, crossovers=kinds, vias=R[VIA].count())


if __name__ == "__main__":
    ok = True
    for f in sys.argv[1:]:
        r = check(f)
        print(f"\n{f}")
        print(f"  rings: {r['rings']}   stages per ring: {dict(r['stages'])}   TFTs: {r['tfts']}   vias: {r['vias']}")
        for k, v in sorted(r["sizes"].items()):
            print(f"  {k[0]:6s} W/L = {k[1]:g}/{k[2]:g} um : {v}")
        for k, v in sorted(r["crossovers"].items()):
            print(f"  crossover {k} : {v}")
        for e in r["errs"]:
            print("  ERROR", e)
        ok &= not r["errs"]
        print("  PASS" if not r["errs"] else "  FAIL")
    sys.exit(0 if ok else 1)
