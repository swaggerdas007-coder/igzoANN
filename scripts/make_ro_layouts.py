"""Generate the four ring-oscillator substrates (3, 7, 11 and 23 stages, 21 rings each).

Process format is taken from Short_channel_tfts.gds:
    1/0   source/drain metal      2/0   IGZO
    3/0   via (gate dielectric)   4/0   gate metal
    101/0 pad / passivation opening (only used for the frame and alignment marks here)

TFT construction follows the same rules as every TFT in that file:
    channel L = S/D gap, W = IGZO width, IGZO = L + 12 long (6 um into each electrode),
    gate finger = L + 2 (1 um overlap on each electrode), S/D electrodes W + 4 wide.
Vias are the file's 20 x 20 um via with 15 um enclosure by both metals.

Inverter: diode-connected enhancement load (gate = drain = VDD, source = OUT),
driver drain = OUT, source = GND, gate = previous stage's OUT.

Usage:  python scripts/make_ro_layouts.py  [source_gds]  [out_dir]
"""
import sys
from pathlib import Path

import gdstk

L_SD, L_IGZO, L_VIA, L_GATE, L_PAD = 1, 2, 3, 4, 101

# ---- rules (um) --------------------------------------------------------------
IGZO_EXT = 6.0       # IGZO past channel edge, into each electrode
GATE_OVL = 1.0       # gate overlap onto each electrode
SD_EXT = 2.0         # electrode past IGZO edge, in the W direction
ELEC = 17.0          # electrode length along the current direction
GATE_EXT = 15.0      # gate finger past electrode edge
VIA = 20.0
ENC = 15.0           # via enclosure by S/D and gate metal
RAIL = 50.0          # VDD / GND rail width
W_SD = 20.0          # S/D signal wire width
W_G = 10.0           # gate signal wire width

# ---- placement (um) ----------------------------------------------------------
ROW_PITCH = 500.0    # = 250 um pad + 250 um gap, as in Short_channel_tfts.gds
STAGE_PITCH = 220.0
N_RINGS = 21
CHIP_CENTER = (12500.0, 12500.0)   # centre of the 20.2 mm frame in the source file

DRIVER = (40.0, 5.0)               # W, L
LOADS = {3: (20.0, 20.0), 7: (5.0, 5.0), 11: (5.0, 5.0), 23: (5.0, 5.0)}

# row-local y coordinates
Y_FB = (0.0, W_G)                  # feedback track (gate metal)
Y_GND = (30.0, 30.0 + RAIL)        # GND rail (S/D metal)
Y_LAND = (120.0, 170.0)            # via landings
Y_BRANCH = (135.0, 155.0)          # stage-to-stage S/D wire
LAND_W = 2 * VIA + 20.0 + 2 * ENC  # two vias side by side -> 90 um


def rect(cell, layer, x0, y0, x1, y1):
    cell.add(gdstk.rectangle((min(x0, x1), min(y0, y1)), (max(x0, x1), max(y0, y1)), layer=layer))


def tft_cell(name, W, L):
    """Vertical-current TFT centred on (0, 0); gate finger along x without side extensions."""
    c = gdstk.Cell(name)
    rect(c, L_IGZO, -W / 2, -L / 2 - IGZO_EXT, W / 2, L / 2 + IGZO_EXT)
    rect(c, L_SD, -W / 2 - SD_EXT, -L / 2 - ELEC, W / 2 + SD_EXT, -L / 2)   # bottom electrode
    rect(c, L_SD, -W / 2 - SD_EXT, L / 2, W / 2 + SD_EXT, L / 2 + ELEC)     # top electrode
    rect(c, L_GATE, -W / 2 - SD_EXT, -L / 2 - GATE_OVL, W / 2 + SD_EXT, L / 2 + GATE_OVL)
    return c


def landing_cell(name, with_sd=True):
    c = gdstk.Cell(name)
    rect(c, L_GATE, 0, 0, LAND_W, Y_LAND[1] - Y_LAND[0])
    if with_sd:
        rect(c, L_SD, 0, 0, LAND_W, Y_LAND[1] - Y_LAND[0])
        for vx in (ENC, LAND_W - ENC - VIA):
            rect(c, L_VIA, vx, ENC, vx + VIA, ENC + VIA)
    return c


def stage_geometry(load):
    Wd, Ld = DRIVER
    Wl, Ll = load
    cx = LAND_W + 25.0 + Wd / 2 + SD_EXT          # driver / load centre x
    yd = Y_GND[1] + ELEC + Ld / 2                  # driver channel centre
    yl = Y_LAND[1] + ELEC + Ll / 2                 # load channel centre
    vdd_y0 = yl + Ll / 2 + ELEC                    # VDD rail bottom
    return dict(cx=cx, yd=yd, yl=yl, vdd=(vdd_y0, vdd_y0 + RAIL),
                drv_right=cx + Wd / 2 + SD_EXT, gstrip=(LAND_W / 2 - W_G / 2, LAND_W / 2 + W_G / 2),
                vstrip=(cx + Wd / 2 + SD_EXT + 21.0, cx + Wd / 2 + SD_EXT + 21.0 + W_G))


def inverter_cell(name, load, drv, ld):
    """One inverter stage, origin at the left edge of its input landing, row-local y."""
    g = stage_geometry(load)
    Wd, Ld = DRIVER
    Wl, Ll = load
    cx, yd, yl = g["cx"], g["yd"], g["yl"]
    c = gdstk.Cell(name)
    c.add(gdstk.Reference(drv, (cx, yd)))
    c.add(gdstk.Reference(ld, (cx, yl)))
    # driver source electrode down into the GND rail is the electrode itself (rail top = electrode bottom)
    # OUT node: driver drain electrode top -> load source electrode bottom
    rect(c, L_SD, cx - Wd / 2 - SD_EXT, yd + Ld / 2 + ELEC, cx + Wd / 2 + SD_EXT, Y_LAND[1])
    # driver gate: finger out to the left, strip up into the input landing
    gx0, gx1 = g["gstrip"]
    rect(c, L_GATE, gx0, yd - Ld / 2 - GATE_OVL, cx - Wd / 2 - SD_EXT, yd + Ld / 2 + GATE_OVL)
    rect(c, L_GATE, cx + Wd / 2 + SD_EXT, yd - Ld / 2 - GATE_OVL, g["drv_right"] + GATE_EXT, yd + Ld / 2 + GATE_OVL)
    rect(c, L_GATE, gx0, yd - Ld / 2 - GATE_OVL, gx1, Y_LAND[0])
    # load gate (diode connection): finger out to the right, strip up into the VDD rail
    vx0, vx1 = g["vstrip"]
    rect(c, L_GATE, cx - Wl / 2 - SD_EXT - GATE_EXT, yl - Ll / 2 - GATE_OVL, cx - Wl / 2 - SD_EXT, yl + Ll / 2 + GATE_OVL)
    rect(c, L_GATE, cx + Wl / 2 + SD_EXT, yl - Ll / 2 - GATE_OVL, vx1, yl + Ll / 2 + GATE_OVL)
    rect(c, L_GATE, vx0, yl - Ll / 2 - GATE_OVL, vx1, g["vdd"][0])
    # OUT branch to the next stage's landing
    rect(c, L_SD, g["drv_right"], Y_BRANCH[0], STAGE_PITCH, Y_BRANCH[1])
    return c


def ring_cell(N, load, lib, ring_no):
    """One ring oscillator in row-local coordinates. Origin = left edge of stage 1."""
    g = stage_geometry(load)
    tag = f"{DRIVER[0]:g}x{DRIVER[1]:g}"
    names = {c.name for c in lib.cells}

    def get(name, factory):
        for c in lib.cells:
            if c.name == name:
                return c
        c = factory()
        lib.add(c)
        return c

    drv = get(f"TFT_DRV_W{DRIVER[0]:g}_L{DRIVER[1]:g}", lambda: tft_cell(f"TFT_DRV_W{DRIVER[0]:g}_L{DRIVER[1]:g}", *DRIVER))
    ldn = f"TFT_LOAD_W{load[0]:g}_L{load[1]:g}"
    ld = get(ldn, lambda: tft_cell(ldn, *load))
    invn = f"INV_LOAD{load[0]:g}x{load[1]:g}_DRV{tag}"
    inv = get(invn, lambda: inverter_cell(invn, load, drv, ld))
    land = get("VIA_LANDING_2X", lambda: landing_cell("VIA_LANDING_2X"))
    del names

    c = gdstk.Cell(f"RO{N}_{ring_no:02d}")
    for k in range(N):
        c.add(gdstk.Reference(inv, (k * STAGE_PITCH, 0)))
        if k > 0:
            c.add(gdstk.Reference(land, (k * STAGE_PITCH, Y_LAND[0])))
    x_out = N * STAGE_PITCH                     # output landing (last stage OUT -> feedback + Vout)
    c.add(gdstk.Reference(land, (x_out, Y_LAND[0])))
    gx0, gx1 = g["gstrip"]
    # feedback: output landing -> down -> left along the bottom -> up into stage 1's gate strip
    rect(c, L_GATE, x_out + gx0, Y_FB[0], x_out + gx1, Y_LAND[0])
    rect(c, L_GATE, gx0, Y_FB[0], x_out + gx1, Y_FB[1])
    rect(c, L_GATE, gx0, Y_FB[0], gx1, g["yd"] - DRIVER[1] / 2 - GATE_OVL)
    # GND rail (S/D metal) from the spine to just past the last driver
    gnd_x1 = (N - 1) * STAGE_PITCH + g["drv_right"] + GATE_EXT
    rect(c, L_SD, -300.0, Y_GND[0], gnd_x1, Y_GND[1])
    for vx in (-285.0, -245.0):
        rect(c, L_VIA, vx, Y_GND[0] + ENC, vx + VIA, Y_GND[0] + ENC + VIA)
    # VDD rail: S/D metal with gate metal on top (load gates tie into it), vias at both ends
    v0, v1 = g["vdd"]
    vdd_x1 = (N - 1) * STAGE_PITCH + g["vstrip"][1] + ENC
    rect(c, L_SD, -150.0, v0, vdd_x1, v1)
    rect(c, L_GATE, -150.0, v0, vdd_x1, v1)
    for vx in (-135.0, -95.0, vdd_x1 - ENC - VIA, vdd_x1 - ENC - 2 * VIA - 20.0):
        rect(c, L_VIA, vx, v0 + ENC, vx + VIA, v0 + ENC + VIA)
    # VDD feed to the left terminal (narrow S/D line; crosses the gate-metal GND spine)
    xl = -600.0
    vc = (v0 + v1) / 2
    rect(c, L_SD, xl, vc - W_SD / 2, -150.0, vc + W_SD / 2)
    rect(c, L_SD, xl - 100.0, vc - 50.0, xl, vc + 50.0)
    c.add(gdstk.Label(f"VDD_{ring_no:02d}", (xl - 50.0, vc), layer=L_SD))
    # Vout to the right terminal
    xr = x_out + LAND_W + 200.0
    oc = (Y_BRANCH[0] + Y_BRANCH[1]) / 2
    rect(c, L_SD, x_out + LAND_W, Y_BRANCH[0], xr, Y_BRANCH[1])
    rect(c, L_SD, xr, oc - 50.0, xr + 100.0, oc + 50.0)
    c.add(gdstk.Label(f"OUT_{ring_no:02d}", (xr + 50.0, oc), layer=L_SD))
    # ring number drawn in S/D metal above the VDD terminal
    for p in gdstk.text(f"{ring_no:02d}", 40.0, (xl - 100.0, vc + 70.0), layer=L_SD):
        c.add(p)
    return c, dict(xl=xl - 100.0, xr=xr + 100.0, vdd_c=vc, out_c=oc, top=max(v1, vc + 110.0))


def copy_marks(src_path):
    """Alignment crosses and chip frame from the source file (12- and 14-vertex polygons)."""
    src = gdstk.read_gds(src_path).top_level()[0]
    seen, out = set(), []
    for p in src.polygons:
        (a, b), (c, d) = p.bounding_box()
        size = round(c - a, 1)
        if (len(p.points) == 12 and size in (100.0, 200.0, 480.0)) or (len(p.points) == 14 and size == 20200.0):
            key = (p.layer, p.datatype, round(a, 2), round(b, 2), round(c, 2), round(d, 2))
            if key not in seen:
                seen.add(key)
                out.append(p.copy())
    return out


def build(N, src_path, out_dir):
    load = LOADS[N]
    lib = gdstk.Library(f"RO{N}", unit=1e-6, precision=1e-9)
    top = gdstk.Cell(f"RO{N}STAGE_X21")
    ring_cells, info = [], None
    for r in range(N_RINGS):
        rc, info = ring_cell(N, load, lib, r + 1)
        lib.add(rc)
        ring_cells.append(rc)

    # array: ring 1 at the top, ring 21 at the bottom; GND spine on the left, terminal at the bottom
    arr = gdstk.Cell(f"RO{N}_ARRAY")
    for r, rc in enumerate(ring_cells):
        arr.add(gdstk.Reference(rc, (0.0, (N_RINGS - 1 - r) * ROW_PITCH)))
    spine_x = (-300.0, -210.0)
    y_top = (N_RINGS - 1) * ROW_PITCH + Y_GND[1]
    t0 = -400.0                                    # GND terminal top
    rect(arr, L_GATE, spine_x[0], t0, spine_x[1], y_top)
    sx = (spine_x[0] + spine_x[1]) / 2
    tx0, ty0 = sx - 125.0, t0 - 250.0
    rect(arr, L_SD, tx0, ty0, tx0 + 250.0, t0)
    rect(arr, L_GATE, tx0, ty0, tx0 + 250.0, t0)
    for i in range(6):
        for j in range(6):
            rect(arr, L_VIA, tx0 + 15 + 40 * i, ty0 + 15 + 40 * j, tx0 + 35 + 40 * i, ty0 + 35 + 40 * j)
    arr.add(gdstk.Label("GND", (sx, ty0 + 125.0), layer=L_SD))
    title = f"RO {N}-STAGE  LOAD {load[0]:g}/{load[1]:g}  DRV {DRIVER[0]:g}/{DRIVER[1]:g}"
    for p in gdstk.text(title, 80.0, (0.0, y_top + 400.0), layer=L_SD):
        arr.add(p)
    lib.add(arr)

    (ax0, ay0), (ax1, ay1) = arr.bounding_box()
    off = (CHIP_CENTER[0] - (ax0 + ax1) / 2, CHIP_CENTER[1] - (ay0 + ay1) / 2)
    off = (round(off[0]), round(off[1]))
    top.add(gdstk.Reference(arr, off))
    for p in copy_marks(src_path):
        top.add(p)
    lib.add(top)
    out = Path(out_dir) / f"RO_{N}stage_21rings.gds"
    lib.write_gds(str(out))
    return out


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else "Short_channel_tfts.gds"
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "layouts/ring_oscillators"
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for N in (3, 7, 11, 23):
        print(build(N, src, out_dir))
