# Diode-load ring oscillators: 3, 7, 11 and 23 stages

Simulated on the latest ANN Verilog-A model, `verilogA/ntft_full_cdv.va`. Its
weights are bit-identical to `ntft_full.va`, but its gate caps use the
`C*ddt(V)` form, which is the form that can run a logic transient. The weights
are parsed straight out of the `.va`, and the engine is `src/logic_sim.py` with
`cap_mode="incremental"`, which is exactly the cdv capacitor form.

```
python scripts/ring_diode_load.py              # 361-sizing DC screen + 568 ring transients @ 3 V
python scripts/ring_diode_load.py --followup   # supply sweep + time-step check of the winners
python scripts/ring_diode_load.py --report     # tables + all plots below
python scripts/ring_diode_load.py --rules      # winner under 6 alternative ranking rules
```

**Inverter.** A plain 2T n-only gate. The load is diode-connected (gate = drain = VDD,
source = OUT) and the driver has its gate on IN and its source at 0 V. Ring at
VDD = 3 V, no external load capacitance.

---

## 0. Answer: best W/L for each ring

| ring | diode load W/L [um] | driver W/L [um] | β | f | swing | VOL–VOH | P | E/transition | tpd |
|---|---|---|---|---|---|---|---|---|---|
| **3-stage** | **20 / 20** (W/L = 1) | **40 / 5** (W/L = 8) | 8 | 260.9 kHz | **26.6%** ⚠ | 0.58–1.38 V | 16.1 uW | 10.3 pJ | 639 ns |
| **7-stage** | **5 / 5** (W/L = 1) | **40 / 5** (W/L = 8) | 8 | 129.4 kHz | 64.6% | 0.27–2.21 V | 43.1 uW | 23.8 pJ | 552 ns |
| **11-stage** | **5 / 5** (W/L = 1) | **40 / 5** (W/L = 8) | 8 | 77.4 kHz | 74.0% | 0.23–2.45 V | 68.3 uW | 40.1 pJ | 587 ns |
| **23-stage** | **5 / 5** (W/L = 1) | **40 / 5** (W/L = 8) | 8 | 35.9 kHz | 78.8% | 0.22–2.59 V | 143.7 uW | 86.9 pJ | 605 ns |

β = (W/L)driver / (W/L)load. All values are at VDD = 3 V (`best_sizing.csv`).

* **One sizing ratio wins everywhere: load W/L = 1 and driver W/L = 8 (β = 8).**
  For N = 7, 11 and 23 it is the same gate, a minimum 5/5 load and a 40/5
  driver.
* **3-stage is the exception, and it is weak.** It needs loop gain > 2 at the
  trip point; only a long-channel load supplies that, so the winner uses 20/20
  instead of 5/5 (same W/L = 1). Even so, **no sizing of a 3-stage diode-load
  ring exceeds 37.6% swing**: 17 of 361 sizings oscillate at all, and the best
  one runs only from **2.5 to 3.0 V**. It is a small-signal sinusoid, not a
  logic-level oscillator. **Use N ≥ 7 for a test structure.**
* **The faster alternative** for N = 7, 11 and 23 is a 10/5 load with the same
  40/5 driver (β = 4). It is 19–20% faster for 5.5–6 points less swing and
  28–31% more power. Its FOM is within 2.3% of the winner's (inside the 3% tie
  band), so it is a legitimate pick if speed matters more than swing (§2).

![summary](best_summary.png)

---

## 1. What was swept

**Every measured geometry, for both devices.** The ANN was trained on 19 (W, L)
devices: 5/5, 10/5, 10/10 and {20, 40, 80, 160} × {5, 10, 15, 20} um. The sweep
uses exactly those 19 for the load and 19 for the driver, so the model is never
asked to interpolate in W or L. That gives **361 sizings × 4 ring lengths**.

**DC pre-screen (exact, `dc_screen_3V.csv`).** A ring can only leave its symmetric
DC point if the gate's small-signal gain there exceeds 1. The Barkhausen
condition, |A| ≥ sec(π/N), is above 1 for every N. 219 sizings have |A(VM)| ≤ 1
and cannot oscillate, so they were not simulated (hatched in the maps). The
other **142 got a full transient at each N: 568 rings in total.**

**Each transient** runs in two passes:
1. Pass 1 uses a window sized from C·ΔV/I to find whether the ring oscillates and
   at what period.
2. Pass 2 re-runs 12 periods at 400 steps per period, and that run is what is
   reported. A latched pass 1 is re-checked at 4× finer steps, so numerical
   damping cannot fake a latch.

All 411 oscillating rings run in the fundamental mode (mode index 0.999–1.006).

![maps](sizing_maps.png)

How to read the maps: rows are the diode-load W/L, columns are the driver W/L,
and the color is the ranking FOM. Light gray means it latched. Hatched means the
DC gain was ≤ 1, so it cannot oscillate. The black box is the winner.

The structure is clear:
* Short drivers (L = 5) dominate.
* No 160-um load oscillates at any L, and neither does the 80/5 load, because
  the gain is too low.
* The 40/5 and 80/5 driver columns are the hot spots.

---

## 2. How "best" was decided

**Rule:**
1. The ring must oscillate in its fundamental mode.
2. Rank on **FOM = f · (swing / VDD)²**: speed, with lost swing penalized
   quadratically. Swing is both the noise margin and the drive the next stage or
   a pad buffer sees.
3. FOMs within 3% of the top count as a tie, and the **lowest power** wins the
   tie.

The tie-break exists because a design scaled up 2× in every width runs at the
same f for 2× the power. Without it, a bigger copy of the same gate can win on a
rounding error.

**Why not "max frequency with swing ≥ X%"?** It was tried, and it is fragile:

* It picks for N = 11 a 20/5–80/5 ring over 10/5–40/5 on **92.55 vs 92.54 kHz**,
  even though the second has 68% swing instead of 58% at half the power.
* For N = 23 its winner sits right on the threshold: 51% swing and loop gain
  1.19.
* The answer flips when X changes.

**Robustness** (`rule_robustness.csv`):

* **f·s³ and f·s²/P pick exactly the four winners in the table.**
* Plain f·s² picks the same designs for N = 3 and 7. For N = 11 and 23 it picks
  the 10/5 load, which sits inside the 3% tie band; the tie-break then picks
  5/5 on power.
* Every rule that weighs swing lands on the **40/5 driver with a 5–10 um,
  L = 5 load** for N ≥ 7.
* Only the speed-heavy rules (max f above a swing bar, or f·s) move to a
  stronger load (β = 2–4).

![tradeoff](speed_vs_swing.png)

Every point is one oscillating sizing. The dashed curve is constant FOM through
the winner, so nothing lies above it. Top 8 per N are in `top8_per_N.csv`.

---

## 3. Why β ≈ 8 and a minimum-size load

![trends](design_trends.png)

* **Driver L = 5 um, always.** The best FOM falls about 3× from driver L = 5 to
  L = 10 for N ≥ 7, and keeps falling (middle panel). A longer driver does raise the DC gain
  (best |A(VM)| 3.1 at 80/20 vs 2.5 at 40/5), but it costs far more in drive. The
  speed loss outweighs the gain.
* **Load L: short is best for N ≥ 7.** For N = 3 it must be long (left panel),
  because N = 3 is the only ring that is gain-limited rather than speed-limited.
* **Swing is set by β** (right panel). At β ≤ 1.5 the pull-down cannot overpower
  the always-on diode load, so VOL stays high: the median swing is 29%,
  and only 4 of 32 such rings reach 50%. The median swing peaks at about 64% for
  β = 5–8. Past β ≈ 16 it falls again, because the load is so weak that the rise
  never completes in a half-period.
* **The diode load caps VOH at about VDD − 0.4 to 0.8 V**, because the load
  stops conducting as OUT approaches VDD − Vth. This is the topology's main
  weakness. Only one of the 411 oscillating rings exceeds 90% swing (90.2%, at
  5 kHz).
* **Stage delay is about 550–640 ns for every winner**, so f·N ≈ 0.8–0.9 MHz.
  The ring length changes the frequency, not the gate.

---

## 4. Supply sweep of the winners

![vdd](best_vdd_sweep.png)

| ring | oscillates | swing ≥ 50% | f at 1.5 / 3 / 5 V | best swing |
|---|---|---|---|---|
| 3 (20/20–40/5) | **2.5–3.0 V only** | never | — / 261 / — kHz | 29.4% at 2.5 V |
| 7 (5/5–40/5) | 1.5–5.0 V | 1.5–5.0 V | 56 / 129 / 263 kHz | 64.9% at 2.5 V |
| 11 (5/5–40/5) | 1.0–5.0 V | 1.5–5.0 V | 34 / 77 / 156 kHz | 74.0% at 3.0 V |
| 23 (5/5–40/5) | 1.0–5.0 V | 1.5–5.0 V | 16 / 36 / 71 kHz | 78.8% at 3.0 V |

(`best_vdd_sweep.csv`)

* **2.5–3.0 V is the sweet spot** for swing.
* Frequency rises slightly faster than linearly with VDD (f ∝ VDD^1.25 from
  1.5 to 5 V).
* Power rises roughly as VDD³, because the diode load conducts statically
  whenever OUT is low.
* Longer rings start at lower supplies (N = 11 and 23 at 1.0 V, N = 7 at 1.5 V).
  That matches Barkhausen: the gain they need, sec(π/N), shrinks with N.

## 5. Waveforms

![waves](best_waveforms.png)

Each panel shows the stage-1 output in bold and all other stages faint.

* N = 3 is a 0.8 V sinusoid centered near 1 V.
* From N = 7 up, the waveform turns into rail-to-rail-like square edges.
* The rise (diode pull-up) is visibly slower than the fall (driver pull-down).
  That asymmetry is set by β.

---

## 6. How much to trust the numbers

| check | result |
|---|---|
| time step, 400 → 800 steps per period (`timestep_check.csv`) | f moves ≤ 0.26%, swing ≤ 0.43 points |
| f·N for one sizing across N | constant to within the small-swing speedup of N = 3 (e.g. 10/10–80/20: 133, 101, 97, 93 kHz·stages) |
| mode | all 411 oscillators in the fundamental mode |
| model box | every winner stays inside the trained (VG, VD) box at 3 V (0% out-of-box steps) |
| `.va` weights | `ntft_full_cdv.va` and `ntft_full.va` parse to identical arrays |

Known limits, carried over from `outputs/pseudo_cmos/README.md`:

* **Capacitance is the dominant uncertainty.** The CGD/CGS ANNs were trained on
  only four geometries (all L ≥ 15 um) at VDS = 0, so the L = 5 um caps used here
  are an area-scaled extrapolation. A ±2× error in C moves absolute frequencies
  by roughly −48% / +91%.
* **The relative ranking of sizings is much more robust** than the absolute
  frequencies, because every candidate shares the same cap model.
* **The 5/5 load sits on the edge of the measured grid.** A weaker load such as
  5/10 might do slightly better, but it is not a measured geometry, so the model
  cannot be trusted there.
* **The ANN's W scaling is non-monotonic at some L ≠ 5 rows** (see
  `outputs/va_test/README.md`). Every winner uses L = 5 devices except the
  N = 3 load (20/20), which is a measured device.

**Compared with the bootstrapped pseudo-CMOS gate on this branch**: that gate's
5-stage ring reaches 194 kHz at 93% swing with 4 TFTs per stage. The 2T diode
load is simpler, but its N ≥ 7 winners give up 14–28 points of swing, because
of the VOH loss.

## Files

| file | what |
|---|---|
| `dc_screen_3V.csv` | DC VTC metrics (VOH, VOL, VM, gain at VM, SNM) for all 361 sizings |
| `ring_sweep_3V.csv` | all 568 ring transients at 3 V |
| `best_sizing.csv` | the four winners with every metric |
| `top8_per_N.csv` | top-8 sizings per ring length by FOM |
| `rule_robustness.csv` | winner under 6 alternative ranking rules |
| `best_vdd_sweep.csv` | winners at 1.0–5.0 V |
| `timestep_check.csv` | 400 vs 800 steps/period |
| `best_waveforms.npz` | steady-state node voltages of the four winners |
