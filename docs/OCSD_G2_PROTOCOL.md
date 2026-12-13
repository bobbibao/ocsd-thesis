# OCSD-G2 study protocol (written before the run, 2026-12-14)

Code: `tools/g2_study.py`, notebook `notebooks/22_ocsd_g2_one_run.ipynb`, CPU test `tests/test_g2_study.py`.
Requested by Bobby (2026-12-13): run again and improve what can be improved; high OPR stays the top priority.

## 1. Why

In ocsd_g_v1 the M5(d) fallback kept a redraw unless it lost two or more objects. That is loose for 3-5 objects (a
redraw that lost one of three objects was kept: OPR 86% at 3 objects, 77% at 5) and coarse for 8+ objects (29/36
images fell back to the whole pasted OCSD-H image). OCSD-G2 changes only M5(d).

## 2. Method

M1-M4 and M5(a)(b)(c) are exactly OCSD-G; its redraw images (ocsd_g_v1: dev `ocsd_g_a02`, paper `ocsd_g_raw`) are
reused byte for byte. M5(d) becomes a strict, local cascade judged only by Grounding DINO two-view evidence (the
pipeline's detector), against the robust object count of the v18 composite:

1. **Retry**: if the redraw has fewer robust objects, a second redraw with seed + 1000 (same configuration and M3
   tokens); the better by (robust count, grounding quality) is kept, first one on ties.
2. **Local repair**: if objects are still lost, the lost objects are pasted back from the composite (dilated 6 px,
   feathered 3 px) into the redraw, then the OCSD-H pass frozen in ocsd_h_v1 (strength 0.30, all objects anchored then
   released, M3 tokens, seed + 77) is run over it; kept if better by the same key.
3. **Fallback**: if objects are still lost, the OCSD-H image.

PickScore and OWLv2 never make a choice. Every step taken is logged per image.

## 3. Development (never reported)

The 12 tuning-split scenes x seeds 0/1. Arms: `g2_full` (1+2+3), `g2_rep` (2+3), `g2_retry` (1+3), `g2_t0` (3 only,
strict). References imported: thesis OCSD (`ocsd_m4_combo`), `ocsd_v18`, `ocsd_h30`, OCSD-G (`ocsd_gc_a02_t1`).
**Rule (fixed now):** eligible = at least 95% of images and PickScore >= PickScore(thesis OCSD) - 0.15. Chosen = the
eligible arm with the highest OPR; arms within 0.005 OPR of the best go to the higher PickScore, then the earlier arm.
If none is eligible: highest OPR, reported. Written once to `KLTN_OCSD/ocsd_g2_v1/locked.json`.

## 4. Paper benchmark and decision

72 paper scenes x seeds 0/1: `ocsd_g2` (frozen arm). Every earlier arm imported (incl. `ocsd_g`, `ocsd_h`,
`ocsd_v18`), same evaluator. Primary P1-P4 vs the thesis OCSD `ocsd_final` (OPR, mIoU, RA, PickScore; sign test, Holm
over four). Secondary (Holm): vs `ocsd_g`, `ocsd_h`, `ocsd_v18`, GLIGEN, Collage, ControlNet, T2I-Adapter, Zhang 2025,
OCSD-v2, original OCSD. OCSD-G2 replaces OCSD-G as the main OCSD of the deck if it is not significantly worse than
OCSD-G on PickScore and its OPR is higher (both reported with their tests). R-adopt vs the thesis OCSD is reported as
before (P1 significant, none of P1-P4 significantly worse).

## 5. Limits

Fourth study on the same 72 paper scenes; settings chosen only on the 12 development scenes. Compute grows (up to two
redraws + a repair pass per image). PickScore is a proxy of human preference.
