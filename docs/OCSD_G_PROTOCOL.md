# OCSD-G study protocol (written before the run, 2026-12-13)

Code: `tools/g_study.py` (uses `tools/ocsd_harmonize.py`, `tools/h_study.py`), notebook
`notebooks/21_ocsd_g_one_run.ipynb`. CPU test: `tests/test_g_study.py`.

## 1. Why

ocsd_h_v1 (2026-12-13): v18 composite + a short SD 1.5 pass with M3 kept OPR 0.951 but PickScore stayed significantly
below the thesis OCSD (21.63 vs 21.89). Per image, the PickScore gap was about -0.35 in every bin with 3, 5 or 8+
objects, also on images where the thesis OCSD itself kept every object, and about 0 with 1 object. On development
scenes stronger passes (strength up to 0.75) raised PickScore very little. So the loss comes from the pasted scene
(background and object look), not from object count. OCSD-G generates the whole scene again with the thesis OCSD's
own M4, and takes only the objects and their places from v18.

## 2. Method (OCSD-G)

Inputs per scene and seed are the files cached by ocsd_h_v1 (Drive `KLTN_OCSD/ocsd_h_v1/{dev,paper}/layers`): the v18
composite, the visible mask of every placed object and the placed cut-outs.

1. **M3**: identity tokens + LoRA learned on the placed cut-outs (S1 = S2 = 100, as the thesis OCSD).
2. **M4 + M5(a)(b)(c)**: `ocsd.method.build_scene` with the frozen `ocsd_final` configuration (harmonised M4: one
   trajectory from noise, scene prompt with identity tokens, scene ControlNet omega 0.6, region attention, energy,
   LoRA from 45% of the steps, released anchor), except `alpha`. The anchored objects are the v18 objects on a white
   page (composite pixels inside the visible masks); the background comes from noise with the scene prompt.
3. **M5(d) fallback**: Grounding DINO two-view evidence (the pipeline's own detector) on the generated image and on
   the v18 composite. If the generated image has fewer robust objects than the composite minus a tolerance t, the
   output is the ocsd_h image of the same scene and seed. OWLv2 and PickScore never make a choice.

## 3. Development (never reported as a result)

The 12 tuning-split scenes and seeds 0/1 of ocsd_h_v1. Generated: `ocsd_g_a02` (alpha 0.2 = thesis) and `ocsd_g_a01`
(alpha 0.1). Cascades: `ocsd_gc_a{02,01}_t{0,1}` (tolerance 0 or 1 object). Imported for reference: the thesis OCSD
(`ocsd_m4_combo`), `ocsd_v18`, `ocsd_h30`.

**Rule (fixed now):** per arm, means over the 12 scenes (seeds averaged). Eligible: at least 95% of the images exist,
OPR >= OPR(thesis OCSD) + 0.08 and mIoU >= mIoU(thesis OCSD). Chosen: the eligible candidate with the highest
PickScore (ties: the earlier candidate; cascades listed first). If none is eligible: the complete candidate with the
highest PickScore among those with OPR >= OPR(thesis OCSD), else the highest OPR, reported as a fallback. Written once
to `KLTN_OCSD/ocsd_g_v1/locked.json`.

## 4. Paper benchmark

The 72 paper scenes x seeds 0/1: `ocsd_g` (the frozen arm) and `ocsd_g_raw` (its generated image before the fallback).
All earlier arms imported (m4_study_v1, `ocsd_v18`, `ocsd_h`), scores reused only for byte-identical images; same
evaluator (OWLv2 OPR / mIoU / RA / count, SAM chamfer, CLIP, PickScore v1). Primary tests P1-P4: `ocsd_g` vs
`ocsd_final` on OPR, mIoU, RA, PickScore (scene unit, exact sign test, Holm over four). Secondary family (Holm):
`ocsd_g` vs `ocsd_h`, `ocsd_v18`, GLIGEN, Collage, ControlNet, T2I-Adapter, Zhang 2025, OCSD-v2, original OCSD,
`ocsd_g_raw`. How often the fallback was used is reported.

## 5. Decision rule

**R-adopt** (as for v18 and OCSD-H): OCSD-G replaces the thesis OCSD only if P1 is significantly better, none of P1-P4
is significantly worse, and the blind naturalness rating of the 36 review sheets (made before the key is opened) is
not significantly worse than the thesis OCSD's. Otherwise it is reported as a variant with its measured trade-off.

## 6. Limits

Third study on the same 72 paper scenes in two days (v18_full72, ocsd_h_v1, this); settings are chosen only on the
12 development scenes. The fallback image depends on ocsd_h. Compute is not matched (v18 + M3 + a full 30-step pass).
PickScore is a learned proxy of human preference.
