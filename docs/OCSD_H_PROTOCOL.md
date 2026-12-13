# OCSD-H study protocol (written before the run, 2026-12-13)

Code: `tools/ocsd_harmonize.py`, `tools/h_study.py`, notebook `notebooks/20_ocsd_h_one_run.ipynb`.
CPU test: `tests/test_h_study.py` (tiny random models, every stage, resume).

## 1. Why

On the 72-scene paper benchmark (study v18_full72, 2026-12-12) the object-first pipeline v18 kept far more objects than
the thesis OCSD (OPR 0.970 vs 0.785, mIoU 0.725 vs 0.484, RA 0.920 vs 0.508, all significant), but its PickScore was
significantly lower (21.54 vs 21.89). v18 builds the final image as a 2D composite: segmented M2 objects pasted on a
generated background with drawn shadows, M3 off and no diffusion step in M4. The aim here is to raise PickScore while
keeping OPR, mIoU and RA high.

## 2. Method (OCSD-H)

For each scene and seed, starting from the composite that v18 keeps (its own proposal choice, unchanged):

1. **M3 on**: identity tokens and LoRA (S1 = S2 = 100, as the thesis OCSD) are learned on the cut-outs that v18 placed.
2. **M4 diffusion pass**: the composite is noised to an intermediate step (img2img; `strength` of the 30 DDIM steps)
   and denoised with SD 1.5 under the thesis OCSD's scene conditioning: global prompt with identity tokens, scene
   ControlNet scribble (omega 0.6), region attention, attention energy, LoRA from 45% of the steps (the frozen
   `ocsd_final` configuration of m4_study_v1, rebuilt from its locked.json and checked by digest). During the pass the
   objects are re-imposed in the latent inside their eroded, feathered visible masks: fully for the first 35% of the
   pass, then with a cosine-decaying weight on the low frequencies only, until 75% of the pass; the last 25% is free.
3. **M5(d) safety check**: Grounding DINO two-view evidence (the pipeline's own detector, `tools/grounded_rank`). An
   object robustly found in the composite but lost after the pass gets its composite pixels back (dilated 6 px,
   feathered 3 px); if objects are still lost, the composite is kept. OWLv2 (the evaluator) and PickScore never make
   a choice; no image is picked by score.

Noise seed = seed + 4241 (fixed). One output per scene and seed.

## 3. Development (chooses `strength`; never reported as a result)

12 tuning-split scenes `qd_{1,3,5,8p}_{complex,medium,simple}_000`, seeds 0/1 (all in the m4_study_v1 development
set, none in the 72 paper scenes). v18 is rendered fresh on them. Arms: `ocsd_h30`, `ocsd_h45`, `ocsd_h60`, `ocsd_h75`
(strength 0.30 / 0.45 / 0.60 / 0.75, M3 on) and `ocsd_h45_nom3` (M3 off; ablation, never chosen). The thesis OCSD's development images
(`ocsd_m4_combo`) are imported for reference.

**Rule (fixed now):** per arm, means over the 12 scenes (seeds averaged). Eligible: at least 95% of the images exist,
OPR >= OPR(v18) - 0.03 and mIoU >= mIoU(v18) - 0.03. Chosen: the eligible candidate with the highest PickScore (ties:
the earlier candidate). If none is eligible: the complete candidate with the highest OPR, reported as a fallback. The
choice is written once to `KLTN_OCSD/ocsd_h_v1/locked.json`.

## 4. Paper benchmark (confirmation)

The 72 paper scenes x seeds 0/1. Arms generated: `ocsd_h` (frozen arm) and `ocsd_h_nom3` (same, M3 off). The v18
composites come from the v18_full72 caches (same cut-outs and backgrounds); the run records how many recomposed
composites are byte-identical to the sealed v18 images. Every earlier arm is imported (m4_study_v1 arms and
`ocsd_v18`); their scores are reused only for byte-identical images. Same evaluator: OWLv2 OPR / mIoU / RA / count
(thr 0.30, IoU 0.10), SAM sketch chamfer, CLIP, PickScore v1.

**Primary tests** (unit = scene, seeds averaged; exact two-sided sign test; Holm over four): `ocsd_h` vs `ocsd_final`
on P1 OPR, P2 mIoU, P3 RA, P4 PickScore. **Secondary** (Holm over the family): `ocsd_h` vs `ocsd_v18`, GLIGEN, Collage,
ControlNet, T2I-Adapter, Zhang 2025, OCSD-v2, original OCSD and `ocsd_h_nom3` on OPR, mIoU, RA, count accuracy,
chamfer, PickScore, CLIP.

## 5. Decision rule

**R-adopt**: OCSD-H replaces the thesis OCSD only if P1 is significantly better and none of P1-P4 is significantly
worse (so PickScore must not be significantly below the thesis OCSD), and the blind naturalness rating of the 36
review sheets (made before the review key is opened) is not significantly worse than the thesis OCSD's. Otherwise it
is reported as a variant, with its measured trade-off. No claim of beating GLIGEN or Collage is made unless the
secondary Holm-adjusted p is below 0.05.

## 6. Limits

The 72 paper scenes were already used to report v18 and the thesis OCSD; no OCSD-H image exists on them before this
run and no setting is chosen on them. PickScore is a learned proxy of human preference. QuickDraw-Scenes only.
Compute is not matched: OCSD-H runs v18 (two background proposals) plus M3 and one partial diffusion pass.
