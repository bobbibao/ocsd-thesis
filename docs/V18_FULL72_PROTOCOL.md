# OCSD v18 on the full 72-scene paper benchmark: protocol (written before the run)

Written 2026-12-12, before any v18 image of the 1-, 3- or 5-object paper scenes existed.

## 1. Why

The v18 pipeline (tools/grounded_natural.py, frozen by policy lock `POLICY_LOCK`) was only measured on dense
scenes (8+ objects): the development set H2, the held-out set H8 and the 18 dense paper scenes. The thesis reports
one OCSD on all 72 paper scenes (m4_study_v1). Before any document can change, v18 must be measured on the same 72
scenes, with the same evaluator and the same naturalness proxies.

## 2. What runs

- `ocsd_v18`: the frozen v18 renderer of tools/v18_holdout.py, unchanged (same policy, same two proposals per
  image with backgrounds `seed` and `seed + 2`, same internal choice by Grounding DINO + CLIP). OWLv2 is not used
  during generation or selection.
- `ocsd_v18_single`: the first proposal only (one background), as an equal-compute view of the internal choice.
- Every arm of m4_study_v1 (`ocsd_final` = the thesis OCSD, `ocsd` = OCSD with the old M4, GLIGEN, Collage,
  ControlNet, T2I-Adapter, Zhang et al. 2025, OCSD-v2): images copied from `KLTN_OCSD/m4_study_v1/paper/outputs`,
  never regenerated; scores reused only for byte-identical files.
- Scenes: the 72 paper scenes (18 per count bin 1 / 3 / 5 / 8+), seeds 0 and 1. No scene is dropped, no setting is
  tuned in this run.

## 3. Evaluation (identical to m4_study_v1)

OWLv2 (threshold 0.30, Hungarian matching per class at IoU 0.10): OPR, mIoU, RA, count accuracy. SAM sketch
chamfer (lower is better), CLIP score and PickScore v1. Unit: scene; per-scene value = mean over seeds 0 and 1.
Exact two-sided sign tests, paired bootstrap 95% CIs.

- Primary family (Holm over 4): `ocsd_v18` vs `ocsd_final` on P1 OPR, P2 mIoU, P3 RA, P4 PickScore.
- Secondary family (Holm over all): `ocsd_v18` vs GLIGEN, Collage, ControlNet, T2I-Adapter, Zhang et al., OCSD-v2,
  `ocsd` and `ocsd_v18_single` on OPR, mIoU, RA, count accuracy, sketch chamfer, PickScore, CLIP.
- Reported by count bin as well. The 8+ bin is not new evidence: those 18 scenes were already used across the v15-v18
  rounds. The held-out evidence for dense scenes remains H8.

## 4. Decision rule for the thesis, slides and paper

v18 may replace the thesis OCSD only if all of these hold:

1. P1 (OPR) is significantly better than `ocsd_final` after Holm;
2. none of P1-P4 is significantly worse (PickScore in particular);
3. in a blind naturalness rating of the review sheets (same 0/1/2 scale and the same 36 scenes, seed 0, as
   m4_study_v1; sheets shuffled, key opened only after rating), `ocsd_v18` is not significantly worse than
   `ocsd_final` (sign test).

Otherwise v18 is reported only as a separate dense-scene variant with its limits, and the thesis OCSD stays.
Whatever the outcome, no claim that v18 beats GLIGEN or Collage on structure is made unless the secondary test for
that metric is significant after Holm. Compute is not matched (several object candidates, retries, two backgrounds
and detector/CLIP checks per image vs one sample for most baselines); this is stated next to every comparison.
