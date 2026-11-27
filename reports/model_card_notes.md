# Model card notes (input for the model card)

Collected as the work goes on; the model card and README "Limitations" sections are built from
this file. Numbers come from `reports/gate2_04.md` and its supplements unless stated.

## Known limitations

- **Overprediction of weak quiet-time flux in the midnight oval.** At 67-69 deg AACGM N,
  00-02 MLT, the quiet-time median observed over all years is 0.007-0.13 mW m^-2 (27-67 quiet
  10-s bins per cell). The criterion-3 probe predicts 0.33-0.44 mW m^-2 there. On actual quiet
  bins out of sample: 0.03-0.11 predicted vs 0.001-0.002 observed (1-3 bins per cell), and
  0.034 vs 0.001 for 10 bins in the 66-70 deg N, 22-03 MLT area. The model likely overpredicts
  weak quiet flux there by a factor of several. Nothing suggests aurora-level flux under quiet
  conditions. DMSP samples this sector sparsely, so the estimate is uncertain.
  (`reports/gate2_flagged_cells_supplement.md`)
- **Interval undercoverage in the evaluation of split A (cycle 24 -> 25).** 90% CQR intervals
  covered 0.86 of test bins overall, 0.78 in G5 storms and 0.74 where flux >= 1 mW m^-2. The
  calibration year (2019, solar minimum) does not represent cycle 25. Kp-binned calibration did
  not help (0.86). Split B, calibrated on 2023-04 to 2024-04, reached 0.895. The deployed model
  is calibrated on years with storms (decision 2026-11-26).
- **Extreme storms underpredicted.** LightGBM bias in G5 bins is -0.20 dex (split A) and
  -0.24 dex (split B).
- **Kp/Dst beyond day 1.** At days 2-3 the models have about zero storm-event skill (TSS ~0
  for Kp >= 5-). Only the 27-day recurrence baseline catches storms (TSS 0.15). A multi-day CME
  model is a stretch item.
- **Kp/Dst intervals in storms.** Coverage is 0.85-0.90 overall but 0.59-0.88 for storm events.
- **May 2024 storm: F18 only.** Madrigal has no F16/F17 SSJ files for those days (CLAUDE.md
  2026-11-25).
- **Training sample.** Flux models train on one 10-s bin per minute (3.98M bins). Quiet days
  are a 477-day sample with weight 8.47.
- **Location-only removal (old cut).** 8 testable southern cells at 45-50 deg show +0.37 dex
  (kept minus removed), all near 0.003 mW m^-2. Accepted as immaterial at gate 2.
- **Bad sat-day in the data: F18 2024-05-31.** Every in-domain 10-s bin that day has electron
  energy flux exactly 0 (28 passes; 0.02% of passes; no other all-zero sat-day). This is likely
  an instrument or processing fault, not a quiet day. It is in both test periods, and it is the
  largest single "miss" in notebook 07. Dropped in cleaning since 2026-11-26 (user decision):
  any sat-day with zero flux in every bin at |AACGM| >= 45.
- **Aurora colour** is a physics-derived estimate from predicted flux and mean energy. There
  is no ground truth.

## Baselines

- Primary: persistence (Kp/Dst) and Kp-binned climatology (flux).
- Secondary: "OVATION Prime 2010 (Python port, 10% low on one IDL reference cell)". OvationPyme
  passes 4 of its 5 IDL reference tests. Built from DMSP SSJ data from 1985 on, published in
  2010, so no overlap with the 2019-12 to 2024-12 test period. Its coupling input is one
  4-hour exponentially weighted Newell value per hour; ours is several equal-weight windows of
  30 min to 6 h plus other drivers (see notebook 07). Baseline only, never a training label.
