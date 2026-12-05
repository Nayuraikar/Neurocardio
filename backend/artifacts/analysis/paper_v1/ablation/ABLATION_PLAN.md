# Ablation plan: training-database and GBM feature-set ablations (frozen protocol multidb_v1)

**Status: written 2026-12-05, BEFORE any ablation run, any ablation code change and any ablation analysis.**
Repository HEAD when written: see `git log` (the plan file itself is untracked until you commit it). No ablation
prediction, metric or registry entry exists at this time.

**Everything produced from this plan is VALIDATION ONLY. It is optimistic (models were early-stopped on the same
validation split, 28 patients) and is NOT a test result.** Sealed test sets are not used, opened or needed.

What was read before writing this (data composition only, no model outputs): the `record/patient/y/db` arrays of the
dev file `kaggle/data/multidb_dev.npz` (not sealed), and the existing code. Counts below come from that.

## 1. Data facts that constrain the design

| split | database | beats | records | patients | N / S / V / F |
|---|---|---|---|---|---|
| train | mitdb | 38,483 | 16 | 16 | 34,478 / 692 / 2,937 / 376 |
| train | svdb | 146,532 | 62 | 62 | 129,026 / 9,594 / 7,894 / 18 |
| train | incartdb | 74,316 | 33 | 15 | 64,175 / 1,181 / 8,847 / 113 |
| validation | mitdb | 10,512 | 5 | 5 | 9,702 / 123 / 651 / 36 |
| validation | svdb | 37,780 | 16 | 16 | 33,137 / 2,599 / 2,039 / 5 |
| validation | incartdb | 41,566 | 17 | **7** | 36,900 / 216 / 4,412 / 38 |

Correction to the brief: validation INCART is 17 records but only **7 patients**; the bootstrap unit is the patient
(28 validation patients in total: 5 + 16 + 7).
Consequences: validation mitdb has 5 patients and 36 F beats; validation svdb has **5 F beats**; INCART has 7 patients.
Per-database numbers are descriptive and carry wide-CI warnings (rule in section 6).

## 2. Design

**A. Training-database ablation** (models `cnn_bilstm` and `gbm`; seeds 42, 11, 22; validation split unchanged for all conditions)

| id | training data | how obtained |
|---|---|---|
| A | mitdb only | new run |
| B | mitdb + svdb | new run |
| C | mitdb + incartdb | new run |
| D | mitdb + svdb + incartdb (the study) | **REUSED**: saved `validation_predictions.npz` of `multidb_v1__<model>__seed<s>`; not retrained |
| E | all three databases, patient-level random subsample to the training beat count of A | new run |

- E: patients of the full training set are drawn at random (fixed seed 20241127, independent of the model seed, so all
  model seeds use the same E subset); the draw whose total beat count is closest to A's 38,483 is kept (best of 2,000
  seeded draws; the only criterion is beat count, labels are not used except for the hard requirement that every class
  has at least one training beat). Exact equality is generally impossible at patient granularity; the achieved beat
  count, class counts and patient counts are reported and the shortfall is stated. E uses ONE subset, so the
  subset-to-subset variability is not measured (limitation).
- Class weights: recomputed per condition from that condition's own training counts, same sqrt rule. Augmentation is the
  study's, applied to that condition's training windows only. Optimizer, batch, epochs, patience: study values. No tuning.
- **Early stopping / best-iteration selection** uses the validation beats of the databases PRESENT IN TRAINING only, so no
  information from an absent database influences training (A: mitdb val, B: mitdb+svdb val, C: mitdb+incartdb val,
  E: all). Saved predictions and all reported metrics are on the full validation set. Asymmetry that cannot be removed
  and is disclosed: D (reused) was early-stopped on the full validation set, which makes D mildly more optimistic than A-C.
  A is early-stopped on 5 patients only, so its stopping point is noisy.
- Metrics reported (i) on the full validation set and (ii) per database; in conditions A-C one or two validation databases
  are absent from training, so the full-validation number mixes in-domain and out-of-domain patients.

**B. GBM feature ablation** (seeds 42, 11, 22; all training data; early stopping on full validation as in the study)

| id | features |
|---|---|
| all | the 121 handcrafted features (REUSED saved predictions) |
| no_rr | all RR-derived features removed (morphology only) |
| rr_only | only the RR-derived features |

RR-derived features, by reading `models_multidb.handcrafted_features` (indices 0-based in the 121-vector):
0-4 the five stored RR features (pre RR, post RR, pre/record-median, post/record-median, pre/local-mean-of-10) and
5 = pre RR / post RR. That is 6 features; the other 115 are morphology. Indirect RR content that `no_rr` does NOT remove:
the windows are 2 s long, so the `all`-region statistics (indices 33-41), the `t` region (+80..+400 ms), the `p` region
(-250..-80 ms) and the downsampled beat shape contain neighbouring beats when the RR interval is short. `no_rr` therefore
means "no explicit RR features", not "provably rhythm-free". This is stated wherever no_rr results appear.
The GBM runs of the study used scikit-learn 1.6.1 on Kaggle; local sklearn differs (see results); new GBM runs should be
done on Kaggle with the same version.

Run IDs contain the condition, e.g. `multidb_v1__cnn_bilstm__trainA_mitdb__seed42`; new runs write only to the new
registry `experiments_kaggle_ablation.json` and a new output folder.

## 3. Metrics
Primary: macro-F1 over the 4 classes (N, S, V, F). Secondary: macro-F1 over N/S/V; SVEB F1 (= class S one-vs-rest F1);
per-class F1. **F-class results are exploratory only** (5 to 36 validation F beats per database). All from argmax
predictions (no thresholds, no calibration, no review rule).

## 4. Hypotheses and decision rules
All comparisons are paired: same validation patients, same seeds, mean over seeds, patients bootstrapped (2,000
resamples, seed 20241127, the repo's resample indices).

- **H1 (more training databases help):** D > A, B > A and C > A for each model (cnn_bilstm, gbm).
- **H2 (volume, not only diversity):** D > E for each model. If D > E is supported, training-set size contributes beyond
  diversity; if not, a size-matched multi-database set does as well as the full one.
- **H3 (the GBM uses explicit RR features):** GBM all > no_rr.

Declared comparisons (the Holm family): cnn_bilstm {D-A, D-E, B-A, C-A}, gbm {D-A, D-E, B-A, C-A}, gbm {all-no_rr} = 9.
Descriptive only, not tested: E vs A, rr_only, per-database breakdowns.

A comparison is **supported** only if ALL hold: (1) mean gain > 2 x the larger of the two seed SDs; (2) the patient-
bootstrap 95% CI of the gain excludes 0 (lower bound > 0); (3) the gain stays > 0 when any single patient is left out
(leave-one-patient-out); (4) it survives Holm correction (alpha 0.05, two-sided bootstrap p-values) over the 9 declared
comparisons, computed separately for each of the three ranking metrics (macro-F1 4-class, macro-F1 N/S/V, SVEB F1).
The headline verdict uses macro-F1 4-class; the other two are reported as robustness. Otherwise the verdict is "not
supported" with the failing criterion named (same wording as `paper_metrics.verdict`). A lower result that meets
(2) to (4) in the opposite direction is reported as "supported: lower".

## 5. Reuse and sanity gate
D and `all` are the saved validation predictions of the published runs. Before any ablation number is written,
`ablation_analysis.py` must reproduce D's validation macro-F1 (CNN-BiLSTM 0.651, GBM 0.697) to 3 decimals; if not, stop.

## 6. Warnings attached to every table
"VALIDATION ONLY, optimistic, not a test result." Wide-CI warning for any per-database cell with fewer than 10 patients
or fewer than 30 beats in a class. Single E subset; A's early stopping on 5 patients; D early-stopped on all validation
databases; GBM sklearn version difference if any; no_rr is not rhythm-free.
