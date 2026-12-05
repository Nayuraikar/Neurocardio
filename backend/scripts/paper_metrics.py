"""Paper metrics for the frozen multidb_v1 protocol, computed from SAVED PREDICTIONS only.

  backend/.venv/bin/python -I backend/scripts/paper_metrics.py \
      [--final-dir ~/NeuroCardio_BACKUP/study_results/neurocardio_results_final]

What it reads (never a *SEALED.npz file):
  backend/artifacts/analysis/multidb/selection.json            frozen thresholds / temperature (read only)
  backend/artifacts/analysis/multidb/validation_report.json    (read only)
  backend/artifacts/analysis/multidb_final/final_report.json   (read only; used to verify reproduction)
  backend/artifacts/analysis/multidb_final/FINAL_TEST_LOCK.json
  backend/artifacts/multidb_data_report.json, backend/splits/multidb_v1.json
  <final-dir>/final_multidb/predictions_{ds2,incart}.npz       saved test-set model outputs
  <final-dir>/runs/*/validation_predictions.npz                saved validation model outputs
  kaggle/data/multidb_dev.npz                                  ONLY the arrays record, patient, y (dev file, not sealed)

What it writes (new files only): backend/artifacts/analysis/paper_v1/
  REPRODUCTION_CHECK.md, paper_metrics.json, TABLES.md, CONFUSION_MATRICES.md

Step 1 gate: every macro-F1 / accuracy / per-class number and the patient-bootstrap CIs are recomputed and compared with
final_report.json. If any differs by 0.0005 or more, nothing else is written and the exit code is 1.

Nothing is trained or tuned here. Thresholds, temperatures and rules are the frozen values in selection.json, applied
exactly as final_test.score_candidate does. The bootstrap uses the same resample indices as analysis_common.compare
and evaluate_multidb.bootstrap_ci (patients, 2,000 resamples, seed 20241127).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import analysis_common as A  # noqa: E402
import split_checks  # noqa: E402

CLASSES = A.CLASSES
ART = ROOT / "backend/artifacts"
OUT = ART / "analysis/paper_v1"
SEEDS = [42, 11, 22]
RESAMPLES, BOOT_SEED, FOLDS = 2000, 20241127, 5
TOL = 5e-4
SETS = {"ds2_22_records": "MIT-BIH DS2, 22 records", "ds2_without_202": "MIT-BIH DS2 without 202, 21 records",
        "incart_heldout": "INCART held-out patients (10)"}
BASE8 = ["cnn_bilstm", "rr_fusion", "rr_fusion_attn", "rr_fusion_attn_shead", "cnn", "lstm", "resnet1d", "gbm"]
NINE = BASE8 + ["stacked_ensemble"]
LABEL = {"gbm": "GBM (handcrafted)", "cnn_bilstm": "CNN-BiLSTM", "rr_fusion": "CNN-BiLSTM+RR", "rr_fusion_attn": "RR+attention",
         "rr_fusion_attn_shead": "RR+attention+S head", "cnn": "CNN", "lstm": "LSTM", "resnet1d": "ResNet1D",
         "stacked_ensemble": "Stacked ensemble", "deployed_model": "Deployed CNN-BiLSTM", "majority_class": "Majority (always N)"}
PRE_PAIRS = [("rr_fusion", "cnn_bilstm"), ("rr_fusion_attn", "rr_fusion"), ("rr_fusion_attn_shead", "rr_fusion_attn"),
             ("gbm", "cnn_bilstm"), ("gbm", "deployed_model")]               # protocol: each ablation step, primary vs cnn_bilstm, primary vs deployed
EXPL_PAIRS = [("gbm", m) for m in ("rr_fusion", "rr_fusion_attn", "rr_fusion_attn_shead", "cnn", "lstm", "resnet1d", "stacked_ensemble")]
RANK_METRICS = ["macro_f1", "macro_f1_nsv", "SVEB_f1"]                         # used for ranking / Holm
EXPL_METRICS = ["SVEB_sens", "VEB_f1", "F_f1", "F_recall"]                     # shown, not used for ranking


# ------------------------------------------------------------------ metrics from confusion matrices (vectorised over leading axis)
def metrics_from_cms(C: np.ndarray) -> dict:
    """C: (R,4,4) rows = truth. One-vs-rest AAMI-style: SVEB = class S vs rest, VEB = class V vs rest."""
    C = np.asarray(C, np.float64)
    total = C.sum((1, 2))
    div = lambda a, b: np.where(b > 0, a / np.where(b > 0, b, 1), 0.0)
    out, f1s = {}, []
    for i, c in enumerate(CLASSES):
        tp, row, col = C[:, i, i], C[:, i, :].sum(1), C[:, :, i].sum(1)
        fp, fn = col - tp, row - tp
        tn = total - tp - fp - fn
        p, r = div(tp, col), div(tp, row)
        f = div(2 * tp, col + row)
        f1s.append(f)
        out.update({f"{c}_precision": p, f"{c}_recall": r, f"{c}_f1": f, f"{c}_spec": div(tn, tn + fp)})
    out["accuracy"] = div(np.trace(C, axis1=1, axis2=2), total)
    out["macro_f1"] = np.mean(f1s, axis=0)
    out["macro_f1_nsv"] = np.mean(f1s[:3], axis=0)
    for aami, c in (("SVEB", "S"), ("VEB", "V")):
        out[f"{aami}_sens"], out[f"{aami}_spec"] = out[f"{c}_recall"], out[f"{c}_spec"]
        out[f"{aami}_ppv"], out[f"{aami}_f1"] = out[f"{c}_precision"], out[f"{c}_f1"]
    return out


def point(cm: np.ndarray) -> dict:
    m = {k: float(v[0]) for k, v in metrics_from_cms(cm[None]).items()}
    ref = A.from_cm(cm)                                         # analysis_common is the reference implementation
    assert abs(m["macro_f1"] - ref["macro_f1"]) < 1e-12 and abs(m["accuracy"] - ref["accuracy"]) < 1e-12
    for i, c in enumerate(CLASSES):
        assert abs(m[f"{c}_f1"] - ref["f1"][i]) < 1e-12 and abs(m[f"{c}_recall"] - ref["recall"][i]) < 1e-12
    return m


class Boot:
    """Patient bootstrap with the repo's resample indices (default_rng(20241127).integers(0, n, (2000, n)))."""

    def __init__(self, n_patients: int):
        self.n = n_patients
        self.picks = np.random.default_rng(BOOT_SEED).integers(0, n_patients, (RESAMPLES, n_patients))
        self.W = np.zeros((RESAMPLES, n_patients))
        np.add.at(self.W, (np.arange(RESAMPLES)[:, None], self.picks), 1)

    def draws(self, cms_by_seed: list, keys=None) -> dict:
        """cms_by_seed: list of (P,4,4). -> metric -> (R,) array, mean over seeds on each resample."""
        per = [metrics_from_cms((self.W @ c.reshape(self.n, 16)).reshape(-1, 4, 4)) for c in cms_by_seed]
        return {k: np.mean([p[k] for p in per], axis=0) for k in (keys or per[0])}

    def ci(self, cms_by_seed: list) -> dict:
        d = self.draws(cms_by_seed)
        return {k: [float(x) for x in np.percentile(v, [2.5, 97.5])] for k, v in d.items()}


def mean_sd(v) -> dict:
    return {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else None}


# ------------------------------------------------------------------ paired comparison + Holm
def paired(boot: Boot, new: list, base: list, metrics: list) -> dict:
    """new/base: lists (one per seed) of (P,4,4) per-patient confusion matrices."""
    dn, db_ = boot.draws(new), boot.draws(base)
    out = {}
    for k in metrics:
        a = np.array([metrics_from_cms(c.sum(0)[None])[k][0] for c in new])
        b = np.array([metrics_from_cms(c.sum(0)[None])[k][0] for c in base])
        gain = float(a.mean() - b.mean())
        diff = dn[k] - db_[k]
        lo, hi = np.percentile(diff, [2.5, 97.5])
        le, ge = int((diff <= 0).sum()), int((diff >= 0).sum())
        p = float(min(1.0, 2 * (min(le, ge) + 1) / (RESAMPLES + 1)))
        loo = []
        for i in range(boot.n):
            keep = np.delete(np.arange(boot.n), i)
            va = np.mean([metrics_from_cms(c[keep].sum(0)[None])[k][0] for c in new])
            vb = np.mean([metrics_from_cms(c[keep].sum(0)[None])[k][0] for c in base])
            loo.append(float(va - vb))
        sds = [float(x.std(ddof=1)) for x in (a, b) if len(x) > 1]
        sd = max(sds) if sds else None
        out[k] = {"gain": gain, "ci95": [float(lo), float(hi)], "p_boot_two_sided": p, "loo_min_gain": float(min(loo)),
                  "seed_sd_larger": sd, "gain_exceeds_2sd": bool(gain > 2 * sd) if sd is not None else None,
                  "ci_above_zero": bool(lo > 0), "survives_loo": bool(min(loo) > 0)}
    return out


def holm(items: list[tuple[str, float]], alpha: float = 0.05) -> dict:
    """items: (id, p). -> id -> (adjusted p, reject)."""
    order = sorted(items, key=lambda t: t[1])
    m, running, res = len(order), 0.0, {}
    for rank, (i, p) in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p))
        res[i] = (running, running < alpha)
    return res


def verdict(c: dict, holm_reject: bool, holm_adj: float) -> str:
    """Strict: all four repo-style criteria (CI > 0, > 2xSD, leave-one-patient-out) AND Holm."""
    if c["gain"] <= 0 and c["ci95"][1] < 0 and holm_reject:
        return "SUPPORTED: lower"
    if c["gain"] <= 0:
        return "not supported (gain <= 0)"
    if c["gain_exceeds_2sd"] is False:
        return "within seed noise (gain <= 2xSD)" + ("" if c["ci_above_zero"] else "; CI includes 0")
    if not c["ci_above_zero"]:
        return "not supported (patient-bootstrap CI includes 0)"
    if not c["survives_loo"]:
        return "not supported (a single patient reverses it)"
    if not holm_reject:
        return "not supported after Holm correction"
    return "SUPPORTED"


# ------------------------------------------------------------------ validation reproduction (cross-fitting copied from evaluate_multidb.py:42-60)
def patient_folds(patient, y, k=FOLDS):
    order = sorted(set(patient), key=lambda p: (-int(((patient == p) & (y == 1)).sum()), -int((patient == p).sum()), p))
    load, assign = np.zeros((k, 2)), {}
    for p in order:
        m = patient == p
        f = min(range(k), key=lambda j: (load[j, 0], load[j, 1], j))
        assign[p] = f
        load[f] += (int((y[m] == 1).sum()), int(m.sum()))
    return np.array([assign[p] for p in patient])


def crossfit_pred(probs, y, folds):
    pred = np.empty(len(y), np.int64)
    for f in np.unique(folds):
        fit, use = folds != f, folds == f
        pred[use] = (probs[use] * A.fit_thresholds(probs[fit], y[fit])).argmax(1)
    return pred


# ------------------------------------------------------------------ helpers
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fmt(m: dict, k: str, ci=True, nd=3) -> str:
    v = m[k]
    s = f"{v['mean']:.{nd}f}"
    if v.get("sd") is not None:
        s += f" ±{v['sd']:.{nd}f}"
    if ci and v.get("ci95"):
        s += f" [{v['ci95'][0]:.{nd}f}, {v['ci95'][1]:.{nd}f}]"
    return s


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final-dir", default=str(Path.home() / "NeuroCardio_BACKUP/study_results/neurocardio_results_final"))
    a = ap.parse_args()
    fdir = Path(a.final_dir)
    pred_paths = {"ds2": fdir / "final_multidb/predictions_ds2.npz", "incart": fdir / "final_multidb/predictions_incart.npz"}
    for p in pred_paths.values():
        assert p.exists() and "SEALED" not in p.name, f"NOT FOUND: {p}"
    sel = json.loads((ART / "analysis/multidb/selection.json").read_text())
    final = json.loads((ART / "analysis/multidb_final/final_report.json").read_text())
    lock = json.loads((ART / "analysis/multidb_final/FINAL_TEST_LOCK.json").read_text())
    split_raw = (ROOT / "backend/splits/multidb_v1.json").read_bytes()
    split = json.loads(split_raw)
    scored = final["scored"]
    assert sorted(scored) == sorted(NINE), scored
    seeds = sel["seeds"]
    assert seeds == SEEDS

    # ---------------- load saved test predictions
    preds = {}
    for key, path in pred_paths.items():
        with np.load(path, allow_pickle=False) as z:
            preds[key] = {k: z[k] for k in z.files}
    # the saved predictions must cover exactly the split's test records / patients
    for key in ("ds2", "incart"):
        rec = set(preds[key]["record"].astype(str).tolist())
        assert rec == set(split[f"test_{key}"]), f"{key}: saved predictions do not cover the split's test records"
        split_checks.check_arrays(split, preds[key]["record"].astype(str), preds[key]["patient"].astype(str), (f"test_{key}",))

    def views():
        rec = preds["ds2"]["record"].astype(str)
        yield "ds2_22_records", preds["ds2"], np.ones(len(rec), bool)
        yield "ds2_without_202", preds["ds2"], rec != "mitdb/202"
        yield "incart_heldout", preds["incart"], np.ones(len(preds["incart"]["y"]), bool)

    # ---------------- compute everything per set
    results, checks, cm_store = {}, [], {}
    for set_name, data, mask in views():
        y = data["y"][mask].astype(np.int64)
        patient = data["patient"][mask].astype(str)
        order = sorted(set(patient))
        boot = Boot(len(order))
        S = {"n_beats": int(len(y)), "n_patients": len(order), "support": {c: int((y == i).sum()) for i, c in enumerate(CLASSES)},
             "models": {}, "pcms": {}}
        per_model_pred, per_model_prob = {}, {}
        for name in NINE:
            frozen = [sel["candidates"][name]["frozen"][str(s)] for s in seeds]
            raw = [data[f"probs__{name}__{s}"][mask].astype(np.float64) for s in seeds]
            raw = [p / p.sum(1, keepdims=True) for p in raw]
            per_model_pred[name] = [(p * np.array(f["thresholds"])).argmax(1) for p, f in zip(raw, frozen)]
            per_model_prob[name] = (raw, [A.scaled(p, f["temperature"]) for p, f in zip(raw, frozen)])
        dep_raw = data["probs__deployed"][mask].astype(np.float64)
        per_model_pred["deployed_model"] = [dep_raw.argmax(1)]
        per_model_prob["deployed_model"] = ([dep_raw], None)
        per_model_pred["majority_class"] = [np.zeros(len(y), np.int64)]
        per_model_prob["majority_class"] = (None, None)

        for name, plist in per_model_pred.items():
            pcms = [A.record_cms(y, p, patient, order) for p in plist]
            S["pcms"][name] = pcms
            cms = [c.sum(0) for c in pcms]
            pts = [point(c) for c in cms]
            ci = boot.ci(pcms)
            entry = {"seeds": len(plist), "confusion_matrix_mean": np.mean(cms, axis=0).round(1).tolist(),
                     "confusion_matrix_per_seed": [c.astype(int).tolist() for c in cms]}
            for k in pts[0]:
                entry[k] = {**mean_sd([p[k] for p in pts]), "ci95": ci[k]}
            raw, cal = per_model_prob[name]
            if raw is not None:
                entry["calibration_raw"] = {k: float(np.mean([A.calibration(p, y)[k] for p in raw])) for k in ("ece_15", "brier", "nll")}
                if cal is not None:
                    entry["calibration_temperature_scaled"] = {k: float(np.mean([A.calibration(p, y)[k] for p in cal])) for k in ("ece_15", "brier", "nll")}
            S["models"][name] = entry

            # ---- reproduction gate against final_report.json
            ref = final["sets"][set_name][name]
            def chk(label, mine, theirs):
                checks.append((set_name, name, label, mine, theirs, abs(mine - theirs)))
            chk("macro_f1 mean", entry["macro_f1"]["mean"], ref["macro_f1"]["mean"] if isinstance(ref["macro_f1"], dict) else ref["macro_f1"])
            chk("accuracy mean", entry["accuracy"]["mean"], ref["accuracy"]["mean"] if isinstance(ref["accuracy"], dict) else ref["accuracy"])
            if name != "majority_class":
                chk("macro_f1 sd", entry["macro_f1"]["sd"] or 0.0, ref["macro_f1"]["sd"] or 0.0)
                for c in CLASSES:
                    for m in ("precision", "recall", "f1"):
                        chk(f"{c} {m}", entry[f"{c}_{m}"]["mean"], ref["per_class"][c][m]["mean"])
                for k in ("macro_f1", "S_f1", "S_recall", "F_f1", "F_recall"):
                    for j in (0, 1):
                        chk(f"CI {k}[{j}]", entry[k]["ci95"][j], ref["bootstrap_ci95_patients"][k][j])
                chk("ECE raw", entry["calibration_raw"]["ece_15"], ref["calibration_raw"]["ece_15"])
                chk("Brier raw", entry["calibration_raw"]["brier"], ref["calibration_raw"]["brier"])
                chk("NLL raw", entry["calibration_raw"]["nll"], ref["calibration_raw"]["nll"])
                if "calibration_temperature_scaled" in entry:
                    chk("ECE scaled", entry["calibration_temperature_scaled"]["ece_15"], ref["calibration_temperature_scaled"]["ece_15"])
        S["_boot"] = boot
        results[set_name] = S

    # ---- also verify the paired comparison already in final_report (primary vs deployed) with the repo function
    for set_name, S in results.items():
        mine = A.compare(S["pcms"]["gbm"], S["pcms"]["deployed_model"], RESAMPLES)
        ref = final["sets"][set_name]["primary_vs_deployed"]
        for k in ("macro_f1", "S_f1", "F_f1", "S_recall", "F_recall"):
            for f in ("gain", "leave_one_record_out_min_gain"):
                checks.append((set_name, "gbm_vs_deployed", f"{k} {f}", mine[k][f], ref[k][f], abs(mine[k][f] - ref[k][f])))

    bad = [c for c in checks if c[5] >= TOL]
    OUT.mkdir(parents=True, exist_ok=True)
    L = ["# Reproduction check (step 1 gate)", "",
         f"Predictions used: `{pred_paths['ds2']}` and `{pred_paths['incart']}`.",
         "Frozen rule, thresholds and temperature: `backend/artifacts/analysis/multidb/selection.json`. Reference: "
         "`backend/artifacts/analysis/multidb_final/final_report.json`.",
         f"Tolerance: |mine - final_report| < {TOL} (3 decimals). Checks: {len(checks)}; failures: {len(bad)}; "
         f"largest difference: {max(c[5] for c in checks):.2e}.", ""]
    if bad:
        L += ["## MISMATCHES (outputs withheld)", "| set | model | quantity | recomputed | final_report | diff |", "|---|---|---|---|---|---|"]
        L += [f"| {c[0]} | {c[1]} | {c[2]} | {c[3]:.6f} | {c[4]:.6f} | {c[5]:.2e} |" for c in bad[:100]]
        (OUT / "REPRODUCTION_CHECK.md").write_text("\n".join(L) + "\n")
        print("\n".join(L))
        sys.exit(1)
    L += ["All recomputed values match `final_report.json`: macro-F1 mean and SD, accuracy, per-class precision/recall/F1, "
          "patient-bootstrap 95% CIs (macro-F1, S/F F1 and recall), calibration (ECE, Brier, NLL), the stored primary-vs-deployed "
          "gain and leave-one-patient-out gain (via `analysis_common.compare`), for the 9 candidates, the deployed model and the "
          "majority class, on all three test views."]
    (OUT / "REPRODUCTION_CHECK.md").write_text("\n".join(L) + "\n")
    print(f"reproduction OK: {len(checks)} checks, max diff {max(c[5] for c in checks):.2e}", flush=True)

    # ---------------- paired comparisons with Holm
    comps = {}
    for set_name, S in results.items():
        boot, pc = S["_boot"], S["pcms"]
        fam = {}
        for family, pairs in (("pre_declared", PRE_PAIRS), ("exploratory_gbm_vs_others", EXPL_PAIRS)):
            rows = []
            for new, base in pairs:
                res = paired(boot, pc[new], pc[base], RANK_METRICS + EXPL_METRICS)
                rows.append({"new": new, "base": base, "metrics": res})
            h = holm([(f"{r['new']}|{r['base']}|{k}", r["metrics"][k]["p_boot_two_sided"]) for r in rows for k in RANK_METRICS])
            for r in rows:
                for k, c in r["metrics"].items():
                    if k in RANK_METRICS:
                        c["holm_adjusted_p"], c["holm_reject"] = h[f"{r['new']}|{r['base']}|{k}"]
                        c["verdict"] = verdict(c, c["holm_reject"], c["holm_adjusted_p"])
                    else:
                        c["holm_adjusted_p"], c["holm_reject"] = None, None
                        c["verdict"] = "exploratory, not used for ranking"
            fam[family] = rows
        comps[set_name] = fam

    # validation: pre-declared ablation pairs, recomputed from saved validation predictions
    val_rep = json.loads((ART / "analysis/multidb/validation_report.json").read_text())
    runs = fdir / "runs"
    vp = {}
    y_v = pat_v = None
    for name in BASE8:
        for s in seeds:
            with np.load(runs / f"multidb_v1__{name}__seed{s}/validation_predictions.npz", allow_pickle=False) as z:
                p = z["probs"].astype(np.float64)
                if y_v is None:
                    y_v, pat_v = z["y"].astype(np.int64), z["patient"].astype(str)
                assert np.array_equal(y_v, z["y"])
            vp[name, s] = p / p.sum(1, keepdims=True)
    folds = patient_folds(pat_v, y_v)
    order_v = sorted(set(pat_v))
    vboot = Boot(len(order_v))
    vpc = {}
    for name in BASE8:
        rule = sel["candidates"][name]["rule"]
        pl = [crossfit_pred(vp[name, s], y_v, folds) if rule == "thresholds" else vp[name, s].argmax(1) for s in seeds]
        vpc[name] = [A.record_cms(y_v, p, pat_v, order_v) for p in pl]
        mine = np.mean([A.from_cm(c.sum(0))["macro_f1"] for c in vpc[name]])
        ref = val_rep["results"][name]["chosen"]["macro_f1"]["mean"]
        assert abs(mine - ref) < TOL, f"validation macro-F1 for {name} does not reproduce: {mine} vs {ref}"
    vcomp = []
    for new, base in PRE_PAIRS[:4]:
        vcomp.append({"new": new, "base": base, "metrics": paired(vboot, vpc[new], vpc[base], RANK_METRICS + EXPL_METRICS)})
    h = holm([(f"{r['new']}|{r['base']}|{k}", r["metrics"][k]["p_boot_two_sided"]) for r in vcomp for k in RANK_METRICS])
    for r in vcomp:
        for k, c in r["metrics"].items():
            if k in RANK_METRICS:
                c["holm_adjusted_p"], c["holm_reject"] = h[f"{r['new']}|{r['base']}|{k}"]
                c["verdict"] = verdict(c, c["holm_reject"], c["holm_adjusted_p"])
            else:
                c["holm_adjusted_p"], c["holm_reject"], c["verdict"] = None, None, "exploratory, not used for ranking"
    # cross-check with the repo's own validation comparisons (gain of macro-F1)
    val_check = []
    for r in vcomp:
        key = f"{r['new']} vs {r['base']}"
        rep = val_rep["ablation_comparisons"][key]
        val_check.append((key, r["metrics"]["macro_f1"]["gain"], rep["macro_f1"]["gain"] if "macro_f1" in rep else None))

    # ---------------- protocol / data evidence (C1) and table (a)
    split_checks.check_split(split)
    dev_path = ROOT / "kaggle/data/multidb_dev.npz"
    assert dev_path.name == "multidb_dev.npz"
    dev_sha = sha256(dev_path)
    with np.load(dev_path, allow_pickle=False) as z:                     # lazy: only these three arrays are read
        dev = {k: z[k] for k in ("record", "patient", "y")}
    sel_sha = sha256(ART / "analysis/multidb/selection.json")
    proto = {"split_check_passed": True, "split_file_sha256": hashlib.sha256(split_raw).hexdigest(),
             "dev_file_sha256_matches_split": dev_sha == split["data_sha256"]["multidb_dev.npz"], "dev_file_sha256": dev_sha,
             "sealed_file_sha256_pinned_in_split_(not_recomputed)": {k: v for k, v in split["data_sha256"].items() if "SEALED" in k},
             "selection_sha256": sel_sha, "lock": lock, "selection_sha256_matches_lock": sel_sha == lock["selection_sha256"],
             "selection_created_at": sel["created_at"], "test_opened_at": lock["opened_at"],
             "selection_split_sha_matches": sel["split_sha256"] == hashlib.sha256(split_raw).hexdigest(),
             "records": {p: len(split[p]) for p in split_checks.PARTS},
             "patients": {p: len({split["patients"][r] for r in split[p]}) for p in split_checks.PARTS},
             "patient_overlap_between_parts": {f"{x}/{y_}": sorted({split["patients"][r] for r in split[x]} & {split["patients"][r] for r in split[y_]})
                                               for i, x in enumerate(split_checks.PARTS) for y_ in split_checks.PARTS[i + 1:]}}
    assert proto["dev_file_sha256_matches_split"] and proto["selection_sha256_matches_lock"]
    parts_y = {}
    dev_part = {r: p for p in ("train", "validation") for r in split[p]}
    drec = dev["record"].astype(str)
    for p in ("train", "validation"):
        m = np.isin(drec, split[p])
        parts_y[p] = (dev["y"][m].astype(int), dev["patient"][m].astype(str))
    parts_y["test_ds2"] = (preds["ds2"]["y"].astype(int), preds["ds2"]["patient"].astype(str))
    parts_y["test_incart"] = (preds["incart"]["y"].astype(int), preds["incart"]["patient"].astype(str))
    data_rep = json.loads((ART / "multidb_data_report.json").read_text())
    counts = {}
    for p, (yy, pp) in parts_y.items():
        row = {"beats": {c: int((yy == i).sum()) for i, c in enumerate(CLASSES)}, "total": int(len(yy)), "patients": len(set(pp)),
               "patients_with_class": {c: len({q for q in set(pp) if ((pp == q) & (yy == i)).any()}) for i, c in enumerate(CLASSES)}}
        for i, c in ((1, "S"), (3, "F")):
            by = {q: int(((pp == q) & (yy == i)).sum()) for q in set(pp)}
            top = max(by, key=by.get)
            row[f"top_{c}_patient"] = {"patient": top, "share": by[top] / max(sum(by.values()), 1)}
        counts[p] = row
        rep = data_rep["splits"][p]
        assert rep["windows"] == row["beats"] and rep["total"] == row["total"] and rep["patients"] == row["patients"], f"{p}: counts differ from multidb_data_report.json"
    per_db = data_rep["databases"]

    # ---------------- write outputs
    out_json = {"protocol": proto, "counts": counts, "reproduction_checks": len(checks), "tolerance": TOL,
                "validation_pairs": vcomp, "validation_repro": val_check,
                "sets": {s: {k: v for k, v in S.items() if k not in ("pcms", "_boot")} for s, S in results.items()},
                "comparisons": comps, "predictions_used": {k: str(v) for k, v in pred_paths.items()},
                "validation_predictions_dir": str(runs)}
    (OUT / "paper_metrics.json").write_text(json.dumps(out_json, indent=1))
    write_tables(out_json, val_rep, per_db, data_rep)
    write_cms(out_json)
    print("wrote", ", ".join(sorted(p.name for p in OUT.iterdir())), flush=True)


def write_cms(R: dict) -> None:
    L = ["# Confusion matrices (rows = truth N,S,V,F; columns = prediction; mean over 3 seeds, deployed/majority single run)", "",
         "Generated by `backend/scripts/paper_metrics.py` from saved predictions with the frozen thresholds in `selection.json`.", ""]
    for s, S in R["sets"].items():
        L += [f"## {SETS[s]}", ""]
        for name in [*NINE, "deployed_model", "majority_class"]:
            L += [f"**{LABEL[name]}**", "", "| truth \\ pred | N | S | V | F |", "|---|---|---|---|---|"]
            for i, c in enumerate(CLASSES):
                L.append(f"| {c} | " + " | ".join(f"{x:,.1f}" for x in S["models"][name]["confusion_matrix_mean"][i]) + " |")
            L.append("")
    (OUT / "CONFUSION_MATRICES.md").write_text("\n".join(L))


def write_tables(R: dict, val_rep: dict, per_db: dict, data_rep: dict) -> None:
    L = ["# Paper tables (generated)", "",
         "Generated by `backend/scripts/paper_metrics.py` from saved predictions (paths in `paper_metrics.json`). Nothing was retrained. "
         "Format: mean ±SD over 3 training seeds [95% CI, patient bootstrap, 2,000 resamples]. The deployed model and the majority class are "
         "single runs (no SD). Study models use the frozen rule, thresholds and temperature in `selection.json`.", ""]
    # (a)
    L += ["## (a) Dataset and split counts", "", "| part | records | patients | N | S | V | F | total | patients with S | patients with F | top S patient (share) | top F patient (share) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for p in split_checks.PARTS:
        c = R["counts"][p]
        L.append(f"| {p} | {R['protocol']['records'][p]} | {c['patients']} | " + " | ".join(f"{c['beats'][k]:,}" for k in CLASSES)
                 + f" | {c['total']:,} | {c['patients_with_class']['S']} | {c['patients_with_class']['F']} | "
                 f"{c['top_S_patient']['patient']} ({c['top_S_patient']['share']:.1%}) | {c['top_F_patient']['patient']} ({c['top_F_patient']['share']:.1%}) |")
    L += ["", "Patients with at least one beat of each class:", "", "| part | N | S | V | F |", "|---|---|---|---|---|"]
    for p in split_checks.PARTS:
        c = R["counts"][p]["patients_with_class"]
        L.append(f"| {p} | {c['N']} | {c['S']} | {c['V']} | {c['F']} |")
    L += ["", "Per database (usable records, all parts together):", "", "| database | records | patients | N | S | V | F | source Hz | lead |", "|---|---|---|---|---|---|---|---|---|"]
    for d, s in per_db.items():
        L.append(f"| {d} | {s['records']} | {s['patients']} | " + " | ".join(f"{s['windows'][k]:,}" for k in CLASSES)
                 + f" | {s['source_fs_hz']:g} | {data_rep['lead'][d]} |")
    L += ["", "MIT-BIH record 201 is excluded from train and validation (same subject as DS2 record 202). Paced records 102, 104, 107, 217 are excluded."]

    # (b)
    L += ["", "## (b) Validation results (optimistic: validation drove early stopping, thresholds, stacking and selection)", "",
          "Source: `backend/artifacts/analysis/multidb/validation_report.json` (cross-fitted thresholds where the frozen rule is `thresholds`). "
          "Macro-F1 (N,S,V) is the mean of the N, S, V F1 means. Validation has 28 patients; N 79,739, S 2,938, V 7,102, F 79 beats.", "",
          "| model | rule | macro-F1 (4 class) | macro-F1 (N,S,V) | S F1 | V F1 | F F1 (exploratory) | accuracy |", "|---|---|---|---|---|---|---|---|"]
    sel = json.loads((ART / "analysis/multidb/selection.json").read_text())
    for name in NINE:
        ch = val_rep["results"][name]["chosen"]
        pc = ch["per_class"]
        nsv = np.mean([pc[c]["f1"]["mean"] for c in "NSV"])
        L.append(f"| {LABEL[name]} | {sel['candidates'][name]['rule']} | {ch['macro_f1']['mean']:.3f} ±{ch['macro_f1']['sd']:.3f} | {nsv:.3f} | "
                 f"{pc['S']['f1']['mean']:.3f} | {pc['V']['f1']['mean']:.3f} | {pc['F']['f1']['mean']:.3f} | {ch['accuracy']['mean']:.3f} |")
    mj = val_rep["majority_class"]
    L.append(f"| Majority (always N) | - | {mj['macro_f1']:.3f} | {np.mean([mj['per_class'][c]['f1'] for c in 'NSV']):.3f} | 0.000 | 0.000 | 0.000 | {mj['accuracy']:.3f} |")

    # (c)
    for s, S in R["sets"].items():
        L += ["", f"## (c) Test results: {SETS[s]}", "",
              f"{S['n_beats']:,} beats, {S['n_patients']} patients; " + ", ".join(f"{c} {S['support'][c]:,}" for c in CLASSES) + ". "
              + ("Not a fair comparison with the deployed model (record 202 drove its early stopping). " if s == "ds2_22_records" else "")
              + ("Unseen INCART patients, but INCART patients were in training. " if s == "incart_heldout" else ""), "",
              "| model | macro-F1 (4 class) | macro-F1 (N,S,V; headline #2) | accuracy | S F1 | V F1 |", "|---|---|---|---|---|---|"]
        for name in [*NINE, "deployed_model", "majority_class"]:
            m = S["models"][name]
            L.append(f"| {LABEL[name]} | {fmt(m, 'macro_f1')} | {fmt(m, 'macro_f1_nsv')} | {fmt(m, 'accuracy')} | {fmt(m, 'S_f1')} | {fmt(m, 'V_f1')} |")
    L += ["", "The test ranking above uses macro-F1 (4 class) and macro-F1 (N,S,V). F is shown separately below."]

    # F table
    L += ["", "### F class (exploratory, not used for ranking)", "",
          "| test view | F beats | patients with F | beats from largest F patient |", "|---|---|---|---|"]
    ds2c, inc = R["counts"]["test_ds2"], R["counts"]["test_incart"]
    L += [f"| DS2, 22 records | {ds2c['beats']['F']} | {ds2c['patients_with_class']['F']} | {ds2c['top_F_patient']['share']:.1%} ({ds2c['top_F_patient']['patient']}) |",
          f"| INCART held-out | {inc['beats']['F']} | {inc['patients_with_class']['F']} | {inc['top_F_patient']['share']:.1%} ({inc['top_F_patient']['patient']}) |", ""]
    L += ["`mitdb:201` is record 202's patient label. The DS2-without-202 view has 387 F beats (`final_report.md`).", ""]
    for s, S in R["sets"].items():
        L += [f"**{SETS[s]}**", "", "| model | F precision | F recall | F F1 |", "|---|---|---|---|"]
        for name in [*NINE, "deployed_model", "majority_class"]:
            m = S["models"][name]
            L.append(f"| {LABEL[name]} | {fmt(m, 'F_precision')} | {fmt(m, 'F_recall')} | {fmt(m, 'F_f1')} |")
        L.append("")

    # (d)
    L += ["", "## (d) AAMI-style SVEB and VEB (one-vs-rest from the 4-class predictions)", "",
          "SVEB = class S versus all other classes; VEB = class V versus all other classes. Sensitivity = recall; PPV = precision. "
          "Beats outside N/S/V/F were removed at data build, and fusion (F) beats count as non-S, non-V here.", ""]
    for s, S in R["sets"].items():
        L += [f"### {SETS[s]}", "", "| model | SVEB sens | SVEB spec | SVEB PPV | SVEB F1 | VEB sens | VEB spec | VEB PPV | VEB F1 |", "|---|---|---|---|---|---|---|---|---|"]
        for name in [*NINE, "deployed_model", "majority_class"]:
            m = S["models"][name]
            L.append(f"| {LABEL[name]} | " + " | ".join(fmt(m, k) for k in ("SVEB_sens", "SVEB_spec", "SVEB_ppv", "SVEB_f1", "VEB_sens", "VEB_spec", "VEB_ppv", "VEB_f1")) + " |")
        L.append("")

    # (e)
    L += ["## (e) Calibration (15-bin ECE, Brier, NLL; mean over seeds)", "",
          "Raw = model probabilities. Scaled = temperature fitted on validation (frozen in `selection.json`). The deployed model has no temperature here. "
          "Calibration is set-level and beat-level; no patient-level interval is computed.", ""]
    for s, S in R["sets"].items():
        L += [f"### {SETS[s]}", "", "| model | ECE raw | ECE scaled | Brier raw | Brier scaled | NLL raw | NLL scaled |", "|---|---|---|---|---|---|---|"]
        for name in [*NINE, "deployed_model"]:
            m = S["models"][name]
            r, c = m["calibration_raw"], m.get("calibration_temperature_scaled")
            L.append(f"| {LABEL[name]} | {r['ece_15']:.4f} | {c['ece_15']:.4f} | {r['brier']:.4f} | {c['brier']:.4f} | {r['nll']:.4f} | {c['nll']:.4f} |" if c
                     else f"| {LABEL[name]} | {r['ece_15']:.4f} | - | {r['brier']:.4f} | - | {r['nll']:.4f} | - |")
        L.append("")

    # (f)
    def comp_table(rows, title_note):
        out = ["| comparison (new vs base) | metric | gain | 95% CI | seed SD (larger) | > 2xSD | CI > 0 | survives leave-one-patient-out | Holm adj. p | verdict |",
               "|---|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            for k in RANK_METRICS + EXPL_METRICS:
                c = r["metrics"][k]
                sd = f"{c['seed_sd_larger']:.3f}" if c["seed_sd_larger"] is not None else "-"
                hp = f"{c['holm_adjusted_p']:.3f}" if c["holm_adjusted_p"] is not None else "-"
                out.append(f"| {LABEL[r['new']]} vs {LABEL[r['base']]} | {k} | {c['gain']:+.3f} | [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}] | {sd} | "
                           f"{c['gain_exceeds_2sd']} | {c['ci_above_zero']} | {c['survives_loo']} | {hp} | {c['verdict']} |")
        return out
    L += ["## (f) Which model gaps are supported", "",
          "Method: paired patient bootstrap (same resamples for both models, 2,000, seed 20241127); two-sided p = 2 x min(share of resamples with gain <= 0, share with gain >= 0) "
          "with +1 smoothing (smallest possible p is about 0.001). Holm correction (alpha 0.05) over ranking metrics (macro-F1, macro-F1 N,S,V, SVEB F1) x comparisons within each family and each view. "
          "A gap is SUPPORTED only if, in addition, the gain exceeds 2 x the larger seed SD, the CI excludes 0 and the gain survives leaving out any single patient. "
          "With 3 seeds the SD is itself a rough estimate. Seeds measure training randomness only; there is one fixed split. "
          "Verdicts test the claim that the FIRST model is better than the SECOND; 'not supported (gain <= 0)' means the first model is not better (it says nothing about whether the second is). "
          "Metrics in the second block (SVEB sensitivity, VEB F1, F) are shown without correction and are not used for ranking.", "",
          "### Validation: pre-declared ablation pairs (cross-fitted thresholds, 28 patients)", ""]
    L += comp_table(R["validation_pairs"], "")
    for s in R["comparisons"]:
        L += ["", f"### {SETS[s]}: pre-declared comparisons (ablation steps, primary vs CNN-BiLSTM, primary vs deployed)", ""
              + ("Not a fair comparison with the deployed model on this view." if s == "ds2_22_records" else ""), ""]
        L += comp_table(R["comparisons"][s]["pre_declared"], "")
        L += ["", f"### {SETS[s]}: exploratory, GBM against the other candidates (not pre-declared as test comparisons; test sets were seen)", ""]
        L += comp_table(R["comparisons"][s]["exploratory_gbm_vs_others"], "")
    L += ["", "### Summary of GBM versus the deep models on ranking metrics (macro-F1, 4 class)", "",
          "| view | model | gain (GBM - model) | verdict |", "|---|---|---|---|"]
    for s in R["comparisons"]:
        for fam in ("pre_declared", "exploratory_gbm_vs_others"):
            for r in R["comparisons"][s][fam]:
                if r["new"] == "gbm":
                    c = r["metrics"]["macro_f1"]
                    L.append(f"| {SETS[s]} | {LABEL[r['base']]} | {c['gain']:+.3f} [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}] | {c['verdict']} |")
    (OUT / "TABLES.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
