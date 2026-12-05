"""Analysis of the validation-only ablations (plan: backend/artifacts/analysis/paper_v1/ablation/ABLATION_PLAN.md).

  backend/.venv/bin/python -I backend/scripts/ablation_analysis.py \
      --final-dir ~/NeuroCardio_BACKUP/study_results/neurocardio_results_final \
      --ablation-dir <folder holding runs/ and experiments_kaggle_ablation.json> [--out-dir DIR]

Reads SAVED VALIDATION PREDICTIONS only (validation_predictions.npz); nothing is trained, no data file and no sealed file is
opened. Condition D and the GBM `all` feature set are the study's own saved predictions (never retrained).
Writes (new files only): <out-dir>/ABLATION_RESULTS.md and <out-dir>/ablation.json
(default out-dir: backend/artifacts/analysis/paper_v1/ablation).

Gate: before anything is written, the study's validation macro-F1 must be reproduced to 3 decimals, mean over seeds 42/11/22:
CNN-BiLSTM 0.651 (this is the cross-fitted-threshold value, 0.6507; its plain argmax mean is 0.6501) and GBM 0.697 (plain argmax,
0.6972; its cross-fitted-threshold value is 0.684). Per-run argmax values are also checked against the study registry.
Failure = exit 1. The ablations themselves use plain argmax predictions, as the plan says.
Every output is labelled: validation only, optimistic, not a test result.
Statistics are those of the plan: paired, patient bootstrap (2,000 resamples, seed 20241127), gain > 2 x larger seed SD,
CI above 0, leave-one-patient-out, Holm over the 9 declared comparisons per ranking metric.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import analysis_common as A  # noqa: E402
import paper_metrics as P  # noqa: E402  (patient bootstrap, paired test, Holm, verdict wording: the same code as the paper numbers)

SEEDS = [42, 11, 22]
DBS = ["mitdb", "svdb", "incartdb"]
GATE = {"cnn_bilstm": (0.651, "crossfit"), "gbm": (0.697, "argmax")}   # the figures quoted in the brief, each under the definition that yields it
BANNER = "VALIDATION ONLY, optimistic, not a test result."
RANK = ["macro_f1", "macro_f1_nsv", "SVEB_f1"]
RANK_LABEL = {"macro_f1": "macro-F1 (4 classes)", "macro_f1_nsv": "macro-F1 (N/S/V)", "SVEB_f1": "SVEB F1"}
PER_CLASS = [f"{c}_f1" for c in A.CLASSES]
WIDE_PATIENTS, WIDE_CLASS_BEATS = 10, 30
# (model, key, folder-name template after 'multidb_v1__<model>__', source). {s} = seed
CONDITIONS = {
    "A": ("trainA_mitdb", "mitdb only"), "B": ("trainB_mitdb_svdb", "mitdb + svdb"), "C": ("trainC_mitdb_incartdb", "mitdb + incartdb"),
    "D": (None, "all three (study, reused)"), "E": ("trainE_all_matched_mitdb", "all three, subsampled to A's beat count"),
}
FEATURES = {"all": (None, "all 121 features (study, reused)"), "no_rr": ("feat_no_rr", "morphology only (no explicit RR features)"),
            "rr_only": ("feat_rr_only", "RR features only (6)")}
# (id, model, new, base, kind)
DECLARED = [(f"{m}:{n}-{b}", m, n, b, "db") for m in ("cnn_bilstm", "gbm") for n, b in (("D", "A"), ("D", "E"), ("B", "A"), ("C", "A"))] \
    + [("gbm:all-no_rr", "gbm", "all", "no_rr", "feat")]
HYP = {"H1": ["D-A", "B-A", "C-A"], "H2": ["D-E"], "H3": ["all-no_rr"]}


def run_dir(root: Path, model: str, key: str, seed: int, kind: str) -> Path:
    tpl = (CONDITIONS if kind == "db" else FEATURES)[key][0]
    name = f"multidb_v1__{model}__seed{seed}" if tpl is None else f"multidb_v1__{model}__{tpl}__seed{seed}"
    return root / "runs" / name


def load(path: Path) -> dict | None:
    f = path / "validation_predictions.npz"
    if "SEALED" in str(f).upper() or not f.exists():
        return None
    with np.load(f, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    for k in ("record", "patient", "db"):
        d[k] = d[k].astype(str)
    d["y"] = d["y"].astype(np.int64)
    return d


class Cond:
    """One condition for one model: per-seed per-patient confusion matrices on the full validation set."""

    def __init__(self, label, runs: list[dict], order: list[str], patient_db: dict):
        self.label, self.runs = label, runs
        y, pat = runs[0]["y"], runs[0]["patient"]
        self.pcms = [A.record_cms(y, r["probs"].argmax(1), pat, order) for r in runs]
        self.n_seeds = len(runs)
        self.patient_db = patient_db


def macro(pcm_list, key="macro_f1"):
    return np.array([P.metrics_from_cms(c.sum(0)[None])[key][0] for c in pcm_list])


def summarize(cond: Cond, boot: P.Boot) -> dict:
    ci = boot.ci(cond.pcms)
    out = {"seeds": cond.n_seeds}
    for k in RANK + PER_CLASS + ["accuracy"]:
        v = macro(cond.pcms, k)
        out[k] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else None, "per_seed": v.tolist(), "ci95": ci[k]}
    return out


def per_db(cond: Cond, order: list[str]) -> dict:
    """Metrics restricted to the patients of one database, with a patient bootstrap inside that database."""
    res = {}
    for d in DBS:
        idx = [i for i, p in enumerate(order) if cond.patient_db[p] == d]
        sub = [c[idx] for c in cond.pcms]
        boot = P.Boot(len(idx))
        ci = boot.ci(sub)
        support = np.sum([c.sum(0) for c in sub[:1]], axis=0).sum(1).astype(int)   # row sums = true beats per class
        cell = {"patients": len(idx), "beats": int(support.sum()), "support": dict(zip(A.CLASSES, support.tolist()))}
        for k in RANK + PER_CLASS:
            v = macro(sub, k)
            cell[k] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else None, "ci95": ci[k]}
        warn = []
        if len(idx) < WIDE_PATIENTS:
            warn.append(f"only {len(idx)} patients")
        thin = [c for c, n in zip(A.CLASSES, support) if n < WIDE_CLASS_BEATS]
        if thin:
            warn.append("fewer than %d beats in class %s" % (WIDE_CLASS_BEATS, "/".join(thin)))
        cell["wide_ci_warning"] = "; ".join(warn) or None
        res[d] = cell
    return res


# ------------------------------------------------------------------ gate
def gate(final_dir: Path) -> list[str]:
    """Reproduce the study's validation macro-F1 from the saved predictions. -> list of failure messages (empty = pass)."""
    reg = {}
    regfile = final_dir / "experiments.json"
    if regfile.exists():
        reg = {r["run_id"]: r for r in json.loads(regfile.read_text())["runs"]}
    fails, lines = [], []
    for model, (target, definition) in GATE.items():
        arg, cross = [], []
        for s in SEEDS:
            d = load(run_dir(final_dir, model, "D", s, "db"))
            if d is None:
                fails.append(f"missing saved predictions for {model} seed {s} under {final_dir}")
                continue
            v = A.from_cm(A.cm(d["y"], d["probs"].argmax(1)))["macro_f1"]
            arg.append(v)
            cross.append(A.from_cm(A.cm(d["y"], P.crossfit_pred(d["probs"], d["y"], P.patient_folds(d["patient"], d["y"]))))["macro_f1"])
            rid = f"multidb_v1__{model}__seed{s}"
            if rid in reg and abs(reg[rid]["validation"]["macro_f1"] - v) >= 5e-4:
                fails.append(f"{rid}: recomputed argmax {v:.4f} vs registry {reg[rid]['validation']['macro_f1']:.4f}")
        if len(arg) == len(SEEDS):
            got = float(np.mean(cross if definition == "crossfit" else arg))
            lines.append(f"{model}: argmax mean {np.mean(arg):.4f} (per seed {[round(x, 4) for x in arg]}); cross-fitted-threshold mean "
                         f"{np.mean(cross):.4f}; brief's {target:.3f} is the {definition} value -> {got:.4f} -> {got:.3f}")
            if round(got, 3) != target:
                fails.append(f"{model}: {definition} mean {got:.4f} does not round to {target:.3f}")
    print("\n".join(lines))
    return fails


# ------------------------------------------------------------------ main
def fmt(c: dict, nd=3, ci=True) -> str:
    s = f"{c['mean']:.{nd}f}"
    if c.get("sd") is not None:
        s += f" ±{c['sd']:.{nd}f}"
    if ci and c.get("ci95"):
        s += f" [{c['ci95'][0]:.{nd}f}, {c['ci95'][1]:.{nd}f}]"
    return s


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final-dir", default=str(Path.home() / "NeuroCardio_BACKUP/study_results/neurocardio_results_final"))
    ap.add_argument("--ablation-dir", required=True)
    ap.add_argument("--out-dir", default=str(ROOT / "backend/artifacts/analysis/paper_v1/ablation"))
    a = ap.parse_args()
    final_dir, abl_dir, out_dir = Path(a.final_dir), Path(a.ablation_dir), Path(a.out_dir)
    fails = gate(final_dir)
    if fails:
        print("GATE FAILED; nothing written:\n  " + "\n  ".join(fails))
        sys.exit(1)
    print("gate passed: the study's validation macro-F1 is reproduced to 3 decimals.")

    split = json.loads((ROOT / "backend/splits/multidb_v1.json").read_text())
    plan_sha = P.sha256(ROOT / "backend/artifacts/analysis/paper_v1/ablation/ABLATION_PLAN.md")
    reg_file = abl_dir / "experiments_kaggle_ablation.json"
    reg = {r["run_id"]: r for r in json.loads(reg_file.read_text())["runs"]} if reg_file.exists() else {}

    # ---- load every available condition
    ref = load(run_dir(final_dir, "cnn_bilstm", "D", 42, "db"))
    assert set(ref["record"]) == set(split["validation"]), "saved predictions do not cover exactly the split's validation records"
    order = sorted(set(ref["patient"]))
    patient_db = {p: str(ref["db"][ref["patient"] == p][0]) for p in order}
    boot = P.Boot(len(order))
    conds: dict[tuple, Cond] = {}
    status = {}
    for model in ("cnn_bilstm", "gbm"):
        for kind, table in (("db", CONDITIONS), ("feat", FEATURES)):
            if kind == "feat" and model != "gbm":
                continue
            for key in table:
                if kind == "feat" and key == "all":
                    conds[(model, "feat", "all")] = conds[(model, "db", "D")] if (model, "db", "D") in conds else None
                    continue
                runs = [load(run_dir(abl_dir if (table[key][0] is not None) else final_dir, model, key, s, kind)) for s in SEEDS]
                have = [r for r in runs if r is not None]
                status[f"{model}/{key if kind == 'db' else 'feat_' + key}"] = f"{len(have)}/{len(SEEDS)} seeds"
                if len(have) != len(SEEDS):
                    continue
                for r in have:
                    assert np.array_equal(r["y"], ref["y"]) and np.array_equal(r["record"], ref["record"]) \
                        and np.array_equal(r["patient"], ref["patient"]), f"{model}/{key}: validation rows differ from the study's"
                conds[(model, kind, key)] = Cond(key, have, order, patient_db)
    if not any(k[1] == "db" and k[2] != "D" or k[1] == "feat" and k[2] != "all" for k in conds if conds[k] is not None):
        print("No ablation runs found under", abl_dir, "- nothing written (only the gate ran).")
        print("status:", status)
        return
    if ("gbm", "feat", "all") in conds and conds[("gbm", "feat", "all")] is None:
        conds[("gbm", "feat", "all")] = conds.get(("gbm", "db", "D"))

    # ---- summaries
    J = {"banner": BANNER, "plan_sha256": plan_sha, "seeds": SEEDS, "validation": {"patients": len(order), "by_db": {
        d: sum(v == d for v in patient_db.values()) for d in DBS}}, "status": status, "conditions": {}, "per_database": {},
        "comparisons": {}, "hypotheses": {}}
    for (model, kind, key), c in conds.items():
        if c is None:
            continue
        name = f"{model}/{key if kind == 'db' else 'feat_' + key}"
        J["conditions"][name] = summarize(c, boot)
        J["per_database"][name] = per_db(c, order)

    # ---- paired comparisons with Holm per ranking metric
    avail = [d for d in DECLARED if conds.get((d[1], d[4], d[2])) is not None and conds.get((d[1], d[4], d[3])) is not None]
    comps = {cid: P.paired(boot, conds[(m, k, n)].pcms, conds[(m, k, b)].pcms, RANK) for cid, m, n, b, k in avail}
    descr = {}
    for m in ("cnn_bilstm", "gbm"):                                  # descriptive, not tested
        if conds.get((m, "db", "E")) is not None and conds.get((m, "db", "A")) is not None:
            descr[f"{m}:E-A"] = P.paired(boot, conds[(m, "db", "E")].pcms, conds[(m, "db", "A")].pcms, RANK)
    if conds.get(("gbm", "feat", "rr_only")) is not None and conds.get(("gbm", "feat", "all")) is not None:
        descr["gbm:all-rr_only"] = P.paired(boot, conds[("gbm", "feat", "all")].pcms, conds[("gbm", "feat", "rr_only")].pcms, RANK)
    for metric in RANK:
        adj = P.holm([(cid, comps[cid][metric]["p_boot_two_sided"]) for cid in comps])
        for cid in comps:
            ap_, rej = adj[cid]
            comps[cid][metric].update({"holm_adjusted_p": ap_, "holm_reject": bool(rej),
                                       "verdict": P.verdict(comps[cid][metric], bool(rej), ap_)})
    J["comparisons"] = {"declared_available": [d[0] for d in avail], "declared_total": len(DECLARED),
                        "holm_family_complete": len(avail) == len(DECLARED), "tested": comps, "descriptive_not_tested": descr}
    for h, ids in HYP.items():
        J["hypotheses"][h] = {cid: comps[cid]["macro_f1"]["verdict"] for cid in comps if cid.split(":")[1] in ids}

    # ---- run facts from the ablation registry
    facts = {}
    for rid, r in reg.items():
        if r.get("status") == "completed" and not r.get("note"):
            facts[rid] = {k: r.get(k) for k in ("condition", "train_counts", "train_patients", "train_patients_by_db", "train_beats_by_db",
                                                "early_stopping_validation", "subsample", "sklearn", "epochs", "best_epoch",
                                                "best_iterations", "seconds", "feature_count")}
    J["run_facts"] = facts
    sk = sorted({str(f["sklearn"]) for f in facts.values() if f.get("sklearn")})
    import sklearn
    J["sklearn"] = {"runs": sk, "local": sklearn.__version__}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ablation.json").write_text(json.dumps(J, indent=1))
    (out_dir / "ABLATION_RESULTS.md").write_text(render(J, conds))
    print(f"wrote {out_dir / 'ABLATION_RESULTS.md'} and ablation.json; status {status}")


def render(J: dict, conds: dict) -> str:
    L = [f"# Ablation results: {BANNER}", "",
         f"**{BANNER}** Models were early-stopped on the same validation split (28 patients), so every number is optimistic. "
         "Test sets were not used.", "",
         f"Plan (written before any run): `ABLATION_PLAN.md`, SHA-256 `{J['plan_sha256']}`. Protocol multidb_v1; seeds 42, 11, 22; "
         "argmax predictions; mean ±SD over seeds [patient-bootstrap 95% CI of the seed-mean, 2,000 resamples, seed 20241127]. "
         f"Validation patients: {J['validation']['patients']} ({J['validation']['by_db']}).", "",
         "Reproduction gate passed: the study's validation macro-F1 is reproduced to 3 decimals (CNN-BiLSTM 0.651 = cross-fitted thresholds, "
         "its argmax mean is 0.650; GBM 0.697 = argmax). The ablations below use plain argmax for every condition.", ""]
    s = J["sklearn"]
    if s["runs"] and s["runs"] != ["1.6.1"]:
        L += [f"> **Warning (scikit-learn):** the study's GBM runs used scikit-learn 1.6.1 (Kaggle). New GBM runs in this registry used "
              f"{s['runs']}, so GBM ablation vs study (D / `all`) comparisons mix library versions. The analysis machine has {s['local']}; "
              "predictions are read, not recomputed, so the analysis version itself does not matter.", ""]
    L += ["Run status: " + ", ".join(f"{k}: {v}" for k, v in J["status"].items()), ""]
    for h, txt in (("H1", "more training databases help (D>A, B>A, C>A)"), ("H2", "volume beyond diversity (D>E)"),
                   ("H3", "the GBM uses explicit RR features (all>no_rr)")):
        if J["hypotheses"].get(h):
            L.append(f"- **{h}** {txt}: " + "; ".join(f"`{k}`: {v}" for k, v in J["hypotheses"][h].items()))
    L.append("")
    names = [n for n in J["conditions"]]
    L += [f"## 1. Full validation set, per condition ({BANNER})", "",
          "| model/condition | macro-F1 (4 cl.) | macro-F1 (N/S/V) | SVEB F1 | N F1 | S F1 | V F1 | F F1 (exploratory) |", "|---|---|---|---|---|---|---|---|"]
    for n in names:
        c = J["conditions"][n]
        L.append(f"| {n} | " + " | ".join(fmt(c[k]) for k in RANK + PER_CLASS) + " |")
    L += ["", "SVEB F1 is the S-class one-vs-rest F1 (same number as the S F1 column). F-class cells rest on 5 to 38 validation beats per database "
          "and are exploratory only.", "",
          f"## 2. Paired comparisons ({BANNER})", "",
          "Gain = mean over seeds of (first - second). Supported only if gain > 2 x larger seed SD, bootstrap CI > 0, leave-one-patient-out > 0 "
          f"and Holm-significant over the {J['comparisons']['declared_total']} declared comparisons (per metric)."
          + ("" if J["comparisons"]["holm_family_complete"] else f" **Holm family incomplete: only {len(J['comparisons']['declared_available'])} of "
             f"{J['comparisons']['declared_total']} comparisons available.**"), ""]
    for metric in RANK:
        L += [f"### {RANK_LABEL[metric]}", "", "| comparison | gain | 95% CI | seed SD (larger) | min leave-one-patient-out | Holm p | verdict |", "|---|---|---|---|---|---|---|"]
        for cid, v in J["comparisons"]["tested"].items():
            c = v[metric]
            sd = "n/a" if c["seed_sd_larger"] is None else f"{c['seed_sd_larger']:.3f}"
            L.append(f"| {cid} | {c['gain']:+.3f} | [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}] | {sd} | {c['loo_min_gain']:+.3f} | "
                     f"{c['holm_adjusted_p']:.3f} | {c['verdict']} |")
        L.append("")
    if J["comparisons"]["descriptive_not_tested"]:
        L += ["### Descriptive only (not tested, no verdict)", "", "| comparison | metric | gain | 95% CI |", "|---|---|---|---|"]
        for cid, v in J["comparisons"]["descriptive_not_tested"].items():
            for metric in RANK:
                L.append(f"| {cid} | {RANK_LABEL[metric]} | {v[metric]['gain']:+.3f} | [{v[metric]['ci95'][0]:+.3f}, {v[metric]['ci95'][1]:+.3f}] |")
        L.append("")
    L += [f"## 3. Per validation database ({BANNER})", "",
          "Descriptive only. Patient bootstrap inside each database; cells with a warning are not reliable. "
          "In conditions A to C a database absent from training is out-of-domain for that model.", "",
          "| model/condition | database | patients | beats (N/S/V/F) | macro-F1 (4 cl.) | macro-F1 (N/S/V) | SVEB F1 | warning |", "|---|---|---|---|---|---|---|---|"]
    for n in names:
        for d, c in J["per_database"][n].items():
            sup = "/".join(str(c["support"][k]) for k in A.CLASSES)
            L.append(f"| {n} | {d} | {c['patients']} | {sup} | " + " | ".join(fmt(c[k]) for k in RANK) + f" | {c['wide_ci_warning'] or ''} |")
    L += ["", f"## 4. Training sets actually used ({BANNER})", "", "| run (seed 42) | training beats | N/S/V/F | patients (by db) | early stopping on |", "|---|---|---|---|---|"]
    for rid, f in J["run_facts"].items():
        if rid.endswith("__seed42") and f.get("train_counts"):
            es = f.get("early_stopping_validation") or {}
            L.append(f"| {rid} | {sum(f['train_counts']):,} | {f['train_counts']} | {f.get('train_patients')} {f.get('train_patients_by_db') or ''} | "
                     f"{es.get('beats', 'all')} beats of {es.get('dbs', 'all databases')} |")
    sub = next((f["subsample"] for f in J["run_facts"].values() if f.get("subsample")), None)
    if sub:
        L += ["", f"Condition E subsample (fixed seed {sub['seed']}): target {sub['target_beats']:,} beats, achieved {sub['achieved_beats']:,} "
              f"({sub['gap_percent']:+.2f}%), {sub['patients']} patients {sub['patients_by_db']}, beats by database {sub['beats_by_db']}, class counts {sub['class_counts']}. "
              "One subset only: subset-to-subset variability is not measured."]
    L += ["", "## 5. Caveats (from the plan)", "",
          "- Validation only, optimistic; no test data.",
          "- D (and GBM `all`) were early-stopped on the full validation set, A to C on the validation beats of their own databases; this favours D slightly.",
          "- A is early-stopped on 5 patients only.",
          "- E is a single patient subset and still contains mitdb patients.",
          "- `no_rr` removes the explicit RR features only; the 2 s windows still contain neighbouring beats.",
          "- F-class results are exploratory (5 to 38 beats per validation database)."]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
