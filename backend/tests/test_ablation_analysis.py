"""Pipeline test for ablation_analysis.py on FAKE ablation runs built from the study's saved validation predictions.
The fake conditions mean nothing scientifically; they only prove the script runs, reproduces D, and gives sensible verdicts."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
FINAL = Path.home() / "NeuroCardio_BACKUP/study_results/neurocardio_results_final"
SCRIPT = ROOT / "backend/scripts/ablation_analysis.py"
pytestmark = pytest.mark.skipif(not (FINAL / "runs/multidb_v1__gbm__seed42/validation_predictions.npz").exists(),
                                reason="study validation predictions not on this machine")


def fake(dst: Path, model: str, cond: str, seed: int, mode: str):
    z = dict(np.load(FINAL / f"runs/multidb_v1__{model}__seed{seed}/validation_predictions.npz", allow_pickle=False))
    if mode == "degraded":                                       # push most non-N beats to N
        rng = np.random.default_rng(seed)
        p = z["probs"].copy()
        p[:, 0] += 3.0 * (rng.random(len(p)) < 0.7)
        z["probs"] = (p / p.sum(1, keepdims=True)).astype(np.float32)
    out = dst / "runs" / f"multidb_v1__{model}__{cond}__seed{seed}"
    out.mkdir(parents=True)
    np.savez_compressed(out / "validation_predictions.npz", **z)


def test_pipeline_on_fake_runs(tmp_path):
    abl = tmp_path / "abl"
    for model in ("cnn_bilstm", "gbm"):
        for s in (42, 11, 22):
            fake(abl, model, "trainA_mitdb", s, "degraded")
            fake(abl, model, "trainB_mitdb_svdb", s, "degraded")
            fake(abl, model, "trainC_mitdb_incartdb", s, "degraded")
            fake(abl, model, "trainE_all_matched_mitdb", s, "same")      # identical to D
    for s in (42, 11, 22):
        fake(abl, "gbm", "feat_no_rr", s, "degraded")
    out = tmp_path / "out"
    r = subprocess.run([sys.executable, "-I", str(SCRIPT), "--ablation-dir", str(abl), "--out-dir", str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    J = json.loads((out / "ablation.json").read_text())
    md = (out / "ABLATION_RESULTS.md").read_text()
    assert "VALIDATION ONLY" in md and "not a test result" in md
    assert abs(J["conditions"]["gbm/D"]["macro_f1"]["mean"] - 0.6972) < 5e-4          # D reproduced
    assert J["comparisons"]["holm_family_complete"] is True and len(J["comparisons"]["tested"]) == 9
    t = J["comparisons"]["tested"]
    assert t["gbm:D-E"]["macro_f1"]["gain"] == 0.0 and "gain <= 0" in t["gbm:D-E"]["macro_f1"]["verdict"]
    assert t["gbm:D-A"]["macro_f1"]["gain"] > 0 and t["gbm:all-no_rr"]["macro_f1"]["gain"] > 0
    assert set(J["per_database"]["gbm/A"]) == {"mitdb", "svdb", "incartdb"}
    assert "class" in J["per_database"]["gbm/A"]["svdb"]["wide_ci_warning"]            # svdb validation has 5 F beats
    assert J["per_database"]["gbm/A"]["mitdb"]["wide_ci_warning"].startswith("only 5 patients")
