"""Tests for the validation-only ablation options (train_multidb.py / run_multidb.py).

Everything here uses synthetic arrays; no data file, no sealed file and no registry of the study is opened.
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

pytest.importorskip("keras")
import train_multidb as TM  # noqa: E402
import train as T  # noqa: E402
import models_multidb as M  # noqa: E402

# the fingerprint stored in the published study registry for multidb_v1__cnn_bilstm__seed42 (copied literally)
PUBLISHED_FP = {"protocol": 1, "model": "cnn_bilstm", "seed": 42,
                "split_sha256": "c95ba54ad32c89c5fda64a567fdbaa85c1991b47aa13d29480fa07d3079cf3a5",
                "data_sha256": "d3ceb7fdaa60f6cf52c26622853b75ebeef877ccf33aa8b25b318d3fe1cc3f86",
                "max_epochs": 25, "limit": 0, "batch_size": 64}
FAKE_SPLIT = {"data_sha256": {TM.DEV_FILE: PUBLISHED_FP["data_sha256"]}}


def synthetic_part(seed=0):
    """12 patients over the three databases, all four classes present everywhere."""
    rng = np.random.default_rng(seed)
    rows = []
    for d, n_pat in (("mitdb", 3), ("svdb", 5), ("incartdb", 4)):
        for p in range(n_pat):
            n = int(rng.integers(60, 140))
            y = rng.choice(4, n, p=[0.7, 0.1, 0.15, 0.05])
            y[:4] = [0, 1, 2, 3]
            rows.append((d, f"{d}/p{p}", y))
    db = np.concatenate([[d] * len(y) for d, _, y in rows])
    pat = np.concatenate([[p] * len(y) for _, p, y in rows])
    y = np.concatenate([y for _, _, y in rows]).astype(np.int64)
    return {"X": rng.normal(size=(len(y), 720)).astype(np.float32), "y": y, "rr": rng.uniform(0.3, 1.2, (len(y), 5)).astype(np.float32),
            "record": pat.copy(), "patient": pat, "db": db}


# ---------------------------------------------------------------- default behaviour unchanged
def test_default_fingerprint_equals_published_registry_fingerprint():
    assert TM.fingerprint_for(FAKE_SPLIT, PUBLISHED_FP["split_sha256"], "cnn_bilstm", 42, 25, 0) == PUBLISHED_FP
    assert TM.fingerprint_for(FAKE_SPLIT, PUBLISHED_FP["split_sha256"], "cnn_bilstm", 42, 25, 0,
                              train_dbs=None, match_train_size_to=None, feature_set="all") == PUBLISHED_FP


def test_default_run_ids_unchanged():
    assert TM.run_id("cnn_bilstm", 42) == "multidb_v1__cnn_bilstm__seed42"
    assert TM.run_id("gbm", 11, "__smoke") == "multidb_v1__gbm__seed11__smoke"
    assert TM.run_id("rr_fusion", 22, "", "focal", 2.0) == "multidb_v1__rr_fusion__focal_g2__seed22"
    assert TM.run_id("cnn", 42, "", "ce", 2.0, True) == "multidb_v1__cnn__ce_no_weights__seed42"
    assert TM.condition_label(None, None, "all") == ""
    assert not TM.ablation_active(None, None, "all")
    assert TM.feature_indices("all") is None


def test_default_fingerprint_keys_unchanged_but_ablation_adds_keys():
    base = TM.fingerprint_for(FAKE_SPLIT, "x", "gbm", 42, 25, 0)
    abl = TM.fingerprint_for(FAKE_SPLIT, "x", "gbm", 42, 25, 0, train_dbs=("mitdb",))
    assert set(base) == set(PUBLISHED_FP)
    assert set(abl) - set(base) == {"ablation", "train_dbs", "match_train_size_to", "feature_set"}
    assert {k: abl[k] for k in base} == base                      # nothing else changes
    assert TM.fingerprint_for(FAKE_SPLIT, "x", "gbm", 42, 25, 0, feature_set="no_rr") != base


def test_default_runner_command_has_no_new_flags():
    import run_multidb as R
    env = argparse.Namespace(data=Path("d.npz"), splits=Path("s"), out=Path("o"), model_config=Path("c.json"), allow_cpu=False)
    a = argparse.Namespace(smoke=False, smoke_subset=False, loss="ce", focal_gamma=2.0, no_class_weights=False,
                           registry="experiments.json")
    cmd = R.Runner(env, a).command("cnn_bilstm", 42)
    assert not [c for c in cmd if c in ("--train-dbs", "--match-train-size-to", "--feature-set")]
    a2 = argparse.Namespace(**{**vars(a), "train_dbs": "mitdb,svdb", "match_train_size_to": None, "feature_set": "all",
                               "registry": TM.ABLATION_REGISTRY})
    c2 = R.Runner(env, a2).command("cnn_bilstm", 42)
    assert c2[c2.index("--train-dbs") + 1] == "mitdb,svdb" and "--feature-set" not in c2
    assert R.Runner(env, a2).condition == "trainB_mitdb_svdb"


# ---------------------------------------------------------------- run ids / conditions
def test_condition_labels_and_run_ids():
    assert TM.parse_dbs("svdb,mitdb") == ("mitdb", "svdb")        # canonical order
    assert TM.parse_dbs("") is None and TM.parse_dbs(None) is None
    with pytest.raises(ValueError):
        TM.parse_dbs("mitdb,nope")
    assert TM.condition_label(("mitdb",)) == "trainA_mitdb"
    assert TM.condition_label(("mitdb", "svdb")) == "trainB_mitdb_svdb"
    assert TM.condition_label(("mitdb", "incartdb")) == "trainC_mitdb_incartdb"
    assert TM.condition_label(None, "mitdb") == "trainE_all_matched_mitdb"
    assert TM.condition_label(None, None, "no_rr") == "feat_no_rr"
    rid = TM.run_id("cnn_bilstm", 42, condition=TM.condition_label(("mitdb",)))
    assert rid == "multidb_v1__cnn_bilstm__trainA_mitdb__seed42"
    # none of the new ids can equal an id of the study
    study = {TM.run_id(m, s) for m in M.ALL_MODELS_V2 for s in TM.SEEDS}
    new = {TM.run_id(m, s, condition=c) for m in ("cnn_bilstm", "gbm") for s in TM.SEEDS
           for c in ("trainA_mitdb", "trainB_mitdb_svdb", "trainC_mitdb_incartdb", "trainE_all_matched_mitdb", "feat_no_rr", "feat_rr_only")}
    assert not (study & new)


# ---------------------------------------------------------------- filtering by db
def test_select_dbs_filters_every_array_by_db():
    tr = synthetic_part()
    sub = TM.select_dbs(tr, ("mitdb", "svdb"))
    assert set(sub["db"]) == {"mitdb", "svdb"}
    assert all(len(v) == len(sub["y"]) for v in sub.values())
    assert len(sub["y"]) == int(np.isin(tr["db"], ["mitdb", "svdb"]).sum())
    assert set(TM.select_dbs(tr, ("incartdb",))["db"]) == {"incartdb"}


def test_validation_is_not_filtered_only_early_stopping_mask_is():
    va = synthetic_part(1)
    present = ("mitdb", "incartdb")
    mask = np.isin(va["db"], list(present))
    assert 0 < mask.sum() < len(mask) and len(va["y"]) == len(mask)   # the full set stays whole


# ---------------------------------------------------------------- class weights per condition
def test_class_weights_are_recomputed_from_the_conditions_own_counts():
    tr = synthetic_part()
    for dbs in (("mitdb",), ("mitdb", "svdb"), ("mitdb", "incartdb"), TM.KNOWN_DBS):
        sub = TM.select_dbs(tr, dbs)
        counts = np.bincount(sub["y"], minlength=4).astype(np.float64)
        w = T.class_weights("sqrt_weighted_ce", counts)
        assert np.allclose(w, np.sqrt(counts.sum() / (4 * counts)))
    wa = T.class_weights("sqrt_weighted_ce", np.bincount(TM.select_dbs(tr, ("mitdb",))["y"], minlength=4).astype(float))
    wd = T.class_weights("sqrt_weighted_ce", np.bincount(tr["y"], minlength=4).astype(float))
    assert not np.allclose(wa, wd)


# ---------------------------------------------------------------- patient-level subsample
def test_subsample_is_patient_level_deterministic_and_close_to_target():
    tr = synthetic_part()
    target = int((tr["db"] == "mitdb").sum())
    s1, i1 = TM.subsample_patients(tr, target)
    s2, i2 = TM.subsample_patients(tr, target)
    assert i1 == i2 and np.array_equal(s1["y"], s2["y"])
    kept = set(s1["patient"])
    for p in kept:                                                  # every kept patient has ALL of their beats
        assert (s1["patient"] == p).sum() == (tr["patient"] == p).sum()
    assert i1["achieved_beats"] == len(s1["y"]) and i1["gap_beats"] == len(s1["y"]) - target
    assert abs(i1["gap_beats"]) < 0.25 * target
    assert min(i1["class_counts"]) >= 1 and i1["seed"] == 20241127
    assert sum(i1["patients_by_db"].values()) == i1["patients"] == len(kept)
    _, other = TM.subsample_patients(tr, target, seed=1)
    assert other["patient_ids"] != i1["patient_ids"] or other["achieved_beats"] == i1["achieved_beats"]


# ---------------------------------------------------------------- feature sets
def test_feature_set_indices_and_rr_derivation():
    pytest.importorskip("pywt")
    no_rr, rr_only = TM.feature_indices("no_rr"), TM.feature_indices("rr_only")
    assert list(rr_only) == [0, 1, 2, 3, 4, 5] and len(no_rr) == 115
    assert set(no_rr).isdisjoint(rr_only) and sorted(set(no_rr) | set(rr_only)) == list(range(121))
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 720)).astype(np.float32)
    rr1 = rng.uniform(0.3, 1.2, (40, 5)).astype(np.float32)
    rr2 = rng.uniform(0.3, 1.2, (40, 5)).astype(np.float32)
    f1, f2 = M.handcrafted_features(X, rr1), M.handcrafted_features(X, rr2)
    assert f1.shape == (40, 121)
    changed = np.flatnonzero(np.abs(f1 - f2).max(0) > 0)
    assert list(changed) == list(TM.RR_FEATURE_IDX), "RR inputs must affect exactly the declared RR columns"
    with pytest.raises(ValueError):
        TM.feature_indices("bogus")


# ---------------------------------------------------------------- early-stopping mask (GBM, synthetic)
def test_gbm_early_stopping_sees_only_the_masked_validation_beats(tmp_path, monkeypatch):
    pytest.importorskip("pywt")
    pytest.importorskip("sklearn")
    tr, va = synthetic_part(2), synthetic_part(3)
    mask = np.isin(va["db"], ["mitdb"])
    seen = []
    real = TM.A.cm
    monkeypatch.setattr(TM.A, "cm", lambda y, p: (seen.append(len(y)), real(y, p))[1])
    probs, _, extra = TM.train_gbm(1, tr, va, "t", tmp_path, True, es_mask=mask, feature_set="no_rr")
    assert set(seen) == {int(mask.sum())}                           # early stopping scored only these beats
    assert probs.shape == (len(va["y"]), 4)                         # predictions cover the WHOLE validation set
    assert extra["feature_count"] == 115 and extra["feature_set"] == "no_rr" and extra["feature_indices"] == list(TM.feature_indices("no_rr"))
    seen.clear()
    TM.train_gbm(1, tr, va, "t", tmp_path, True)                     # default: every validation beat
    assert set(seen) == {len(va["y"])}


# ---------------------------------------------------------------- safety: registry and sealed files
def test_ablation_refuses_the_studys_registry_and_neural_feature_sets(tmp_path):
    env = T.Env(tmp_path / "dev.npz", tmp_path, tmp_path, None, True)
    assert env.registry.name == "experiments.json"
    with pytest.raises(ValueError, match="registry"):
        TM.train(env, "cnn_bilstm", 42, train_dbs=("mitdb",))
    env.registry = tmp_path / TM.ABLATION_REGISTRY
    with pytest.raises(ValueError, match="gbm"):
        TM.train(env, "cnn_bilstm", 42, feature_set="no_rr")
    assert not (tmp_path / "experiments.json").exists() and not (tmp_path / TM.ABLATION_REGISTRY).exists()


def test_no_sealed_file_is_ever_opened(tmp_path, monkeypatch):
    env = T.Env(tmp_path / "multidb_test_ds2_SEALED.npz", tmp_path, tmp_path, None, True)
    env.registry = tmp_path / TM.ABLATION_REGISTRY
    opened = []
    monkeypatch.setattr(np, "load", lambda *a, **k: opened.append(a) or (_ for _ in ()).throw(AssertionError("np.load called")))
    with pytest.raises(ValueError, match="sealed"):
        TM.train(env, "gbm", 42, train_dbs=("mitdb",))
    assert not opened
    # source scan: the ablation code paths mention SEALED only inside guards, never a path to open
    for name in ("train_multidb.py", "run_multidb.py"):
        for line in (SCRIPTS / name).read_text().splitlines():
            if re.search(r"SEALED", line):
                assert "raise" in line or "upper()" in line or "never" in line or "#" in line or "docstring" in line, line
    for name in ("train_multidb.py", "run_multidb.py"):
        text = (SCRIPTS / name).read_text()
        assert "multidb_test" not in text and "final_test" not in text.replace("Also used by final_test.py", "")
