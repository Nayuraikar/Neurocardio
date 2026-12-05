"""One training run of the multi-database study (fixed patient-wise split, one model, one seed).

  python -u train_multidb.py --model rr_fusion --seed 42 [--data multidb_dev.npz] [--out DIR]

Protocol (docs/multidb-protocol.md): batch 64, Adam 1e-3, at most 25 epochs, early stopping patience 5 on validation
macro-F1 with best weights restored, learning rate halved after 2 epochs without improvement, sqrt-inverse-frequency
class weights from training counts, the same training-only augmentation as the deployed model.
Only multidb_dev.npz is read. Its SHA-256 must equal the one recorded in the split file, so a file holding test
patients is rejected. A completed run with the same settings is skipped.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import signal
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import keras


@keras.saving.register_keras_serializable(package="NeuroCardio")
class SparseFocalLoss(keras.losses.Loss):
    def __init__(self, gamma=2.0, **kwargs):
        super().__init__(**kwargs)
        self.gamma = float(gamma)

    def call(self, y_true, y_pred):
        y_true = keras.ops.cast(keras.ops.reshape(y_true, (-1,)), "int32")
        y_pred = keras.ops.clip(y_pred, 1e-7, 1.0)
        p_t = keras.ops.sum(y_pred * keras.ops.one_hot(y_true, 4), axis=-1)
        p_t = keras.ops.clip(p_t, 1e-7, 1.0)
        return -keras.ops.power(1.0 - p_t, self.gamma) * keras.ops.log(p_t)

    def get_config(self):
        config = super().get_config()
        config.update({"gamma": self.gamma})
        return config

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analysis_common as A  # noqa: E402
import models_multidb as M  # noqa: E402
import split_checks  # noqa: E402
import train as T  # noqa: E402

SPLIT = "multidb_v1"
DEV_FILE = "multidb_dev.npz"
PROTOCOL = 1                                    # bump when a change would make old runs incomparable
SEEDS = [42, 11, 22]
BATCH, LR, MAX_EPOCHS, PATIENCE, LR_PATIENCE, LR_FACTOR = 64, 1e-3, 25, 5, 2, 0.5
S_HEAD_LAMBDA = 0.5
GBM = {"learning_rate": 0.1, "max_leaf_nodes": 31, "l2_regularization": 1.0, "min_samples_leaf": 50, "max_features": 0.8}
GBM_STEP, GBM_MAX_ITER, GBM_PATIENCE = 20, 400, 5
SMOKE_VAL_STRIDE = 20

# ---- validation-only ablations (docs: backend/artifacts/analysis/paper_v1/ablation/ABLATION_PLAN.md). Every option defaults to
# the study's behaviour; fingerprints, run ids and configs of default runs are unchanged.
ABLATION_REGISTRY = "experiments_kaggle_ablation.json"
KNOWN_DBS = ("mitdb", "svdb", "incartdb")                       # canonical order used in run ids
SUBSAMPLE_SEED, SUBSAMPLE_DRAWS = 20241127, 2000
FEATURE_SETS = ("all", "no_rr", "rr_only")
N_FEATURES = 121
RR_FEATURE_IDX = tuple(range(6))                                # handcrafted_features: 5 stored RR features + pre/post ratio
CONDITION_NAMES = {("mitdb",): "trainA_mitdb", ("mitdb", "svdb"): "trainB_mitdb_svdb",
                   ("mitdb", "incartdb"): "trainC_mitdb_incartdb", ("mitdb", "svdb", "incartdb"): "trainD_all"}


def parse_dbs(text) -> tuple | None:
    """'mitdb,svdb' -> ('mitdb', 'svdb') in canonical order; None/'' -> None (use every training database)."""
    if not text:
        return None
    names = [t.strip() for t in str(text).split(",") if t.strip()]
    bad = sorted(set(names) - set(KNOWN_DBS))
    if bad or not names:
        raise ValueError(f"unknown database(s) {bad}; choose from {list(KNOWN_DBS)}")
    return tuple(d for d in KNOWN_DBS if d in names)


def feature_indices(feature_set: str = "all") -> np.ndarray | None:
    """Columns of the 121 handcrafted features kept by a feature set; None = all (the study's behaviour)."""
    if feature_set == "all":
        return None
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"feature_set must be one of {FEATURE_SETS}")
    rr = np.array(RR_FEATURE_IDX)
    return rr if feature_set == "rr_only" else np.setdiff1d(np.arange(N_FEATURES), rr)


def ablation_active(train_dbs=None, match_train_size_to=None, feature_set: str = "all") -> bool:
    return bool(train_dbs) or bool(match_train_size_to) or feature_set != "all"


def condition_label(train_dbs=None, match_train_size_to=None, feature_set: str = "all") -> str:
    """Part of the run id; '' for the study's default run."""
    parts = []
    if train_dbs or match_train_size_to:
        dbs = tuple(train_dbs) if train_dbs else KNOWN_DBS
        label = CONDITION_NAMES.get(dbs, "train_" + "_".join(dbs))
        if match_train_size_to:
            label = ("trainE_all" if dbs == KNOWN_DBS else label) + f"_matched_{match_train_size_to}"
        parts.append(label)
    if feature_set != "all":
        parts.append(f"feat_{feature_set}")
    return "__".join(parts)


def select_dbs(d: dict, dbs) -> dict:
    keep = np.isin(d["db"], list(dbs))
    return {k: v[keep] for k, v in d.items()}


def subsample_patients(tr: dict, target: int, seed: int = SUBSAMPLE_SEED, draws: int = SUBSAMPLE_DRAWS) -> tuple[dict, dict]:
    """Patient-level random subsample of the training set whose beat count is as close as possible to `target`.
    Patients are shuffled with a seeded generator; the prefix whose total is nearest to target is a candidate; the best of
    `draws` candidates (smallest |total - target|, first wins ties) is kept. Labels are used only to require that every
    class keeps at least one beat. Returns (subset, info)."""
    patients = np.array(sorted(set(tr["patient"])))
    index = {p: i for i, p in enumerate(patients)}
    pid = np.array([index[p] for p in tr["patient"]])
    size = np.bincount(pid, minlength=len(patients))
    per_class = np.stack([np.bincount(pid[tr["y"] == c], minlength=len(patients)) for c in range(4)], axis=1)
    rng = np.random.default_rng(seed)
    best, accepted = None, 0
    for _ in range(draws):
        perm = rng.permutation(len(patients))
        cum = np.cumsum(size[perm])
        k = int(np.argmin(np.abs(cum - target)))
        chosen = perm[:k + 1]
        if (per_class[chosen].sum(0) < 1).any():
            continue
        accepted += 1
        gap = int(abs(cum[k] - target))
        if best is None or gap < best[0]:
            best = (gap, chosen)
    if best is None:
        raise ValueError("no patient subsample keeps every class")
    keep = np.isin(pid, best[1])
    sub = {k: v[keep] for k, v in tr.items()}
    by_db = {d: int(len({p for p, dd in zip(sub["patient"], sub["db"]) if dd == d})) for d in KNOWN_DBS}
    info = {"target_beats": int(target), "achieved_beats": int(keep.sum()), "gap_beats": int(keep.sum() - target),
            "gap_percent": round(100 * (keep.sum() - target) / target, 3), "patients": int(len(best[1])),
            "patients_by_db": by_db, "beats_by_db": {d: int((sub["db"] == d).sum()) for d in KNOWN_DBS},
            "class_counts": np.bincount(sub["y"], minlength=4).tolist(), "seed": seed, "draws": draws,
            "draws_accepted": accepted, "patient_ids": sorted(patients[best[1]].tolist())}
    return sub, info


def make_env(a, smoke: bool = False) -> T.Env:
    data = a.data or T.find_data(DEV_FILE)
    env = T.Env(data, a.splits, a.out, a.model_config, a.allow_cpu)
    if smoke:
        env = T.Env(env.data, env.splits, env.out / "smoke", env.model_config, a.allow_cpu)
    registry = getattr(a, "registry", None)
    if registry:
        path = Path(registry)
        env.registry = path if path.is_absolute() else env.out / path
    return env


def load_split(env: T.Env) -> tuple[dict, str]:
    raw = (env.splits / f"{SPLIT}.json").read_bytes()
    split = json.loads(raw)
    split_checks.check_split(split)
    return split, hashlib.sha256(raw).hexdigest()


def load_dev(env: T.Env, split: dict) -> dict:
    data = env.dataset()
    want = split["data_sha256"][DEV_FILE]
    assert data["sha256"] == want, f"{env.data} is not the dev file this split was built with (sha256 {data['sha256'][:12]} != {want[:12]})"
    split_checks.check_arrays(split, data["record"].astype(str), data["patient"].astype(str), ("train", "validation"))
    return data


def part(data: dict, split: dict, name: str, stride: int = 1) -> dict:
    idx = np.flatnonzero(np.isin(data["record"], split[name]))[::stride]
    return {"X": data["X"][idx], "y": data["y"][idx].astype(np.int64), "rr": data["rr"][idx],
            **{k: data[k][idx].astype(str) for k in ("record", "patient", "db")}}


def run_id(model: str, seed: int, tag: str = "", loss: str = "ce", focal_gamma: float = 2.0,
           no_class_weights: bool = False, condition: str = "") -> str:
    variant = model
    if loss == "focal":
        variant = f"{model}__focal_g{focal_gamma:g}"
    elif no_class_weights:
        variant = f"{model}__ce_no_weights"
    if condition:
        variant = f"{variant}__{condition}"
    return f"{SPLIT}__{variant}__seed{seed}{tag}"


def model_file(env: T.Env, rid: str, model: str) -> Path:
    return env.runs / rid / ("model.joblib" if model == "gbm" else "model.keras")


def completed(env: T.Env, rid: str, fingerprint: dict | None = None) -> dict | None:
    for r in T.read_registry(env)["runs"]:
        if r["run_id"] == rid and r["status"] == "completed" and (fingerprint is None or r.get("fingerprint") == fingerprint):
            if (env.runs / rid / "validation_predictions.npz").exists() and model_file(env, rid, r["variant"]).exists():
                return r
    return None


def fingerprint_for(split: dict, split_sha: str, model: str, seed: int, max_epochs: int, limit: int,
                    loss: str = "ce", focal_gamma: float = 2.0, no_class_weights: bool = False,
                    train_dbs=None, match_train_size_to=None, feature_set: str = "all") -> dict:
    fp = {"protocol": PROTOCOL, "model": model, "seed": seed, "split_sha256": split_sha,
          "data_sha256": split["data_sha256"][DEV_FILE], "max_epochs": max_epochs, "limit": limit,
          "batch_size": BATCH}
    if loss != "ce" or no_class_weights:
        fp.update({"loss": loss, "focal_gamma": focal_gamma if loss == "focal" else None,
                   "no_class_weights": no_class_weights})
    if ablation_active(train_dbs, match_train_size_to, feature_set):          # absent for the study's runs
        fp.update({"ablation": 1, "train_dbs": list(train_dbs) if train_dbs else list(KNOWN_DBS),
                   "match_train_size_to": match_train_size_to or None, "feature_set": feature_set})
        if match_train_size_to:
            fp.update({"subsample_seed": SUBSAMPLE_SEED, "subsample_draws": SUBSAMPLE_DRAWS})
    return fp


def predict_proba(model_name: str, model, X: np.ndarray, rr: np.ndarray, rr_mean, rr_std,
                  feature_idx=None) -> tuple[np.ndarray, np.ndarray | None]:
    """-> (n,4) probabilities and the auxiliary S probability if the model has one. Also used by final_test.py.
    feature_idx: GBM feature-ablation columns (None = all 121, the study's behaviour)."""
    if model_name == "gbm":
        feats = M.handcrafted_features(X, rr)
        return model.predict_proba(feats if feature_idx is None else feats[:, feature_idx]).astype(np.float32), None
    x = X[..., None]
    if model_name in M.USES_RR:
        x = [x, (rr - np.asarray(rr_mean, np.float32)) / np.asarray(rr_std, np.float32)]
    out = model.predict(x, batch_size=512, verbose=0).astype(np.float32)
    if model_name in M.S_HEAD:
        return out[:, :4], out[:, 4]
    return out, None


def train_neural(env, name, seed, tr, va, max_epochs, rid, out, loss: str = "ce",
                 focal_gamma: float = 2.0, no_class_weights: bool = False, es_mask=None):
    """es_mask: boolean mask over `va` selecting the beats early stopping looks at (None = all, the study's behaviour).
    Saved predictions and the registry metrics are always on the whole `va`."""
    ves = va if es_mask is None else {k: v[es_mask] for k, v in va.items()}
    import keras
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    counts = np.bincount(tr["y"], minlength=4)                       # training only, before augmentation
    X, y, rr = T.augment(env.cfg, tr["X"][..., None], tr["y"], tr["rr"], seed)
    mean, std = rr.mean(0), rr.std(0) + 1e-8                         # training only
    weights = np.ones(len(counts), dtype=np.float64) if no_class_weights else T.class_weights("sqrt_weighted_ce", counts.astype(np.float64))
    model = M.build(name)
    use_rr = name in M.USES_RR
    x_train = [X, (rr - mean) / std] if use_rr else X
    extra = {"train_counts_post_augmentation": np.bincount(y, minlength=4).tolist(), "class_weights": weights.tolist(),
             "rr_mean": mean.tolist(), "rr_std": std.tolist(), "parameter_count": int(model.count_params()),
             "trainable_parameter_count": int(sum(int(np.prod(v.shape)) for v in model.trainable_weights)),
             "steps_per_epoch": int(np.ceil(len(y) / BATCH))}
    if loss != "ce" or no_class_weights:
        extra.update({"loss": loss, "focal_gamma": focal_gamma if loss == "focal" else None,
                      "no_class_weights": no_class_weights})
    if name in M.S_HEAD:
        if loss == "focal":
            raise ValueError("focal loss is not supported for rr_fusion_attn_shead; use ce or run the model without S head")
        pos = float((y == 1).sum())
        extra["s_head"] = {"lambda": S_HEAD_LAMBDA, "positive_weight": float(np.sqrt((len(y) - pos) / pos)), "used_at_inference": False}
        model.compile(optimizer=keras.optimizers.Adam(LR), loss=M.s_head_loss(weights, extra["s_head"]["positive_weight"], S_HEAD_LAMBDA))
        sample_weight = None                                          # class weights are inside the loss
    else:
        if loss == "focal":
            model.compile(optimizer=keras.optimizers.Adam(LR), loss=SparseFocalLoss(gamma=focal_gamma))
        else:
            model.compile(optimizer=keras.optimizers.Adam(LR), loss="sparse_categorical_crossentropy")
        sample_weight = None if no_class_weights else weights[y].astype(np.float32)
    history, t0, steps = [], time.time(), extra["steps_per_epoch"]

    class Monitor(keras.callbacks.Callback):
        """Computes validation macro-F1 (must run before the callbacks that read it) and prints progress."""

        def on_epoch_begin(self, epoch, logs=None):
            self.start = time.time()

        def on_train_batch_end(self, batch, logs=None):
            if batch == 49:
                self.mark = time.time()
            elif batch > 49 and (batch + 1) % 1000 == 0:
                print(f"[{rid}] step {batch + 1}/{steps} {1000 * (time.time() - self.mark) / (batch - 49):.1f} ms/batch", flush=True)

        def on_epoch_end(self, epoch, logs=None):
            train_s = time.time() - self.start
            probs, _ = predict_proba(name, self.model, ves["X"], ves["rr"], mean, std)
            logs["val_macro_f1"] = A.from_cm(A.cm(ves["y"], probs.argmax(1)))["macro_f1"]
            row = {"epoch": epoch + 1, "train_seconds": round(train_s, 1), "seconds": round(time.time() - self.start, 1),
                   "ms_per_batch": round(1000 * train_s / steps, 1), "loss": float(logs["loss"]),
                   "val_nll_unweighted": A.calibration(probs, ves["y"])["nll"], "val_macro_f1": float(logs["val_macro_f1"]),
                   "learning_rate": float(keras.ops.convert_to_numpy(self.model.optimizer.learning_rate))}
            history.append(row)
            with (out / "history.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=row)
                w.writeheader()
                w.writerows(history)
            print(f"[{rid}] epoch {row['epoch']}/{max_epochs} {row['seconds']}s ({row['ms_per_batch']} ms/batch) loss {row['loss']:.4f} "
                  f"val_macro_f1 {row['val_macro_f1']:.4f} lr {row['learning_rate']:.6f} | elapsed {(time.time() - t0) / 60:.1f} min", flush=True)

    callbacks = [Monitor(),
                 keras.callbacks.EarlyStopping("val_macro_f1", mode="max", patience=PATIENCE, restore_best_weights=True),
                 keras.callbacks.ReduceLROnPlateau("val_macro_f1", mode="max", factor=LR_FACTOR, patience=LR_PATIENCE)]
    model.fit(x_train, y, sample_weight=sample_weight, batch_size=BATCH, shuffle=True, epochs=max_epochs,
              callbacks=callbacks, verbose=0)
    probs, s_aux = predict_proba(name, model, va["X"], va["rr"], mean, std)
    model.save(out / "model.keras", include_optimizer=False)
    best = max(history, key=lambda r: r["val_macro_f1"])
    extra.update(epochs=len(history), best_epoch=best["epoch"], mean_ms_per_batch=round(float(np.mean([r["ms_per_batch"] for r in history])), 1),
                 mean_epoch_seconds=round(float(np.mean([r["seconds"] for r in history])), 1))
    return probs, s_aux, extra


def train_gbm(seed, tr, va, rid, out, smoke, es_mask=None, feature_set: str = "all"):
    import joblib
    import sklearn
    from sklearn.ensemble import HistGradientBoostingClassifier
    t0 = time.time()
    Xtr, Xva = M.handcrafted_features(tr["X"], tr["rr"]), M.handcrafted_features(va["X"], va["rr"])
    fidx = feature_indices(feature_set)
    if fidx is not None:
        assert Xtr.shape[1] == N_FEATURES, "feature layout changed; RR_FEATURE_IDX must be re-derived"
        Xtr, Xva = Xtr[:, fidx], Xva[:, fidx]
    Xes, yes = (Xva, va["y"]) if es_mask is None else (Xva[es_mask], va["y"][es_mask])
    counts = np.bincount(tr["y"], minlength=4)
    weights = T.class_weights("sqrt_weighted_ce", counts.astype(np.float64))
    step, max_iter = (2, 4) if smoke else (GBM_STEP, GBM_MAX_ITER)
    clf = HistGradientBoostingClassifier(**GBM, early_stopping=False, warm_start=True, max_iter=step, random_state=seed)
    best, best_model, stale, history = -1.0, None, 0, []
    for it in range(step, max_iter + 1, step):                       # early stopping on patient-held-out validation macro-F1
        clf.set_params(max_iter=it)
        clf.fit(Xtr, tr["y"], sample_weight=weights[tr["y"]])
        score = A.from_cm(A.cm(yes, clf.predict_proba(Xes).argmax(1)))["macro_f1"]
        history.append({"iterations": it, "val_macro_f1": score})
        print(f"[{rid}] {it} boosting iterations val_macro_f1 {score:.4f} | elapsed {(time.time() - t0) / 60:.1f} min", flush=True)
        if score > best:
            best, best_model, stale = score, copy.deepcopy(clf), 0
        else:
            stale += 1
            if stale >= GBM_PATIENCE:
                break
    assert list(best_model.classes_) == [0, 1, 2, 3], "a class is missing from training"
    joblib.dump(best_model, out / "model.joblib", compress=3)
    extra = {"parameter_count": None, "feature_count": int(Xtr.shape[1]), "gbm": GBM, "best_iterations": int(best_model.max_iter),
             "tree_count": int(sum(len(i) for i in best_model._predictors)),
             "leaf_count": int(sum(p.get_n_leaf_nodes() for i in best_model._predictors for p in i)),
             "history": history, "class_weights": weights.tolist(), "augmentation_used": False, "sklearn": sklearn.__version__}
    if fidx is not None:
        extra.update({"feature_set": feature_set, "feature_indices": fidx.tolist()})
    return best_model.predict_proba(Xva).astype(np.float32), None, extra


def train(env: T.Env, name: str, seed: int, max_epochs: int = MAX_EPOCHS, tag: str = "", limit: int = 0,
          loss: str = "ce", focal_gamma: float = 2.0, no_class_weights: bool = False,
          train_dbs=None, match_train_size_to=None, feature_set: str = "all") -> dict:
    train_dbs = parse_dbs(",".join(train_dbs) if isinstance(train_dbs, (list, tuple)) else train_dbs)
    abl = ablation_active(train_dbs, match_train_size_to, feature_set)
    if abl:
        if env.registry.name != ABLATION_REGISTRY:
            raise ValueError(f"ablation options write only to the registry {ABLATION_REGISTRY} (pass --registry {ABLATION_REGISTRY}); "
                             f"refusing to touch {env.registry.name}")
        if "SEALED" in env.data.name.upper():
            raise ValueError("ablations never read a sealed file")
        if match_train_size_to and match_train_size_to not in KNOWN_DBS:
            raise ValueError(f"--match-train-size-to must be one of {list(KNOWN_DBS)}")
        if feature_set != "all" and name != "gbm":
            raise ValueError("--feature-set applies to the gbm model only")
        feature_indices(feature_set)                                  # validates the name
    if limit and not tag:
        raise ValueError("--limit is only for smoke runs; give them a --tag")
    if loss not in ("ce", "focal"):
        raise ValueError("loss must be ce or focal")
    if loss == "focal" and name in M.S_HEAD:
        raise ValueError("focal loss is not supported for rr_fusion_attn_shead; use ce or run the model without S head")
    if name == "gbm" and (loss == "focal" or no_class_weights):
        raise ValueError("loss=no focal/no-class-weights options are neural-model options; GBM uses sqrt weights")
    condition = condition_label(train_dbs, match_train_size_to, feature_set)
    rid = run_id(name, seed, tag, loss, focal_gamma, no_class_weights, condition)
    split, split_sha = load_split(env)
    fp = fingerprint_for(split, split_sha, name, seed, max_epochs, limit, loss, focal_gamma, no_class_weights,
                         train_dbs, match_train_size_to, feature_set)
    done = completed(env, rid, fp)
    if done:
        print(f"[{rid}] already completed; skipping", flush=True)
        return done
    signal.signal(signal.SIGTERM, T._on_sigterm)
    out = env.runs / rid
    out.mkdir(parents=True, exist_ok=True)
    entry = {"run_id": rid, "kind": "multidb_training", "variant": name, "split": SPLIT, "seed": seed, "status": "running",
             "started_at": T.now(), "fingerprint": fp, "script_sha256": T.sha256(Path(__file__)),
             "models_sha256": T.sha256(HERE / "models_multidb.py")}
    if loss != "ce" or no_class_weights:
        entry.update({"loss": loss, "focal_gamma": focal_gamma if loss == "focal" else None,
                      "no_class_weights": no_class_weights})
    if abl:
        entry.update({"condition": condition, "validation_only": True})
    if tag:
        entry["note"] = "smoke run; not a result"
    T.register(env, entry, new_attempt=True)
    t0 = time.time()
    try:
        data = load_dev(env, split)
        tr = part(data, split, "train")
        va = part(data, split, "validation", SMOKE_VAL_STRIDE if limit else 1)
        env._data = None                                              # free the combined copy
        del data
        es_mask, abl_info = None, {}
        if abl:
            full_train_counts = np.bincount(tr["y"], minlength=4).tolist()
            target = int((tr["db"] == match_train_size_to).sum()) if match_train_size_to else 0
            if train_dbs:
                tr = select_dbs(tr, train_dbs)
            if match_train_size_to:
                tr, sub = subsample_patients(tr, target)
                abl_info["subsample"] = sub
            present = tuple(d for d in KNOWN_DBS if (tr["db"] == d).any())
            es_mask = np.isin(va["db"], list(present))
            assert es_mask.any(), "no validation beat from the training databases"
            abl_info.update({
                "train_dbs": list(present), "train_patients": int(len(set(tr["patient"]))),
                "train_patients_by_db": {d: int(len(set(tr["patient"][tr["db"] == d]))) for d in present},
                "train_beats_by_db": {d: int((tr["db"] == d).sum()) for d in present},
                "early_stopping_validation": {"dbs": list(present), "beats": int(es_mask.sum()),
                                              "patients": int(len(set(va["patient"][es_mask]))),
                                              "class_counts": np.bincount(va["y"][es_mask], minlength=4).tolist()},
                "full_train_counts_before_condition": full_train_counts})
        if limit:                                                     # smoke only
            rng = np.random.default_rng(0)
            pick = np.unique(np.concatenate([rng.choice(len(tr["y"]), min(limit, len(tr["y"])), replace=False),
                                             *[rng.choice(np.flatnonzero(tr["y"] == c), 8, replace=False) for c in range(4)]]))
            tr = {k: v[pick] for k, v in tr.items()}
        entry["train_counts"] = np.bincount(tr["y"], minlength=4).tolist()
        entry["validation_counts"] = np.bincount(va["y"], minlength=4).tolist()
        if abl:
            entry.update(abl_info)
            print(f"[{rid}] CONDITION {condition}: training beats {len(tr['y']):,} classes N/S/V/F {entry['train_counts']} "
                  f"patients {abl_info['train_patients']} {abl_info['train_patients_by_db']} | early stopping on "
                  f"{abl_info['early_stopping_validation']['beats']:,} validation beats of {abl_info['train_dbs']} | "
                  f"class weights {np.round(T.class_weights('sqrt_weighted_ce', np.bincount(tr['y'], minlength=4).astype(np.float64)), 3).tolist()}",
                  flush=True)
            if "subsample" in abl_info:
                sub = abl_info["subsample"]
                print(f"[{rid}] SUBSAMPLE target {sub['target_beats']:,} achieved {sub['achieved_beats']:,} "
                      f"({sub['gap_percent']:+.2f}%) patients {sub['patients']} {sub['patients_by_db']}", flush=True)
        if name == "gbm":
            probs, s_aux, extra = train_gbm(seed, tr, va, rid, out, bool(limit), es_mask, feature_set)
        else:
            entry["environment"] = T.setup_tf(env)
            probs, s_aux, extra = train_neural(env, name, seed, tr, va, max_epochs, rid, out,
                                               loss=loss, focal_gamma=focal_gamma,
                                               no_class_weights=no_class_weights, es_mask=es_mask)
        arrays = {"probs": probs, "y": va["y"], "record": va["record"], "patient": va["patient"], "db": va["db"]}
        if s_aux is not None:
            arrays["s_aux"] = s_aux
        np.savez_compressed(out / "validation_predictions.npz", **arrays)
        T.write_json(out / "config.json", {**entry, **extra, "protocol": {
            "batch_size": BATCH, "learning_rate": LR, "max_epochs": max_epochs, "early_stop_patience": PATIENCE,
            "lr_plateau": {"patience": LR_PATIENCE, "factor": LR_FACTOR}, "augmentation": env.cfg["augmentation_training_only"]}})
        entry.update(extra)
        entry.update(status="completed", finished_at=T.now(), seconds=round(time.time() - t0),
                     validation={"macro_f1": A.report(va["y"], probs.argmax(1))["macro_f1"],
                                 "per_class": A.report(va["y"], probs.argmax(1))["per_class"]})
        T.register(env, entry)
        print(f"[{rid}] completed in {entry['seconds'] / 60:.1f} min: val macro-F1 (argmax) {entry['validation']['macro_f1']:.4f}", flush=True)
        return entry
    except BaseException as exc:                                      # failures and interrupts are logged too
        entry.update(status="failed" if isinstance(exc, Exception) else "interrupted", finished_at=T.now(),
                     error="".join(traceback.format_exception_only(type(exc), exc)).strip()[:2000])
        T.register(env, entry)
        raise


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=M.ALL_MODELS_V2, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-epochs", type=int, default=MAX_EPOCHS)
    ap.add_argument("--tag", default="")
    ap.add_argument("--limit", type=int, default=0, help="smoke runs only: train on N random windows")
    ap.add_argument("--loss", choices=["ce", "focal"], default="ce")
    ap.add_argument("--focal-gamma", type=float, default=2.0)
    ap.add_argument("--no-class-weights", action="store_true")
    ap.add_argument("--train-dbs", default=None,
                    help="ablation: train only on these databases, e.g. mitdb,svdb (validation stays whole; early stopping "
                         "looks at the validation beats of these databases only)")
    ap.add_argument("--match-train-size-to", choices=KNOWN_DBS, default=None,
                    help="ablation: patient-level subsample of the training set to the beat count of this database's training beats")
    ap.add_argument("--feature-set", choices=FEATURE_SETS, default="all", help="ablation, gbm only")
    ap.add_argument("--registry", default="experiments.json",
                    help="registry file name relative to the output directory")
    T.add_path_args(ap)
    a = ap.parse_args()
    train(make_env(a), a.model, a.seed, max_epochs=a.max_epochs, tag=a.tag, limit=a.limit,
          loss=a.loss, focal_gamma=a.focal_gamma, no_class_weights=a.no_class_weights,
          train_dbs=a.train_dbs, match_train_size_to=a.match_train_size_to, feature_set=a.feature_set)
