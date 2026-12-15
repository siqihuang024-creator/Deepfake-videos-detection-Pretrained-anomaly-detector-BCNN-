"""Disposable comparisons outside an unchanged BNN; fixed real diagnostic train members."""
import hashlib
import argparse
import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pyro
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.diagnose_feature_geometry import load_verified
from leyva_bnn.config import Config
from leyva_bnn.engine import Engine


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def clean(value):
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {key: clean(item) for key, item in value.items()}
    if isinstance(value, list):
        return [clean(item) for item in value]
    return value


def initial_fingerprint(engine):
    value = hashlib.sha256()
    for name, tensor in sorted(engine.detector.state_dict().items()):
        value.update(name.encode("utf-8"))
        value.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return value.hexdigest()


def monitor(engine, x, validation):
    training = engine.predict(x, draws=16, seed=742)
    heldout = engine.predict(validation, draws=16, seed=742)
    def summary(prediction):
        mean = prediction["posterior_mean"]
        return dict(mean_output=float(mean.mean()), output_mean_std=float(mean.std(unbiased=False)),
                    mean_rmse_to_c1=float(((mean - 1.) ** 2).mean().sqrt()),
                    mean_posterior_sd=float(prediction["posterior_variance"].sqrt().mean()))
    return dict(train=summary(training), genuine_validation=summary(heldout),
                train_eval_elbo=engine.evaluate_loss(x, torch.ones(len(x)), len(x), torch.arange(len(x)), seed=742))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True, help="Completed diagnostic feature-pilot directory")
    parser.add_argument("--out", type=Path, required=True, help="New JSON report; never writes a checkpoint")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    if args.out.exists():
        parser.error("Choose a new report filename")
    torch.set_num_threads(2)
    started = time.time()
    values, rows, info = load_verified(args.cache)
    train_ix = [i for i, row in enumerate(rows) if row["split"] == "train" and row["label"] == "real"]
    val_ix = [i for i, row in enumerate(rows) if row["split"] == "validation" and row["label"] == "real"]
    if not train_ix or not val_ix:
        raise ValueError("Independent genuine train/validation members are required")
    raw, val_raw = (torch.from_numpy(values[ix].astype("float32")) for ix in (train_ix, val_ix))
    source_paths = [ROOT / ("leyva_bnn/" + name + ".py") for name in ("models", "engine", "config")]
    before = {str(path.relative_to(ROOT)).replace("\\", "/"): sha(path) for path in source_paths}
    config = Config.load(ROOT / "configs/gend_finetuned.json")
    report = dict(purpose="input-adapter numerical feasibility; no formal experiment or saved model",
                  steps=args.steps, N=len(raw), batch=len(raw),
                  train_videos=len({rows[i]["video_id"] for i in train_ix}), genuine_validation_frames=len(val_raw),
                  transform_fitted_from_data=False, posterior_family_or_optimizer_changed=False,
                  formal_configuration_changed=False, input_cache_modified=False, checkpoints_saved=False,
                  final_test_read=False, source_sha256=before, cases=[],
                  limits="fixed genuine diagnostic training batch; repeated visits are not new observations; "
                         "finite updates do not establish convergence or detection performance",
                  provenance=info, bnn_config=replace(config, experiment_mode="diagnostic").to_dict())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        expected_init = None
        for kind in ("l2_per_frame", "fixed_divide_sqrt_dimension"):
            pyro.clear_param_store()
            engine = Engine(replace(config, experiment_mode="diagnostic", seed=seed, device="cpu"))
            initial = initial_fingerprint(engine)
            if expected_init is None:
                expected_init = initial
            assert initial == expected_init
            if kind == "l2_per_frame":
                x, validation = F.normalize(raw, dim=1), F.normalize(val_raw, dim=1)
            else:
                x, validation = raw / math.sqrt(config.input_dim), val_raw / math.sqrt(config.input_dim)
            row = dict(seed=seed, adapter=kind, initial_parameters_sha256=initial,
                       input_mean_norm=float(x.norm(dim=1).mean()), completed_steps=0, loss=[], monitors=[])
            row["monitors"].append(dict(step=0, **monitor(engine, x, validation)))
            torch.manual_seed(seed)
            for step in range(1, args.steps + 1):
                try:
                    loss = float(engine.step(x, torch.ones(len(x)), len(x), torch.arange(len(x))))
                    row["loss"].append(loss)
                    row["completed_steps"] = step
                    if step in (100, 250, 500, args.steps):
                        snapshot = dict(step=step, **monitor(engine, x, validation))
                        row["monitors"].append(snapshot)
                        print(json.dumps(dict(seed=seed, adapter=kind, step=step, loss=loss,
                                              train_eval_elbo=snapshot["train_eval_elbo"],
                                              validation=snapshot["genuine_validation"])), flush=True)
                except Exception as error:
                    row.update(status="failed", failed_step=step, error=type(error).__name__ + ": " + str(error))
                    break
            else:
                row["status"] = "finite_requested_steps"
            report["cases"].append(row)
            report["seconds"] = time.time() - started
            output = args.out
            output.write_text(json.dumps(clean(report), indent=2, allow_nan=False), encoding="utf-8")
    report["source_unchanged"] = all(sha(ROOT / name) == value for name, value in before.items())
    assert report["source_unchanged"]
    report["seconds"] = time.time() - started
    output.write_text(json.dumps(clean(report), indent=2, allow_nan=False), encoding="utf-8")
    print("REPORT: " + str(output), flush=True)


if __name__ == "__main__":
    main()
