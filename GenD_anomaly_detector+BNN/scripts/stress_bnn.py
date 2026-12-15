"""Synthetic numerical regression, not a GenD/data accuracy experiment."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

import pyro
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from leyva_bnn.config import Config
from leyva_bnn.engine import Engine


def encoded_norms(engine, x):
    engine.detector.eval()
    with torch.no_grad():
        value = engine.detector.encode(x.to(engine.device))
        norms = value.norm(dim=-1)
    return dict(mean=float(norms.mean()), minimum=float(norms.min()), maximum=float(norms.max()))


def run_case(config, total_size, steps=20, batch_size=None):
    if batch_size is None:
        batch_size = config.batch_size
    if not 0 < batch_size <= total_size or steps < 1:
        raise ValueError("Require positive steps and 0 < batch <= N")
    torch.manual_seed(config.seed)
    engine = Engine(config)
    shape = ((batch_size, config.input_dim) if config.temporal_model == "none" else
             (batch_size, config.sequence_length, config.input_dim))
    x = F.normalize(torch.randn(*shape), dim=-1)
    target, indices = torch.full((batch_size,), float(config.target_value)), torch.arange(batch_size)
    initial_norms = encoded_norms(engine, x)
    losses, means = [], []
    for step in range(1, steps+1):
        try:
            loss = engine.step(x, target, total_size, indices)
            losses.append(loss)
            means.append(engine.loss_per_observation(loss, batch_size, total_size))
            for value in engine.detector.head.rhos.values():
                sigma = F.softplus(value)
                if not torch.isfinite(sigma).all() or not (sigma > 0).all():
                    raise FloatingPointError("Invalid Gaussian guide scale")
        except Exception as error:
            return dict(N=total_size, batch_size=batch_size, reduction=config.elbo_reduction,
                        status="failed", failed_step=step, completed_steps=len(losses),
                        error=type(error).__name__+": "+str(error)[:200],
                        first_loss_per_observation=means[0] if means else None,
                        temporal_model=config.temporal_model, initial_head_input_norm=initial_norms,
                        temporal_output_normalization=config.temporal_output_normalization)
    predictions = engine.predict(x[:4], draws=2)
    return dict(N=total_size, batch_size=batch_size, reduction=config.elbo_reduction,
                status="finite", completed_steps=steps, learning_rates=engine.learning_rates(),
                first_loss_per_observation=means[0], last_loss_per_observation=means[-1],
                loss_per_observation=means,
                temporal_model=config.temporal_model,
                temporal_output_normalization=config.temporal_output_normalization,
                initial_head_input_norm=initial_norms, final_head_input_norm=encoded_norms(engine, x),
                finite_predictions=all(torch.isfinite(v).all().item() for v in predictions.values()),
                max_absolute_parameter=max(float(p.detach().abs().max()) for p in engine.detector.parameters()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT/"configs/gend_finetuned.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--sizes", nargs="+", type=int, default=[512, 20000, 200000])
    parser.add_argument("--compare-sum", action="store_true", help="Also reproduce the historical failure; no real data")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    config = replace(Config.load(args.config), device=args.device)
    if config.architecture != "gend_features" or config.loss_scaling != "dataset_plate":
        parser.error("Stress fixture requires GenD feature models with dataset_plate")
    if config.target_mode != "constant" or config.target_value is None:
        parser.error("Stress fixture requires an explicit constant target")
    if args.out.exists():
        parser.error("Refusing to overwrite an existing report")
    torch.set_num_threads(2)
    cases = []
    for n in args.sizes:
        reductions = ["per_observation", "sum"] if args.compare_sum else ["per_observation"]
        for reduction in reductions:
            row = run_case(replace(config, elbo_reduction=reduction), n, args.steps)
            cases.append(row)
            print(json.dumps({k:v for k,v in row.items() if k != "loss_per_observation"}), flush=True)
    passed = all(r["status"] == "finite" and r["finite_predictions"] for r in cases if r["reduction"] == "per_observation")
    report = dict(passed=passed, purpose="synthetic numerical stress only", real_dataset_training=False,
                  input="fixed batch of L2-unit random 1024-D frame features; ordered 32-frame tensors for temporal configs; not measured GenD features",
                  environment=dict(torch=torch.__version__, pyro=pyro.__version__, device=args.device),
                  config=config.to_dict(), cases=cases)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
