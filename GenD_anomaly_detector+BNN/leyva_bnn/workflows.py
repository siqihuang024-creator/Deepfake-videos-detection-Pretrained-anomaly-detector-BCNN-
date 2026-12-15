"""Three roles: real-only training, held-out validation, final testing."""
import csv
import json
import math
import os
import random
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image
import pyro
import torch
from torch.utils.data import DataLoader, Dataset

from .data import Observations, feature_contract, read_manifest, sha256
from .engine import Engine
from .experiment_contract import training_contract
from .selection import select_checkpoint, validation_accuracy, save_manual_candidate
from .provenance import BINDINGS, scoring_provenance
from .temporal import frame_index, sequence_layout


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def write_rows(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError("Cannot write an empty score/manifest table")
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def new_directory(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    return path


def environment():
    return {"torch": torch.__version__, "pyro": pyro.__version__, "numpy": np.__version__}


def train(config, manifest, out, features=None, metadata=None, image_root=None):
    if config.temporal_model != "none":
        from .video_workflows import train_video
        return train_video(config, manifest, out, features, metadata, image_root)
    config.validate(training=True)
    rows = read_manifest(manifest)
    execution_contract = training_contract(config, rows)
    # Fake validation observations may select checkpoints by accuracy, never update q.
    sets = {split: [r for r in rows if r["split"] == split and r["label"] == "real"]
            for split in ("train", "validation")}
    if not all(sets.values()):
        raise ValueError("Need independent genuine train AND validation roles")
    values, contract = None, None
    if config.architecture == "gend_features":
        if features is None or metadata is None:
            raise ValueError("Extract fine-tuned GenD frame features and supply their metadata first")
        values, contract = feature_contract(features, metadata, manifest, config)
    elif features is not None:
        raise ValueError("Paper CNN consumes pixels, not GenD caches")
    datasets = {k: Observations(v, config, values, image_root) for k, v in sets.items()}
    accuracy_rows = [r for r in rows if r["split"] == "validation"]
    accuracy_loader = None
    if config.selection == "validation_accuracy":
        if {r["label"] for r in accuracy_rows} != {"real", "fake"}:
            raise ValueError("Validation accuracy selection needs both real and fake validation members")
        accuracy_dataset = Observations(accuracy_rows, replace(config, target_mode="constant", target_value=0.),
                                        values, image_root)
        accuracy_loader = DataLoader(accuracy_dataset, batch_size=config.batch_size, shuffle=False,
                                     drop_last=False, num_workers=0)
    # Validate all TRAIN/VALIDATION targets before creating an output directory or updating parameters.
    for split in sets:
        for row in sets[split]:
            value = config.target_value if config.target_mode == "constant" else row.get("target")
            if value is None or value == "" or not math.isfinite(float(value)):
                raise ValueError("Explicit finite y_n missing in " + split)
    out = new_directory(out)
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    loader_rng = torch.Generator().manual_seed(config.seed)
    loaders = {k: DataLoader(v, batch_size=config.batch_size, shuffle=(k == "train"),
                             drop_last=False, num_workers=0, generator=loader_rng if k == "train" else None)
               for k, v in datasets.items()}
    registration = {"config": config.to_dict(), "environment": environment(),
                    "manifest_sha256": sha256(manifest), "feature_contract": contract,
                    "samples": {k: len(v) for k, v in datasets.items()},
                    "training_unit": config.feature_unit if values is not None else "image",
                    "validation_updates": False, "final_test_read": False,
                    "protocol": "train_validation_test_manual_threshold_v1",
                    "validation_loss_labels": "real only; fake validation rows are scoring-only",
                    "validation_fake_observations": sum(r["split"] == "validation" and r["label"] == "fake" for r in rows),
                    "checkpoint_selection": config.selection,
                    "selection_threshold_policy": config.selection_threshold_policy,
                    "selection_threshold": config.selection_threshold,
                    "selection_score_unit": "frame" if values is not None else "image",
                    "final_threshold": "one human validation threshold shared across saved epoch candidates; never optimized automatically",
                    "drop_last": False, "loss": "Pyro TraceGraph_ELBO with observed scalar Gaussian",
                    "elbo_reduction": config.elbo_reduction,
                    "logged_loss_unit": "negative ELBO per observation; no second division when already normalized",
                    "fidelity": "explicit reconstruction, not author-confirmed complete replication"}
    registration.update(execution_contract)
    write_json(out / "registration.json", registration)
    engine = Engine(config)
    deferred = config.selection == "validation_accuracy" and config.selection_threshold_policy == "deferred_manual"
    best, best_objective, best_accuracy, best_epoch, history = None, None, None, 0, []
    previous_accuracy = None
    for epoch in range(1, config.epochs + 1):
        total, seen, batch_count = 0.0, [], 0
        rates = engine.learning_rates() or [config.learning_rate]
        for x, target, indices in loaders["train"]:
            loss = engine.step(x, target, len(datasets["train"]), indices)
            total += engine.loss_per_observation(loss, len(x), len(datasets["train"])) * len(x)
            seen.extend(indices.tolist())
            batch_count += 1
        if sorted(seen) != list(range(len(datasets["train"]))):
            raise RuntimeError("An epoch did not cover every training observation exactly once")
        before = engine.updates
        objective = engine.evaluate_dataset(loaders["validation"], len(datasets["validation"]), seed=config.seed + 100)
        accuracy = (save_manual_candidate(engine, out, epoch, objective, accuracy_loader, accuracy_rows, registration)
                    if deferred else validation_accuracy(engine, accuracy_loader, accuracy_rows)
                    if accuracy_loader is not None else {})
        if engine.updates != before or not math.isfinite(objective):
            raise RuntimeError("Validation updated parameters or returned nonfinite loss")
        engine.finish_epoch(epoch)
        record = {"epoch": epoch, "train_elbo_loss_per_observation": total / len(seen),
                  "validation_elbo_loss_per_observation": objective, "observations_seen": len(seen),
                  "unique_observations_seen": len(set(seen)), "batches": batch_count,
                  "learning_rate_used": rates[0], "optimizer_updates": engine.updates,
                  "scheduler_steps": engine.scheduler_steps}
        record.update(accuracy)
        if "validation_accuracy" in accuracy:
            record["accuracy_gain_at_least_one_percentage_point_from_previous"] = (
                previous_accuracy is not None and accuracy["validation_accuracy"] - previous_accuracy >= .01)
            previous_accuracy = accuracy["validation_accuracy"]
        history.append(record)
        selection_value, improved = (None, False) if deferred else select_checkpoint(config, objective, accuracy, best)
        if improved:
            best, best_objective, best_epoch = selection_value, objective, epoch
            best_accuracy = accuracy.get("validation_accuracy")
            engine.save(out / "best.pt", dict(accuracy, epoch=epoch, validation_loss=objective,
                        selection=config.selection, selection_value=best, selection_complete=True, registration=registration))
        write_rows(out / "history.csv", history)
        print(json.dumps(record), flush=True)
        if config.patience is not None and epoch - best_epoch >= config.patience:
            break
    engine.save(out / "last.pt", {"epoch": epoch, "selection_complete": False, "registration": registration})
    result = {"epochs_run": epoch, "best_epoch": None if deferred else best_epoch, "selection": config.selection,
              "selection_value": best, "validation_loss": best_objective, "validation_accuracy": best_accuracy,
              "experiment_mode": config.experiment_mode,
              "selection_complete": not deferred,
              "status": "awaiting_manual_validation_threshold" if deferred else "selected",
              "formal_result_eligible": execution_contract["formal_result_eligible"] and not deferred,
              "updates": engine.updates, "complete_epochs": True}
    write_json(out / "completion.json", result)
    return result


def extract(manifest, checkpoint, out, image_root=None, batch_size=32, device="cpu",
            normalization="none", expected_sha256=None, split=None, degradation="none", severity=None,
            progress=False):
    from .gend import FineTunedGenD
    rows = read_manifest(manifest)
    if split is not None:
        rows = [r for r in rows if r["split"] == split]
    if not rows:
        raise ValueError("The requested extraction split is empty")
    from .postprocess import validate_degradation, degrade_image
    validate_degradation(degradation, severity)
    if degradation != "none" and any(r["split"] != "test" for r in rows):
        raise ValueError("Paper postprocessing experiment applies to test images only; use --split test")
    if batch_size < 1 or normalization not in ("none", "l2"):
        raise ValueError("Invalid extraction settings")
    encoder = FineTunedGenD(checkpoint, expected_sha256).to(device)

    class Images(Dataset):
        def __len__(self):
            return len(rows)

        def __getitem__(self, i):
            p = Path(rows[i]["path"])
            p = p if p.is_absolute() else Path(image_root or ".") / p
            with Image.open(str(p)) as image:
                return encoder.preprocess(degrade_image(image.convert("RGB"), degradation, severity))

    out = new_directory(out)
    cache = np.lib.format.open_memmap(str(out / "features.npy"), mode="w+", dtype=np.float32,
                                    shape=(len(rows), 1024))
    offset = 0
    for batch in DataLoader(Images(), batch_size=batch_size, shuffle=False, drop_last=False, num_workers=0):
        values = encoder(batch.to(device), normalization).cpu().numpy()
        if values.shape != (len(batch), 1024) or not np.isfinite(values).all():
            raise ValueError("Invalid GenD output")
        cache[offset:offset+len(batch)] = values
        offset += len(batch)
        if progress and (offset==len(rows) or offset % 256 < len(batch)):
            print("EXTRACT_PROGRESS: {}/{}".format(offset,len(rows)),flush=True)
    cache.flush()
    del cache
    output_rows = [dict(r, feature_index=i) for i, r in enumerate(rows)]
    if degradation != "none":
        output_rows = [dict(r, condition=degradation, condition_value=severity) for r in output_rows]
    write_rows(out / "manifest.csv", output_rows)
    sequences, summaries = sequence_layout(output_rows)
    np.savez(out / "sequence_index.npz", **sequences)
    write_rows(out / "video_sequences.csv", summaries)
    info = dict(encoder.provenance, dimension=1024, feature_unit="frame", normalization=normalization,
                temporal_reduction="none",
                manifest_sha256=sha256(out / "manifest.csv"), features_sha256=sha256(out / "features.npy"),
                source_manifest_sha256=sha256(manifest), samples=offset, environment=environment())
    info["postprocessing"] = {"kind": degradation, "severity": severity,
                              "stage": "RGB crop before checkpoint preprocessing; same transform for every frame"}
    write_json(out / "metadata.json", info)
    return info


def predict(checkpoint, manifest, out, split="validation", features=None, metadata=None,
            image_root=None, device="cpu", draws=None, score_kind=None, draw_seed=101):
    if split not in ("validation", "test"):
        raise ValueError("Predict validation or test; development/calibration roles were removed")
    engine, saved = Engine.load(checkpoint, device)
    config = engine.config
    if split == "test" and config.experiment_mode == "formal" and not saved.get("selection_complete"):
        raise ValueError("Formal test scoring requires a completed manual accuracy checkpoint selection")
    if draws is not None:
        config.prediction_draws = draws
    if score_kind is not None:
        config.score_kind = score_kind
    config.validate()
    if config.temporal_model != "none":
        from .video_workflows import predict_video
        return predict_video(engine, saved, checkpoint, manifest, out, split, features, metadata, draw_seed)
    rows = [r for r in read_manifest(manifest) if r["split"] == split]
    values = None
    contract = None
    if config.architecture == "gend_features":
        if features is None or metadata is None:
            raise ValueError("GenD scoring requires --features and --metadata")
        values, contract = feature_contract(features, metadata, manifest, config)
        trained_contract = saved.get("registration", {}).get("feature_contract")
        for name in ("checkpoint_sha256", "normalization", "feature_unit", "dimension", "temporal_reduction"):
            if trained_contract is None or contract.get(name) != trained_contract.get(name):
                raise ValueError("Scoring encoder/feature contract differs from training: " + name)
    # Scoring does not need fake regression targets; supply a harmless explicit value only to the loader.
    from dataclasses import replace
    loader_config = replace(config, target_mode="constant", target_value=0.0)
    dataset = Observations(rows, loader_config, values, image_root)
    out = new_directory(out)
    scores, sampled = [], []
    for x, _, indices in DataLoader(dataset, batch_size=config.batch_size, shuffle=False, drop_last=False):
        result = engine.predict(x, seed=draw_seed, return_draws=True)
        sampled.extend(result.pop("draws").T.numpy())
        for j, index in enumerate(indices.tolist()):
            scores.append(dict(rows[index], frame_index=frame_index(rows[index]), score_unit="frame",
                               experiment_mode=config.experiment_mode,
                               **{k: float(v[j]) for k, v in result.items()}))
    write_rows(out / "frame_scores.csv", scores)
    sequences, summaries = sequence_layout(scores)
    order = sequences["row_indices"]
    for key in ("posterior_mean", "posterior_variance", "genuine_score", "predictive_log_density",
                "moment_matched_log_density", "total_predictive_variance"):
        if key not in scores[0]:
            continue
        sequences[key] = np.asarray([scores[i][key] for i in order], dtype=np.float32)
    sequences["weight_draw_outputs"] = np.stack(sampled)[order]
    np.savez(out / "frame_sequences.npz", **sequences)
    write_rows(out / "video_sequences.csv", summaries)
    write_json(out / "scoring.json", {"checkpoint_sha256": sha256(checkpoint), "config": config.to_dict(),
                                     "experiment_mode": config.experiment_mode,
                                     "temporal_reduction": "none", "score_unit": "frame",
                                     "mc_expectation_axis": "weight_draws_only",
                                     "score_kind": config.score_kind, "prediction_draws": config.prediction_draws,
                                     "draw_seed": draw_seed, "observation_precision": config.observation_precision,
                                     "variance_convention": "empirical denominator S; S=1 is not an uncertainty estimate",
                                     "high_score": "real", "split": split, "videos": len(summaries),
                                     "frames": len(scores), "video_decision": "not defined"})
    return scores


def set_threshold(scores_path, output, threshold, note=""):
    with Path(scores_path).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or any(r["split"] != "validation" for r in rows):
        raise ValueError("Choose a manual threshold from validation scores, never test scores")
    if any(r["label"] not in ("real", "fake") for r in rows):
        raise ValueError("Invalid validation labels")
    units = {r.get("score_unit") for r in rows}
    if len(units) != 1 or not units.issubset({"frame", "clip", "video"}):
        raise ValueError("Threshold selection requires a single explicit score unit")
    unit = next(iter(units))
    if unit == "video" and len({r["video_id"] for r in rows}) != len(rows):
        raise ValueError("Video threshold selection requires one score per video")
    values = np.asarray([float(r["genuine_score"]) for r in rows])
    if not np.isfinite(values).all():
        raise ValueError("Invalid validation scores")
    if not math.isfinite(threshold):
        raise ValueError("Threshold must be finite")
    if Path(output).exists():
        raise FileExistsError("Refusing to overwrite an existing threshold")
    result = {"threshold": threshold, "high_score": "real", "fake_rule": "genuine_score < threshold",
              "selection": "manual_validation_inspection", "selection_split": "validation",
              "labels_inspected": sorted({r["label"] for r in rows}), "score_unit": unit,
              "note": note, "validation_scores_sha256": sha256(scores_path), "samples": len(values)}
    scoring = scoring_provenance(scores_path, rows)
    result["experiment_mode"] = rows[0].get("experiment_mode", "diagnostic")
    for key in BINDINGS:
        if key in scoring:
            result[key] = scoring[key]
    write_json(output, result)
    return result
