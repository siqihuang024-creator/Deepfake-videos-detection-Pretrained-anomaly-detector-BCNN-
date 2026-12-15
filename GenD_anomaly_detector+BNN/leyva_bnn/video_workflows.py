"""Genuine-only clip training and explicit clip/video scoring; GenD stays frozen."""
import hashlib
import json
import math
import random
from collections import OrderedDict

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import feature_contract, read_manifest, sha256
from .engine import Engine
from .experiment_contract import training_contract
from .selection import select_checkpoint, validation_accuracy, save_manual_candidate
from .video_data import VideoObservations
from .workflows import environment, new_directory, write_json, write_rows


def train_video(config, manifest, out, features=None, metadata=None, image_root=None):
    config.validate(training=True)
    if features is None or metadata is None or image_root is not None:
        raise ValueError("Temporal training uses --features/--metadata, not image_root")
    rows = read_manifest(manifest)
    execution_contract = training_contract(config, rows)
    values, contract = feature_contract(features, metadata, manifest, config)
    datasets = {s: VideoObservations([r for r in rows if r["split"] == s and r["label"] == "real"], config, values)
                for s in ("train", "validation")}
    accuracy_loader, accuracy_records = None, None
    if config.selection == "validation_accuracy":
        accuracy_rows = [r for r in rows if r["split"] == "validation"]
        if {r["label"] for r in accuracy_rows} != {"real", "fake"}:
            raise ValueError("Validation accuracy selection needs both real and fake validation members")
        accuracy_dataset = VideoObservations(accuracy_rows, config, values, require_targets=False)
        accuracy_records = accuracy_dataset.records()
        if {r["label"] for r in accuracy_records} != {"real", "fake"}:
            raise ValueError("Both validation classes must retain eligible clips for accuracy selection")
        accuracy_loader = DataLoader(accuracy_dataset, batch_size=config.batch_size, shuffle=False,
                                     drop_last=False, num_workers=0)
    out = new_directory(out)
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    generator = torch.Generator().manual_seed(config.seed)
    loaders = {s: DataLoader(d, batch_size=config.batch_size, shuffle=(s == "train"), drop_last=False,
                             num_workers=0, generator=generator if s == "train" else None)
               for s, d in datasets.items()}
    membership = {s: d.records() for s, d in datasets.items()}
    fingerprint = hashlib.sha256(json.dumps(membership, sort_keys=True).encode("utf-8")).hexdigest()
    engine = Engine(config)
    registration = {"config": config.to_dict(), "environment": environment(), "feature_contract": contract,
                    "manifest_sha256": sha256(manifest), "clip_membership_sha256": fingerprint,
                    "samples": {s: len(d) for s, d in datasets.items()}, "training_unit": "clip",
                    "coverage": {s: d.coverage for s, d in datasets.items()}, "validation_updates": False,
                    "final_test_read": False, "drop_last": False, "gend_trainable": False,
                    "protocol": "train_validation_test_manual_threshold_v1",
                    "validation_loss_labels": "real only; fake validation rows are scoring-only",
                    "validation_fake_frames": sum(r["split"] == "validation" and r["label"] == "fake" for r in rows),
                    "checkpoint_selection": config.selection,
                    "selection_threshold_policy": config.selection_threshold_policy,
                    "selection_threshold": config.selection_threshold,
                    "selection_score_unit": "clip",
                    "final_threshold": "one human validation threshold shared across saved epoch candidates; never optimized automatically",
                    "temporal_trainable": config.temporal_model in ("cnn1d", "tcn"),
                    "temporal_parameter_count": sum(p.numel() for p in engine.detector.temporal.parameters()),
                    "temporal_readout": "raw feature mean" if config.temporal_model == "mean" else "learned attention after convolutions",
                    "temporal_output_normalization": config.temporal_output_normalization,
                    "normalization_note": "layer_norm_unit means affine-free LN/sqrt(D), not ordinary LN or cache L2 normalization",
                    "temporal_context": "offline, noncausal; not a future-prediction task",
                    "video_rule": "single registered window" if config.clip_policy == "single_window" else "legacy minimum genuine_score across clips",
                    "loss": "TraceGraph_ELBO with explicit clip-level Gaussian target",
                    "elbo_reduction": config.elbo_reduction,
                    "logged_loss_unit": "negative ELBO per clip; no second division when already normalized",
                    "fidelity": "temporal extension with unconfirmed target assumption, not paper reproduction"}
    registration.update(execution_contract)
    if config.temporal_model != "mean":
        registration["convolution_receptive_field_frames"] = engine.detector.temporal.receptive_field
    write_json(out / "registration.json", registration)
    for split, records in membership.items():
        write_rows(out / (split + "_clips.csv"), records)
    deferred = config.selection == "validation_accuracy" and config.selection_threshold_policy == "deferred_manual"
    best, best_objective, best_accuracy, best_epoch, history = None, None, None, 0, []
    previous_accuracy = None
    for epoch in range(1, config.epochs + 1):
        total, seen, batches = 0.0, [], 0
        rates_by = engine.learning_rates_by_group()
        head_rate = rates_by.get("bnn_head", [config.learning_rate])
        temporal_rate = rates_by.get("temporal_encoder") or (
            [] if config.temporal_model == "mean" else
            [config.learning_rate if config.temporal_learning_rate is None else float(config.temporal_learning_rate)])
        for x, target, indices in loaders["train"]:
            loss = engine.step(x, target, len(datasets["train"]), indices)
            total += engine.loss_per_observation(loss, len(x), len(datasets["train"])) * len(x)
            seen.extend(indices.tolist())
            batches += 1
        if sorted(seen) != list(range(len(datasets["train"]))):
            raise RuntimeError("An epoch did not cover every training clip exactly once")
        before = engine.updates
        objective = engine.evaluate_dataset(loaders["validation"], len(datasets["validation"]), seed=config.seed + 100)
        accuracy = (save_manual_candidate(engine, out, epoch, objective, accuracy_loader, accuracy_records, registration)
                    if deferred else validation_accuracy(engine, accuracy_loader, accuracy_records)
                    if accuracy_loader is not None else {})
        if engine.updates != before or not math.isfinite(objective):
            raise RuntimeError("Invalid validation")
        engine.finish_epoch(epoch)
        record = {"epoch": epoch, "train_elbo_loss_per_observation": total / len(seen),
                  "validation_elbo_loss_per_observation": objective, "observations_seen": len(seen),
                  "unique_observations_seen": len(set(seen)), "batches": batches,
                  "learning_rate_used": head_rate[0],
                  "bnn_head_learning_rate": head_rate[0],
                  "temporal_encoder_learning_rate": temporal_rate[0] if temporal_rate else "",
                  "optimizer_updates": engine.updates,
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
    result = {"epochs_run": epoch, "best_epoch": None if deferred else best_epoch, "validation_loss": best_objective,
              "validation_accuracy": best_accuracy, "selection_value": best, "selection": config.selection,
              "experiment_mode": config.experiment_mode,
              "selection_complete": not deferred,
              "status": "awaiting_manual_validation_threshold" if deferred else "selected",
              "formal_result_eligible": execution_contract["formal_result_eligible"] and not deferred,
              "updates": engine.updates,
              "complete_epochs": True, "training_unit": "clip", "coverage": registration["coverage"]}
    write_json(out / "completion.json", result)
    return result


def predict_video(engine, saved, checkpoint, manifest, out, split, features, metadata, draw_seed=101):
    if features is None or metadata is None:
        raise ValueError("Temporal scoring requires --features and --metadata")
    config = engine.config
    values, contract = feature_contract(features, metadata, manifest, config)
    trained = saved.get("registration", {}).get("feature_contract", {})
    for key in ("checkpoint_sha256", "normalization", "feature_unit", "dimension", "temporal_reduction"):
        if contract.get(key) != trained.get(key):
            raise ValueError("Scoring GenD contract differs from training: " + key)
    rows = [r for r in read_manifest(manifest) if r["split"] == split]
    dataset = VideoObservations(rows, config, values, require_targets=False)
    records, scores, samples = dataset.records(), [], []
    out = new_directory(out)
    for x, _, indices in DataLoader(dataset, batch_size=config.batch_size, shuffle=False, drop_last=False):
        result = engine.predict(x, seed=draw_seed, return_draws=True)
        samples.extend(result.pop("draws").T.numpy())
        for j, index in enumerate(indices.tolist()):
            scores.append(dict(records[index], experiment_mode=config.experiment_mode,
                               **{k: float(v[j]) for k, v in result.items()}))
    write_rows(out / "clip_scores.csv", scores)
    np.savez(out / "clip_predictions.npz", sample_ids=np.asarray([r["sample_id"] for r in scores], dtype=str),
             weight_draw_outputs=np.stack(samples))
    groups = OrderedDict()
    for row in scores:
        groups.setdefault(row["video_id"], []).append(row)
    videos = []
    for video, clips in groups.items():
        worst = min(clips, key=lambda r: r["genuine_score"])
        record = {"sample_id": video, "video_id": video, "source_id": worst["source_id"],
                       "split": split, "label": worst["label"], "score_unit": "video", "clips": len(clips),
                       "genuine_score": worst["genuine_score"], "most_anomalous_clip": worst["sample_id"],
                       "aggregation": "single registered window" if config.clip_policy == "single_window" else "legacy minimum clip genuine_score"}
        record["experiment_mode"] = config.experiment_mode
        for key in ("dataset", "method", "engine", "manipulation", "condition", "condition_value"):
            if key in worst:
                record[key] = worst[key]
        videos.append(record)
    write_rows(out / "video_scores.csv", videos)
    write_json(out / "scoring.json", {"checkpoint_sha256": sha256(checkpoint), "config": config.to_dict(),
                                     "experiment_mode": config.experiment_mode,
                                     "split": split, "score_units": ["clip", "video"],
                                     "videos": len(videos), "clips": len(scores), "coverage": dataset.coverage,
                                     "video_rule": "single registered window" if config.clip_policy == "single_window" else "legacy minimum clip genuine_score",
                                     "high_score": "real", "mc_expectation_axis": "weight_draws_only",
                                     "score_kind": config.score_kind, "prediction_draws": config.prediction_draws,
                                     "draw_seed": draw_seed, "observation_precision": config.observation_precision,
                                     "note": "Continuous mAP needs no threshold; legacy minimum depends on clip count. Report complete coverage separately."})
    return videos
