"""Declared validation-accuracy selection; never uses final-test observations."""
import math
import csv
import json
from pathlib import Path

import numpy as np
import torch

from .config import Config
from .data import sha256


def accuracy_from_scores(scores, labels, policy, threshold=None):
    values = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels)
    if (values.ndim != 1 or len(values) != len(labels) or not len(values)
            or not np.isfinite(values).all() or set(labels.tolist()) != {"real", "fake"}):
        raise ValueError("Validation accuracy requires finite scores and both real/fake classes")
    real = labels == "real"
    if policy == "fixed":
        if threshold is None or not math.isfinite(float(threshold)):
            raise ValueError("A finite fixed validation threshold is required")
        threshold = float(threshold)
        correct = int(np.sum((values >= threshold) == real))
    else:
        raise ValueError("A human-specified fixed threshold is required to calculate accuracy")
    return {"validation_accuracy": correct / len(values), "validation_correct": correct,
            "validation_scored_observations": len(values), "validation_real": int(real.sum()),
            "validation_fake": int((~real).sum()), "selection_threshold": threshold,
            "selection_threshold_policy": policy,
            "selection_threshold_rule": "real iff genuine_score >= threshold"}


@torch.no_grad()
def validation_score_rows(engine, loader, records):
    if any(row["split"] != "validation" for row in records):
        raise ValueError("Checkpoint selection can only read validation observations")
    scores, seen = [], []
    for x, _, indices in loader:
        result = engine.predict(x, seed=engine.config.seed + 200)
        scores.extend(dict(records[i], genuine_score=float(value),
                           experiment_mode=engine.config.experiment_mode,
                           score_unit=records[i].get("score_unit", "frame"))
                      for i, value in zip(indices.tolist(), result["genuine_score"].tolist()))
        seen.extend(indices.tolist())
    if sorted(seen) != list(range(len(records))):
        raise ValueError("Accuracy evaluation must visit each validation observation once")
    return scores


def validation_accuracy(engine, loader, records):
    scores = validation_score_rows(engine, loader, records)
    result = accuracy_from_scores([r["genuine_score"] for r in scores], [r["label"] for r in scores],
                                  engine.config.selection_threshold_policy,
                                  engine.config.selection_threshold)
    result.update(selection_score_kind=engine.config.score_kind,
                  selection_prediction_draws=engine.config.prediction_draws,
                  selection_draw_seed=engine.config.seed + 200)
    return result


def select_checkpoint(config, validation_elbo, accuracy, best):
    value = accuracy["validation_accuracy"] if config.selection == "validation_accuracy" else validation_elbo
    improved = (best is None or ((value > best and value - best + 1e-12 >= config.min_delta) if config.selection == "validation_accuracy"
                                else value < best - config.min_delta))
    return value, improved


def _json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def _csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def save_manual_candidate(engine, out, epoch, objective, loader, records, registration):
    """Store frozen candidates without inventing a threshold or declaring a best model."""
    out = Path(out)
    rows = validation_score_rows(engine, loader, records)
    folder = out / "selection_candidates" / ("epoch_{:04d}".format(epoch))
    folder.mkdir(parents=True, exist_ok=False)
    checkpoint, scores = folder / "checkpoint.pt", folder / "validation_scores.csv"
    engine.save(checkpoint, {"epoch": epoch, "validation_loss": objective, "selection_complete": False,
                           "selection": "validation_accuracy", "registration": registration})
    _csv(scores, rows)
    provenance = dict(checkpoint_sha256=sha256(checkpoint), experiment_mode=engine.config.experiment_mode,
                      score_kind=engine.config.score_kind, prediction_draws=engine.config.prediction_draws,
                      draw_seed=engine.config.seed + 200, observation_precision=engine.config.observation_precision,
                      split="validation", score_unit=rows[0]["score_unit"], high_score="real")
    _json(folder / "scoring.json", provenance)
    index = out / "selection_candidates.json"
    entries = json.loads(index.read_text(encoding="utf-8")) if index.exists() else []
    if len(entries) + 1 != epoch:
        raise ValueError("Candidate epochs must be complete and ordered")
    entries.append(dict(epoch=epoch, validation_loss=objective, checkpoint_sha256=provenance["checkpoint_sha256"],
                        scores_sha256=sha256(scores), scoring_sha256=sha256(folder / "scoring.json")))
    _json(index, entries)
    return {"selection_pending_manual_threshold": True,
            "validation_scored_observations": len(rows), "selection_score_kind": engine.config.score_kind,
            "selection_prediction_draws": engine.config.prediction_draws,
            "selection_draw_seed": engine.config.seed + 200}


def finalize_manual_selection(run, threshold, note):
    """Apply ONE human-specified threshold to all validation epochs; no final-test data."""
    from .engine import load_torch
    from .provenance import scoring_provenance
    run = Path(run)
    if not math.isfinite(float(threshold)) or not note.strip():
        raise ValueError("A finite manually inspected threshold and its rationale are required")
    registration = json.loads((run / "registration.json").read_text(encoding="utf-8"))
    config = Config(**registration["config"]).validate(training=True)
    if config.selection != "validation_accuracy" or config.selection_threshold_policy != "deferred_manual":
        raise ValueError("This command only finalizes deferred manual validation-accuracy selection")
    completion = json.loads((run / "completion.json").read_text(encoding="utf-8"))
    if (completion.get("status") != "awaiting_manual_validation_threshold" or
            any((run / name).exists() for name in ("best.pt", "selection_report.json", "selected_validation"))):
        raise ValueError("Selection requires a completed, not previously finalized training run")
    index = json.loads((run / "selection_candidates.json").read_text(encoding="utf-8"))
    if [r["epoch"] for r in index] != list(range(1, completion["epochs_run"] + 1)):
        raise ValueError("Candidate list is incomplete")
    best, chosen, history, membership, bindings = None, None, [], None, None
    for entry in index:
        folder = run / "selection_candidates" / ("epoch_{:04d}".format(entry["epoch"]))
        for name, key in (("checkpoint.pt", "checkpoint_sha256"), ("validation_scores.csv", "scores_sha256"),
                          ("scoring.json", "scoring_sha256")):
            if sha256(folder / name) != entry[key]:
                raise ValueError("Candidate hash mismatch: " + name)
        with (folder / "validation_scores.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        if not rows or any(r["split"] != "validation" for r in rows):
            raise ValueError("Only validation rows can select a checkpoint")
        current_membership = [(r["sample_id"], r["label"], r["score_unit"]) for r in rows]
        provenance = scoring_provenance(folder / "validation_scores.csv", rows)
        current_bindings = {key: provenance[key] for key in
                            ("score_kind", "prediction_draws", "draw_seed", "observation_precision")}
        if membership is None:
            membership, bindings = current_membership, current_bindings
        if current_membership != membership or current_bindings != bindings:
            raise ValueError("Candidate membership/scoring settings changed across epochs")
        if provenance["checkpoint_sha256"] != entry["checkpoint_sha256"]:
            raise ValueError("Candidate scoring/checkpoint binding differs")
        accuracy = accuracy_from_scores([float(r["genuine_score"]) for r in rows],
                                        [r["label"] for r in rows], "fixed", float(threshold))
        value, improved = select_checkpoint(config, entry["validation_loss"], accuracy, best)
        history.append(dict(accuracy, epoch=entry["epoch"], updated_best=improved))
        if improved:
            best, chosen = value, (entry, rows, accuracy)
    entry, rows, accuracy = chosen
    folder = run / "selection_candidates" / ("epoch_{:04d}".format(entry["epoch"]))
    payload = load_torch(folder / "checkpoint.pt", "cpu")
    if payload["config"] != registration["config"] or payload["metadata"].get("epoch") != entry["epoch"]:
        raise ValueError("Selected checkpoint configuration/epoch differs from registration")
    payload["metadata"].update(accuracy, selection_complete=True, selection="validation_accuracy",
                                selection_value=best, manual_threshold_note=note,
                                source_candidate_sha256=entry["checkpoint_sha256"])
    # Only metadata changes: selected posterior parameters are not refitted.
    torch.save(payload, str(run / "best.pt"))
    selected = run / "selected_validation"
    selected.mkdir(exist_ok=False)
    _csv(selected / "scores.csv", rows)
    _json(selected / "scoring.json", dict(bindings, checkpoint_sha256=sha256(run / "best.pt"),
          experiment_mode=config.experiment_mode, split="validation", score_unit=rows[0]["score_unit"], high_score="real",
          source_candidate_sha256=entry["checkpoint_sha256"], posterior_parameters_unchanged=True))
    from .workflows import set_threshold
    decision = set_threshold(selected / "scores.csv", selected / "decision.json", float(threshold), note)
    report = dict(selection="validation_accuracy", threshold_policy="one deferred human threshold for all epochs",
                  threshold=float(threshold), note=note, min_accuracy_gain=config.min_delta,
                  gain_interpretation="absolute accuracy fraction; .01 means one percentage point",
                  best_epoch=entry["epoch"], validation_accuracy=best, history=history,
                  highest_observed_validation_accuracy=max(row["validation_accuracy"] for row in history),
                  selection_note="The one-percentage-point update rule may retain an earlier model over a smaller later gain.",
                  checkpoint_sha256=sha256(run / "best.pt"), posterior_parameters_unchanged=True,
                  bnn_updates_during_selection=0, final_test_read=False, scoring=bindings,
                  decision_sha256=sha256(selected / "decision.json"))
    _json(run / "selection_report.json", report)
    completion.update(status="selected", selection_complete=True, best_epoch=entry["epoch"],
                      selection_value=best, validation_accuracy=best, validation_loss=entry["validation_loss"],
                      formal_result_eligible=config.experiment_mode == "formal")
    _json(run / "completion.json", completion)
    return report
