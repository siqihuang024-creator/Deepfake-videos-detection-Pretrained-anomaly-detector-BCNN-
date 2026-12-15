"""Paper-facing mAP reports; explicit convention where author materials are silent."""
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from .data import sha256
from .workflows import new_directory, write_json, write_rows

MAP_DEFINITION = "macro mean of sklearn AP(real=1, score=g) and AP(fake=1, score=-g), using continuous scores"
PAPER_LIMIT = "Paper Tables 2/3 report mAp but do not specify the averaging formula; supplied author scripts contain no AP implementation. This convention is declared, not confirmed identical."


def read_scores(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or any(r.get("label") not in ("real", "fake") for r in rows):
        raise ValueError("Scores need explicit real/fake labels")
    if len({r.get("split") for r in rows}) != 1 or rows[0].get("split") not in ("validation", "test"):
        raise ValueError("Scores must contain exactly one validation or test split")
    units = {r.get("score_unit") for r in rows}
    if len(units) != 1 or not units.issubset({"frame", "clip", "video"}):
        raise ValueError("Scores require a single explicit score unit")
    if rows[0]["score_unit"] == "video" and len({r["video_id"] for r in rows}) != len(rows):
        raise ValueError("Video scores require exactly one row per video")
    if not np.isfinite([float(r["genuine_score"]) for r in rows]).all():
        raise ValueError("Nonfinite score")
    return rows


def ap_summary(rows):
    labels = np.asarray([int(r["label"] == "fake") for r in rows])
    scores = np.asarray([float(r["genuine_score"]) for r in rows])
    if len(set(labels.tolist())) != 2:
        raise ValueError("mAP evaluation requires both real and fake observations")
    real = float(average_precision_score(1-labels, scores))
    fake = float(average_precision_score(labels, -scores))
    return {"mAP": (real+fake)/2, "mAP_components": {"AP_real": real, "AP_fake": fake},
            "observations": len(rows), "real": int((labels == 0).sum()), "fake": int(labels.sum())}


def generator(row):
    return next((row.get(k) for k in ("method", "engine", "manipulation") if row.get(k)), "unspecified")


def paper_rows(rows, method_label="model", train_fraction=None):
    buckets = defaultdict(list)
    for r in rows:
        buckets[(r.get("dataset") or "unspecified", r.get("condition") or "clean",
                 r.get("condition_value") or "")].append(r)
    table = []
    for (dataset, condition, severity), members in sorted(buckets.items()):
        reals = [r for r in members if r["label"] == "real"]
        groups = defaultdict(list)
        for r in members:
            if r["label"] == "fake":
                groups[generator(r)].append(r)
        for name, fakes in sorted(groups.items()):
            if not reals:
                raise ValueError("Each dataset/condition needs its own real reference scores")
            stat = ap_summary(reals + fakes)
            table.append({"Method": method_label, "Dataset": dataset, "Synthesizer": name,
                          "Training_fraction": "" if train_fraction is None else train_fraction,
                          "Condition": condition, "Severity": severity, "mAP": stat["mAP"],
                          "Real": stat["real"], "Fake": stat["fake"], "Score_unit": rows[0]["score_unit"]})
    return table


def evaluate(scores, out, decision=None, method_label="model", train_fraction=None, diagnostics=False):
    rows = read_scores(scores)
    result = ap_summary(rows)
    unit = rows[0]["score_unit"]
    if train_fraction is not None and not 0 < train_fraction <= 1:
        raise ValueError("train_fraction records an actual fraction in (0,1]; it does not resplit data")
    result.update(score_unit=unit, split=rows[0]["split"], videos=len({r["video_id"] for r in rows}),
                  primary_metric="mAP", mAP_definition=MAP_DEFINITION, paper_alignment_limit=PAPER_LIMIT,
                  method_label=method_label, train_fraction=train_fraction, scores_sha256=sha256(scores))
    result[{"frame": "frames", "clip": "clips", "video": "video_observations"}[unit]] = len(rows)
    rule = None
    if decision is not None:
        rule = json.loads(Path(decision).read_text(encoding="utf-8-sig"))
        if (rule.get("selection") != "manual_validation_inspection" or rule.get("selection_split") != "validation"
                or rule.get("high_score") != "real" or rule.get("fake_rule") != "genuine_score < threshold"
                or rule.get("score_unit") != unit):
            raise ValueError("Threshold provenance/orientation/unit mismatch")
        if not np.isfinite(float(rule["threshold"])):
            raise ValueError("Invalid threshold")
        sidecar = Path(scores).parent/"scoring.json"
        if sidecar.exists() and rule.get("checkpoint_sha256"):
            current = json.loads(sidecar.read_text(encoding="utf-8-sig")).get("checkpoint_sha256")
            if current != rule["checkpoint_sha256"]:
                raise ValueError("Threshold belongs to a different checkpoint")
        if sidecar.exists():
            provenance = json.loads(sidecar.read_text(encoding="utf-8-sig"))
            for key in ("score_kind", "prediction_draws", "draw_seed", "observation_precision"):
                if key in provenance and provenance[key] != rule.get(key):
                    raise ValueError("Threshold scoring provenance mismatch: " + key)
        result["manual_threshold"] = rule["threshold"]
    table = paper_rows(rows, method_label, train_fraction)
    result["per_synthesizer"] = table
    out = new_directory(out)
    write_rows(out/"paper_table.csv", table)
    write_rows(out/"scored_observations.csv", rows)
    # AP uses continuous scores, never thresholded predictions.
    for name in ("real", "fake"):
        y = np.asarray([int(r["label"] == name) for r in rows])
        g = np.asarray([float(r["genuine_score"]) for r in rows]) * (1 if name == "real" else -1)
        p, recall, thresholds = precision_recall_curve(y, g)
        write_rows(out/("pr_"+name+".csv"), [{"precision": float(pp), "recall": float(rr),
                   "threshold": float(thresholds[i]) if i < len(thresholds) else ""}
                   for i, (pp, rr) in enumerate(zip(p, recall))])
    if rule is not None:
        write_rows(out/"threshold_predictions.csv", [dict(r, predicted_label=("fake" if
                   float(r["genuine_score"]) < float(rule["threshold"]) else "real")) for r in rows])
    if diagnostics:
        y = np.asarray([int(r["label"] == "fake") for r in rows])
        g = np.asarray([float(r["genuine_score"]) for r in rows])
        extra = {"note": "Optional diagnostics, not the paper primary table", "AUROC_fake": float(roc_auc_score(y, -g))}
        if rule is not None:
            detected = g < float(rule["threshold"])
            extra.update(accuracy=float((detected == y).mean()), real_fpr=float(detected[y == 0].mean()),
                         fake_tpr=float(detected[y == 1].mean()))
        write_json(out/"diagnostics.json", extra)
    write_json(out/"metrics.json", result)
    from .reporting import render_score_plots, render_report
    render_score_plots(rows, out)
    render_report(result, table, out)
    return result
