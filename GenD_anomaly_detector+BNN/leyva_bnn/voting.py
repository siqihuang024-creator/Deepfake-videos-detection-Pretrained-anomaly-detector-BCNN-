"""Frame decisions -> strict majority, plus separate continuous mean/video ranks."""
import json
import math
from collections import OrderedDict
from pathlib import Path

from .data import sha256
from .metrics import read_scores
from .workflows import new_directory, write_json, write_rows


BINDINGS = ("checkpoint_sha256", "score_kind", "prediction_draws", "draw_seed", "observation_precision")


def vote_videos(scores, decision, out, expected_frames=32, sampling_policy="consecutive"):
    if decision is None:
        raise ValueError("Voting requires a manual validation frame threshold")
    return aggregate_videos(scores, out, decision, expected_frames, sampling_policy)


def aggregate_videos(scores, out, decision=None, expected_frames=32, sampling_policy="consecutive"):
    if type(expected_frames) is not int or expected_frames < 1:
        raise ValueError("Positive integer expected_frames required")
    if sampling_policy not in ("consecutive", "uniform"):
        raise ValueError("Choose consecutive or uniform sampling")
    rows = read_scores(scores)
    if rows[0]["score_unit"] != "frame":
        raise ValueError("Voting requires per-frame scores, not weight draws or clip scores")
    rule = json.loads(Path(decision).read_text(encoding="utf-8-sig")) if decision is not None else None
    if rule is not None and (rule.get("selection") != "manual_validation_inspection" or rule.get("selection_split") != "validation"
            or rule.get("score_unit") != "frame" or rule.get("high_score") != "real"
            or rule.get("fake_rule") != "genuine_score < threshold"):
        raise ValueError("Need a manual validation FRAME threshold")
    threshold = float(rule["threshold"]) if rule is not None else None
    if threshold is not None and not math.isfinite(threshold):
        raise ValueError("Invalid frame threshold")
    sidecar = Path(scores).parent / "scoring.json"
    scoring = json.loads(sidecar.read_text(encoding="utf-8-sig")) if sidecar.exists() else {}
    for key in BINDINGS:
        if rule is not None and key in scoring and scoring[key] != rule.get(key):
            raise ValueError("Threshold scoring provenance mismatch: " + key)
    groups = OrderedDict()
    for row in rows:
        groups.setdefault(row["video_id"], []).append(row)
    means, votes = [], []
    for video, members in groups.items():
        if len(members) != expected_frames:
            raise ValueError("Video {} needs exactly {} frames, found {}; no silent dropping/padding".format(
                video, expected_frames, len(members)))
        for key in ("source_id", "label", "split", "track_id", "dataset", "method", "engine", "condition", "condition_value"):
            if len({r.get(key, "") for r in members}) != 1:
                raise ValueError("Inconsistent video metadata: " + key)
        try:
            indices = [int(r["frame_index"]) for r in members]
        except (ValueError, KeyError):
            raise ValueError("Explicit original frame_index required for voting")
        if min(indices) < 0 or len(set(indices)) != len(indices):
            raise ValueError("Duplicate/negative frame indices")
        members = [r for _, r in sorted(zip(indices, members), key=lambda item: item[0])]
        indices = sorted(indices)
        if sampling_policy == "consecutive" and any(b != a + 1 for a, b in zip(indices, indices[1:])):
            raise ValueError("Consecutive voting cannot join a missing-frame gap")
        try:
            times = [float(r["timestamp_seconds"]) for r in members]
        except (ValueError, KeyError):
            raise ValueError("Explicit source timestamps required for voting")
        if not all(math.isfinite(t) and t >= 0 for t in times) or any(b <= a for a, b in zip(times, times[1:])):
            raise ValueError("Invalid or nonincreasing source timestamps")
        values = [float(r["genuine_score"]) for r in members]
        record = {k: v for k, v in members[0].items() if k in
                  ("source_id", "label", "split", "track_id", "dataset", "method", "engine", "condition", "condition_value")}
        record.update(sample_id=video, video_id=video, score_unit="video", frames=expected_frames,
                      first_frame_index=indices[0], last_frame_index=indices[-1],
                      first_to_last_seconds=times[-1]-times[0])
        means.append(dict(record, genuine_score=sum(values)/expected_frames, aggregation="mean frame score"))
        if threshold is not None:
            real = sum(value >= threshold for value in values)
            votes.append(dict(record, genuine_score=real/expected_frames, aggregation="real vote fraction",
                              frame_threshold=threshold, real_votes=real, fake_votes=expected_frames-real,
                              predicted_label="real" if real * 2 > expected_frames else "fake"))
    out = new_directory(out)
    write_rows(out / "video_mean_scores.csv", means)
    if votes:
        write_rows(out / "video_vote_scores.csv", votes)
    provenance = {"split": rows[0]["split"], "score_unit": "video", "high_score": "real",
                  "videos": len(means), "expected_frames": expected_frames, "sampling_policy": sampling_policy,
                  "frame_threshold": threshold, "threshold_sha256": sha256(decision) if decision is not None else None,
                  "frame_scores_sha256": sha256(scores),
                  "decision": "real iff strictly more than half real votes; ties fake" if votes else "not applied",
                  "mean_score_mAP_depends_on_frame_threshold": False,
                  "vote_fraction_mAP_depends_on_frame_threshold": True,
                  "frame_sequence_proves_person_identity": False}
    provenance.update({key: scoring[key] for key in BINDINGS if key in scoring})
    write_json(out / "scoring.json", provenance)
    if not votes:
        return provenance
    diagnostics = {"videos": len(votes), "accuracy": sum(r["predicted_label"] == r["label"] for r in votes)/len(votes),
                   "note": "Hard voting diagnostics; AP/mAP use the separate continuous score CSVs"}
    for label in ("real", "fake"):
        members = [r for r in votes if r["label"] == label]
        diagnostics[label + "_videos"] = len(members)
        if members:
            diagnostics[label + "_predicted_fake_fraction"] = sum(r["predicted_label"] == "fake" for r in members)/len(members)
    write_json(out / "vote_diagnostics.json", diagnostics)
    return provenance
