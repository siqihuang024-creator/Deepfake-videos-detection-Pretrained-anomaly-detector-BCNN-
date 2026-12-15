"""Formal score provenance is mandatory; legacy diagnostic tables remain readable."""
import json
from pathlib import Path


BINDINGS = ("checkpoint_sha256", "score_kind", "prediction_draws", "draw_seed", "observation_precision")


def scoring_provenance(scores, rows):
    sidecar = Path(scores).parent / "scoring.json"
    metadata = json.loads(sidecar.read_text(encoding="utf-8-sig")) if sidecar.exists() else {}
    modes = {r.get("experiment_mode", "diagnostic") for r in rows}
    if len(modes) != 1:
        raise ValueError("Mixed formal/diagnostic scoring observations")
    formal = ("formal" in modes or metadata.get("experiment_mode") == "formal"
              or metadata.get("config", {}).get("experiment_mode") == "formal")
    if formal:
        if not sidecar.exists() or any(key not in metadata or metadata[key] in (None, "") for key in BINDINGS):
            raise ValueError("Formal scoring requires scoring.json and all checkpoint/score/draw/precision bindings")
        if modes != {"formal"}:
            raise ValueError("Formal score rows require explicit experiment_mode=formal")
        if metadata.get("experiment_mode", metadata.get("config", {}).get("experiment_mode")) != "formal":
            raise ValueError("Formal score metadata disagrees with row experiment mode")
    return metadata


def check_decision_bindings(scoring, rule):
    formal = (scoring.get("experiment_mode") == "formal"
              or scoring.get("config", {}).get("experiment_mode") == "formal")
    for key in BINDINGS:
        if (formal or key in scoring) and (key not in scoring or scoring[key] != rule.get(key)):
            raise ValueError("Threshold scoring provenance mismatch: " + key)
