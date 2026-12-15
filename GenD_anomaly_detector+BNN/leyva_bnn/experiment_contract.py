"""Formal/diagnostic execution boundary; no transformations or model changes."""
import hashlib
import json
from pathlib import Path


def training_contract(config, rows):
    diagnostic = [r["sample_id"] for r in rows if any(
        word in str(r.get(key, "")).lower()
        for key in ("scope", "track_status", "track_id") for word in ("pilot", "diagnostic", "not_identity_certified"))]
    if config.experiment_mode == "formal":
        if diagnostic:
            raise ValueError("Formal training refuses pilot/diagnostic-only members")
        if any(r.get("scope") != "formal_v1" for r in rows):
            raise ValueError("Formal training requires an explicitly registered scope=formal_v1 manifest")
        if config.architecture == "gend_features":
            if any(not r.get("track_id") or r.get("track_status") != "verified_same_person_same_shot"
                   for r in rows):
                raise ValueError("Formal video members require registered same-person/same-shot tracks")
    method = config.to_dict()
    method.pop("device")
    fingerprint = hashlib.sha256(json.dumps(method, sort_keys=True, separators=(",", ":"),
                                           ensure_ascii=True).encode("utf-8")).hexdigest()
    return {"experiment_mode": config.experiment_mode,
            "formal_result_eligible": config.experiment_mode == "formal",
            "method_config_sha256": fingerprint,
            "implementation_sha256": {name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
                                      for name in ("config.py", "models.py", "engine.py", "selection.py",
                                                   "workflows.py", "video_workflows.py", "experiment_contract.py", "provenance.py")},
            "method_profile": ("paper_fc1_dropout_manual_accuracy_v1_" + config.input_adapter_profile
                               if config.experiment_mode == "formal" else "explicit_diagnostic_" + config.input_adapter_profile),
            "diagnostic_marked_frames": len(diagnostic),
            "boundary_note": "Scope/track annotations are declarations from preprocessing; "
                             "this gate cannot certify identity from pixels or replace a failure ledger."}
