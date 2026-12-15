"""Registered L2 frame-BNN diagnostic on the reviewed subset; not formal training."""
import argparse
import json
import sys
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.derive_l2_cache import derive
from scripts.diagnose_feature_geometry import load_verified
from leyva_bnn.config import Config
from leyva_bnn.data import feature_contract, sha256
from leyva_bnn.workflows import train


def run(pilot, out, device="cuda"):
    pilot, out = Path(pilot), Path(out)
    if out.exists():
        raise FileExistsError("Choose a new diagnostic run directory")
    _, rows, provenance = load_verified(pilot)
    if (provenance["checkpoint_sha256"] != "29104894f4c0b433a34c3bfaf8b1d909eac6f69092f85aa1961f0c8ae6ae5570"
            or provenance["input_sha256"]["features/features.npy"] != "22dbbb2f9d64e7c977bfd24cd8f4e07104cb4d05a8fc30ca075fea3353d68a50"):
        raise ValueError("Diagnostic input must match the reviewed frozen GenD weight and raw cache")
    if (len(rows) != 1504 or provenance["coverage"]["attempted"] != 48
            or sum(r["split"] == "train" and r["label"] == "real" for r in rows) != 512):
        raise ValueError("This short diagnostic is registered only for the reviewed 48-video pilot")
    config = Config.load(ROOT / "configs/gend_finetuned_l2_diagnostic.json")
    config.device = device
    config.validate(training=True)
    out.mkdir(parents=True, exist_ok=False)
    conversion = derive(pilot / "features", out / "l2_features")
    config_path = out / "effective_config.json"
    config_path.write_text(json.dumps(config.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    feature_contract(out / "l2_features/features.npy", out / "l2_features/metadata.json",
                     out / "l2_features/manifest.csv", config)
    print("CACHE_ADAPTED: " + json.dumps(conversion), flush=True)
    result = train(config, out / "l2_features/manifest.csv", out / "training",
                   out / "l2_features/features.npy", out / "l2_features/metadata.json")
    # Transfer only review evidence/scores. Checkpoints and raw/derived features stay on the server.
    files = [config_path, out / "l2_features/completion.json", out / "l2_features/metadata.json"]
    files += [out / "training" / name for name in ("registration.json", "completion.json", "history.csv", "selection_candidates.json")]
    files += sorted((out / "training/selection_candidates").glob("epoch_*/validation_scores.csv"))
    files += sorted((out / "training/selection_candidates").glob("epoch_*/scoring.json"))
    review = dict(purpose="diagnostic review only, no final-test data or formal result", training=result,
                  config_sha256=sha256(config_path), input_provenance=provenance,
                  required_manual_review="Inspect validation distributions across ALL saved epochs before choosing one common threshold",
                  files_sha256={p.relative_to(out).as_posix(): sha256(p) for p in files})
    (out / "review_manifest.json").write_text(json.dumps(review, indent=2, ensure_ascii=False), encoding="utf-8")
    files.append(out / "review_manifest.json")
    with zipfile.ZipFile(str(out / "review.zip"), "w", zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(str(path), path.relative_to(out).as_posix())
    print("DIAGNOSTIC_COMPLETE: " + json.dumps(result), flush=True)
    print("REVIEW_ZIP: " + str(out / "review.zip"), flush=True)
    print("OUTPUT: " + str(out), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    run(args.pilot, args.out, args.device)
