"""Use old fixed split assignments and face paths, not old SVDD scores/features.

Input: training_units.csv and the corresponding frame_paths.txt from the existing
candidate cache. Unit video_key must occur as an exact directory suffix. No
per-score filtering, new frame sampling, final-test discovery or data copying.
"""
import argparse
import csv
import sys
from pathlib import Path, PurePosixPath

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from leyva_bnn.data import read_manifest, sha256
from leyva_bnn.workflows import new_directory, write_json, write_rows


def prepare(units_path, frame_paths, out):
    with Path(units_path).open(encoding="utf-8-sig", newline="") as stream:
        units = list(csv.DictReader(stream))
    # Explicit migration to the user's three-role protocol. Old exploratory data
    # stay validation; they are never relabelled as fresh final test observations.
    roles = {"gradient_fit": "train", "early_stop": "validation", "calibration": "validation",
             "dev": "validation", "test": "test"}
    indexed = {}
    for row in units:
        if row["head_role"] not in roles or row["video_key"] in indexed:
            raise ValueError("Unsupported legacy role or duplicate video key")
        indexed[row["video_key"]] = row
    rows = []
    counts = dict.fromkeys(indexed, 0)
    for raw in Path(frame_paths).read_text(encoding="utf-8-sig").splitlines():
        if not raw.strip():
            continue
        posix = PurePosixPath(raw.strip().replace("\\", "/"))
        matched = [k for k in indexed if posix.parent.as_posix().endswith("/"+k)
                   or posix.parent.as_posix() == k]
        if not matched:
            continue  # Candidate cache also contains unused units; membership is pre-fixed.
        if len(matched) != 1:
            raise ValueError("Ambiguous frame-to-unit mapping")
        key = matched[0]
        unit = indexed[key]
        counts[key] += 1
        record = {"sample_id": key+"/"+posix.name, "path": raw.strip(), "video_id": key,
                     "source_id": unit["source_clip"], "split": roles[unit["head_role"]],
                     "label": "real" if int(unit["label"]) == 0 else "fake",
                     "dataset": unit.get("dataset") or key.split("/")[0]}
        for field in ("method", "engine", "manipulation"):
            if unit.get(field):
                record[field] = unit[field]
        rows.append(record)
    if any(v == 0 for v in counts.values()):
        raise ValueError("Some selected units have no matching face paths; inspect cache/key provenance")
    out = new_directory(out)
    write_rows(out/"manifest.csv", rows)
    read_manifest(out/"manifest.csv")
    write_json(out/"preparation.json", {"units_sha256": sha256(units_path),
                                       "frame_paths_sha256": sha256(frame_paths),
                                       "frames": len(rows), "selected_units": len(units),
                                       "existing_roles_reused": False, "legacy_role_mapping": roles,
                                       "protocol": "train_validation_test_manual_threshold_v1", "old_scores_read": False,
                                       "label_mapping": "old real=0/fake=1 -> new literal real/fake"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--units", type=Path, required=True)
    parser.add_argument("--frame-paths", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.units, args.frame_paths, args.out)
