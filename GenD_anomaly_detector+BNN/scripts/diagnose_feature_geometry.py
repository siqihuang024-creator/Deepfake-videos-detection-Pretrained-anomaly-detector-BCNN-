"""Read-only geometry diagnostics for a completed real-feature pilot; no BNN updates."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def load_verified(run):
    run = Path(run)
    completion = json.loads((run / "completion.json").read_text(encoding="utf-8-sig"))
    metadata = json.loads((run / "features/metadata.json").read_text(encoding="utf-8-sig"))
    if completion.get("complete") is not True or completion.get("bnn_updates") != 0:
        raise ValueError("Requires a completed feature-only pilot")
    if completion.get("final_test_read") is not False:
        raise ValueError("Final-test access is outside this diagnostic scope")
    if completion.get("cache_metadata") != metadata:
        raise ValueError("Completion/cache metadata differ")
    if (metadata.get("normalization") != "none" or metadata.get("feature_unit") != "frame"
            or metadata.get("dimension") != 1024):
        raise ValueError("Requires raw per-frame 1024-dimensional features")
    checked = {}
    for relative, key in (("features/features.npy", "features_sha256"),
                          ("features/manifest.csv", "manifest_sha256"),
                          ("pilot_manifest.csv", "source_manifest_sha256")):
        checked[relative] = digest(run / relative)
        if checked[relative] != metadata.get(key):
            raise ValueError("Cache hash mismatch: " + relative)
    with (run / "features/manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("Empty/duplicate sample membership")
    if any(r["split"] not in ("train", "validation") or r["label"] not in ("real", "fake")
           or (r["split"] == "train" and r["label"] != "real") for r in rows):
        raise ValueError("Only real train and real/fake validation observations are allowed")
    values = np.load(str(run / "features/features.npy"), allow_pickle=False)
    if values.dtype != np.float32 or values.shape != (len(rows), 1024):
        raise ValueError("Unexpected feature dtype/shape")
    if metadata.get("samples") != len(rows) or not np.isfinite(values).all():
        raise ValueError("Wrong sample count or nonfinite features")
    indices = [int(r["feature_index"]) for r in rows]
    if sorted(indices) != list(range(len(rows))):
        raise ValueError("Feature indices must form a bijection")
    values = values[indices].astype(np.float64)
    if np.any(np.linalg.norm(values, axis=1) <= 0):
        raise ValueError("Cosine is undefined for zero-norm features")
    videos = defaultdict(list)
    for i, row in enumerate(rows):
        videos[row["video_id"]].append(i)
    source_roles = defaultdict(set)
    for row in rows:
        source_roles[row["source_id"]].add(row["split"])
    if any(len(roles) != 1 for roles in source_roles.values()):
        raise ValueError("Source membership crosses roles")
    for members in videos.values():
        roles = {(rows[i]["split"], rows[i]["label"], rows[i]["dataset"], rows[i]["engine"])
                 for i in members}
        ordered = sorted(members, key=lambda i: int(rows[i]["frame_index"]))
        frames = np.array([int(rows[i]["frame_index"]) for i in ordered])
        times = np.array([float(rows[i]["timestamp_seconds"]) for i in ordered])
        if (len(roles) != 1 or len(members) != 32 or not np.all(np.diff(frames) == 1)
                or not np.isfinite(times).all() or not np.all(np.diff(times) > 0)):
            raise ValueError("Invalid diagnostic window membership/continuity")
    ledger = json.loads((run / "video_ledger.json").read_text(encoding="utf-8-sig"))
    failures = sum(row["status"] != "diagnostic_window_written" for row in ledger)
    coverage = completion["coverage"]
    if (coverage["attempted"] != len(ledger) or coverage["windows"] != len(videos)
            or coverage["frames"] != len(rows) or len(ledger) != len(videos) + failures):
        raise ValueError("Coverage/ledger counts disagree")
    checked["completion.json"] = digest(run / "completion.json")
    checked["features/metadata.json"] = digest(run / "features/metadata.json")
    checked["video_ledger.json"] = digest(run / "video_ledger.json")
    return values, rows, {"input_sha256": checked, "coverage": coverage,
                          "checkpoint_sha256": metadata["checkpoint_sha256"],
                          "extraction_environment": metadata.get("environment", {})}


def describe(values):
    values = np.asarray(values, dtype=np.float64)
    if not values.size:
        return {"count": 0}
    q = np.percentile(values, [0, 5, 25, 50, 75, 95, 100])
    result = dict(zip(("min", "p05", "p25", "median", "p75", "p95", "max"), map(float, q)))
    result.update(count=int(values.size), mean=float(values.mean()), std=float(values.std()))
    return result


def pair_summary(values, video_ids):
    norms = np.linalg.norm(values, axis=1)
    if np.any(norms <= 0):
        raise ValueError("Zero-norm feature/mean cannot define cosine")
    unit = values / norms[:, None]
    gram = np.clip(unit @ unit.T, -1.0, 1.0)
    left, right = np.triu_indices(len(values), k=1)
    same = np.asarray(video_ids)[left] == np.asarray(video_ids)[right]
    pairs = gram[left, right]
    return {"all_pairs": describe(pairs), "within_video": describe(pairs[same]),
            "between_video": describe(pairs[~same])}


def geometry(values, rows):
    videos = defaultdict(list)
    for i, row in enumerate(rows):
        videos[row["video_id"]].append(i)
    means = np.stack([values[ix].mean(axis=0) for ix in videos.values()])
    frame_pairs = pair_summary(values, [r["video_id"] for r in rows])
    adjacent = []
    for members in videos.values():
        ordered = sorted(members, key=lambda i: int(rows[i]["frame_index"]))
        unit = values[ordered] / np.linalg.norm(values[ordered], axis=1)[:, None]
        adjacent.extend(np.clip(np.sum(unit[:-1] * unit[1:], axis=1), -1.0, 1.0))
    average = values.mean(axis=0)
    energy = float(np.mean(np.sum(values * values, axis=1)))
    mean_energy = float(average @ average)
    # Eigenvalues of XX'/n equal the nonzero eigenvalues of X'X/n.
    eig = np.maximum(np.linalg.eigvalsh(values @ values.T / len(values)), 0.)
    centered = values - average
    ceig = np.maximum(np.linalg.eigvalsh(centered @ centered.T / len(values)), 0.)
    def spectrum(e):
        total = float(e.sum())
        return {"trace": total, "largest_eigenvalue": float(e[-1]),
                "top_eigenvalue_energy_fraction": float(e[-1] / total) if total else None,
                "participation_rank": float(total ** 2 / (e @ e)) if total else None}
    return {"frames": len(rows), "videos": len(videos),
            "frame_norm": describe(np.linalg.norm(values, axis=1)),
            "frame_cosine": frame_pairs, "adjacent_frame_cosine": describe(adjacent),
            "video_mean_norm": describe(np.linalg.norm(means, axis=1)),
            "video_mean_cosine": pair_summary(means, list(videos))["all_pairs"],
            "mean_vector_norm": float(np.sqrt(mean_energy)),
            "mean_energy_fraction": mean_energy / energy,
            "uncentered_second_moment": spectrum(eig), "centered_covariance": spectrum(ceig)}


def analyze(values, rows):
    # Rows are grouped before geometry; labels never influence any fitted transform.
    groups = {"all_diagnostic": list(range(len(rows)))}
    detailed = defaultdict(list)
    for i, r in enumerate(rows):
        groups.setdefault(r["split"] + ":" + r["label"], []).append(i)
        key = "|".join((r["dataset"], r["split"], r["label"], r["engine"] or "-"))
        detailed[key].append(i)
    groups.update(detailed)
    return {name: geometry(values[ix], [rows[i] for i in ix]) for name, ix in groups.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError("Choose a new diagnostic output directory")
    values, rows, provenance = load_verified(args.run)
    groups = analyze(values, rows)
    args.out.mkdir(parents=True, exist_ok=False)
    report = dict(provenance, groups=groups, script_sha256=digest(__file__),
                  no_features_modified=True, no_transform_fitted=True,
                  bnn_updates=0, final_test_read=False,
                  limits="47-window diagnostic subset; pair counts are not independent videos; "
                         "cosine is not a universal stability threshold; no convergence tested")
    (args.out / "geometry.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    with (args.out / "geometry_summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["group", "frames", "videos", "norm_median",
                                "within_mean", "between_mean", "between_p05", "between_p95",
                                "video_mean_cosine", "mean_energy_fraction", "second_moment_rank"])
        writer.writeheader()
        for name, group in groups.items():
            cross = group["frame_cosine"]["between_video"]
            writer.writerow(dict(group=name, frames=group["frames"], videos=group["videos"],
                                 norm_median=group["frame_norm"]["median"],
                                 within_mean=group["frame_cosine"]["within_video"].get("mean"),
                                 between_mean=cross.get("mean"), between_p05=cross.get("p05"),
                                 between_p95=cross.get("p95"),
                                 video_mean_cosine=group["video_mean_cosine"].get("mean"),
                                 mean_energy_fraction=group["mean_energy_fraction"],
                                 second_moment_rank=group["uncentered_second_moment"]["participation_rank"]))
    print("CACHE_VERIFIED: " + json.dumps(provenance["coverage"]))
    for name in ("train:real", "validation:real", "validation:fake"):
        if name in groups:
            print("GEOMETRY: " + json.dumps({"group": name, **groups[name]}))
    print("OUTPUT: " + str(args.out.resolve()))


if __name__ == "__main__":
    main()
