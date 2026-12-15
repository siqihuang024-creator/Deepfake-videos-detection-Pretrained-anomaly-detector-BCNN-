"""Bounded face diagnostic; not the final sampling/tracking protocol.

Reuses the legacy RetinaFace and alignment functions, never its frame sampler.
Scans a native decoded prefix and accepts only single-face runs passing recorded
IoU/pixel-change guards. These guards do NOT prove person identity or shot identity.
No GenD/BNN inference, target fitting, dataset changes or final-test access.
"""
import argparse
import csv
import hashlib
import importlib
import inspect
import json
import math
import os
from pathlib import Path
import random
import sys
import zipfile


WEIGHT_SHA256 = "5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91"


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False), encoding="utf-8")


def box_iou(a, b):
    area_a = max(0., a[2] - a[0]) * max(0., a[3] - a[1])
    area_b = max(0., b[2] - b[0]) * max(0., b[3] - b[1])
    intersection = max(0., min(a[2], b[2]) - max(a[0], b[0])) * max(
        0., min(a[3], b[3]) - max(a[1], b[1]))
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.


def select_window(records, length=32, minimum_iou=.3, maximum_change=.35):
    """Center of longest eligible run in scanned prefix; earliest run wins ties."""
    longest, run = [], []
    for row in records:
        timestamp = row.get("time_seconds")
        valid = (row.get("reason") == "ok" and timestamp is not None
                 and math.isfinite(timestamp))
        if not valid:
            run = []
            continue
        if run:
            previous = run[-1]
            connected = (row["decoded_frame_index"] == previous["decoded_frame_index"] + 1
                         and timestamp > previous["time_seconds"]
                         and box_iou(previous["box"], row["box"]) >= minimum_iou
                         and row.get("pixel_change", 0.) <= maximum_change)
            if not connected:
                run = []
        run.append(row)
        if len(run) > len(longest):
            longest = list(run)
    if len(longest) < length:
        return [], len(longest)
    start = (len(longest) - length) // 2
    return longest[start:start + length], len(longest)


ENGINES = ("diff2lip", "facefusion", "hellomeme", "latentsync", "liveportrait", "memo")


def identity_partition(definitions):
    identities = [r["identity"].strip() for r in definitions]
    if len(set(identities)) != len(identities) or len(identities) != 280:
        raise ValueError("Expected 280 unique official DeepSpeak identities")
    ids = sorted(r["identity"].strip() for r in definitions if r["split"].strip() == "train")
    if len(ids) != 224:
        raise ValueError("Expected 224 official training identities")
    random.Random(42).shuffle(ids)
    return set(ids[45:]), set(ids[:45])


def ranked_take(rows, count, cohort, diversity_key=None):
    """Fixed hash ranking, never detector scores; prefer distinct groups first."""
    def rank(row):
        text = "42|{}|{}".format(cohort, row["relative_path"])
        return hashlib.sha256(text.encode("utf-8")).hexdigest(), row["relative_path"]
    ordered = sorted(rows, key=rank)
    chosen, used_groups, used_paths = [], set(), set()
    for row in ordered:
        group = diversity_key(row) if diversity_key else row["relative_path"]
        if group not in used_groups and row["relative_path"] not in used_paths:
            chosen.append(row)
            used_groups.add(group)
            used_paths.add(row["relative_path"])
        if len(chosen) == count:
            return chosen
    for row in ordered:
        if row["relative_path"] not in used_paths:
            chosen.append(row)
            used_paths.add(row["relative_path"])
        if len(chosen) == count:
            return chosen
    raise ValueError("Insufficient eligible metadata in {}: need {}, found {}".format(
        cohort, count, len(chosen)))


def expanded_samples(hdtf_rows, definitions, real_rows, fake_rows):
    training, validation = identity_partition(definitions)
    hdtf = [{"dataset": "HDTF", "role": "legacy_train_candidate_diagnostic_only", "label": "real",
             "relative_path": r["rel_path"], "source_family": r["source_clip"],
             "identity_hint_not_verified": r.get("identity_hint", "")}
            for r in hdtf_rows if r["dataset"] == "HDTF" and r["split"] == "train"]
    samples = ranked_take(hdtf, 8, "hdtf-real", lambda r: r["source_family"])
    for role, identities in (("training_candidate", training), ("validation", validation)):
        candidates = [{"dataset": "DeepSpeak-v2", "role": role, "label": "real",
                       "relative_path": "DeepSpeak-v2/extracted/real/" + r["video-file"].strip(),
                       "identity": r["identity"].strip()}
                      for r in real_rows if r["identity"].strip() in identities]
        samples += ranked_take(candidates, 8, role + "-real", lambda r: r["identity"])
    for engine in ENGINES:
        candidates = [{"dataset": "DeepSpeak-v2", "role": "validation", "label": "fake",
                       "relative_path": "DeepSpeak-v2/extracted/{}/{}".format(engine, r["video-file"].strip()),
                       "engine": engine, "kind": r["kind"].strip(),
                       "identity_source": r["identity-source"].strip(),
                       "identity_target": r["identity-target"].strip()}
                      for r in fake_rows if r["engine"].strip() == engine
                      and r["identity-source"].strip() in validation
                      and r["identity-target"].strip() in validation]
        samples += ranked_take(candidates, 4, engine + "-validation-fake",
                               lambda r: (r["identity_source"], r["identity_target"]))
    if len(samples) != 48 or len({r["relative_path"] for r in samples}) != 48:
        raise ValueError("Expected 48 distinct diagnostic videos")
    return samples


def sample_videos(project, data_root, scope="smoke"):
    old = project / "work/segment_data_v1_20261126_132052/selected_originals.csv"
    rows = read_csv(old)
    ds = data_root / "DeepSpeak-v2"
    definitions = read_csv(ds / "annotations-split-def.csv")
    real_rows = read_csv(ds / "annotations-real.csv")
    if scope == "expanded":
        return expanded_samples(rows, definitions, real_rows, read_csv(ds / "annotations-fake.csv"))
    hdtf = sorted({r["rel_path"] for r in rows
                   if r["dataset"] == "HDTF" and r["split"] == "train"})[:3]
    samples = [{"dataset": "HDTF", "role": "legacy_train_candidate_diagnostic_only",
                "relative_path": name, "label": "real"} for name in hdtf]
    training, _ = identity_partition(definitions)
    first_by_identity = {}
    for row in sorted(real_rows, key=lambda r: r["video-file"]):
        identity = row["identity"].strip()
        if identity in training:
            first_by_identity.setdefault(identity, row["video-file"].strip())
    for identity in sorted(first_by_identity)[:3]:
        samples.append({"dataset": "DeepSpeak-v2", "role": "training_candidate",
                        "relative_path": "DeepSpeak-v2/extracted/real/" + first_by_identity[identity],
                        "identity": identity, "label": "real"})
    if len(samples) != 6:
        raise ValueError("Expected three HDTF and three distinct-identity DeepSpeak samples")
    return samples


def inspect_video(sample, args, model, detect, align, destination):
    import av
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw

    path = args.data_root / sample["relative_path"]
    frames, records, previous_thumbnail = {}, [], None
    result = dict(sample, status="started", scanned_frames=0)
    try:
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            stream.thread_count = 1
            result.update(average_rate=str(stream.average_rate), time_base=str(stream.time_base))
            for index, frame in enumerate(container.decode(stream)):
                if index >= args.max_frames:
                    break
                image = frame.to_ndarray(format="bgr24")
                time = float(frame.time) if frame.time is not None else None
                if time is not None and not math.isfinite(time):
                    time = None
                thumb = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (32, 32)).astype("float32")
                change = float(np.abs(thumb - previous_thumbnail).mean() / 255.) if previous_thumbnail is not None else 0.
                previous_thumbnail = thumb
                boxes, landmarks, fallback = detect(model, image, "pad_on_empty_v1")
                row = {"decoded_frame_index": index, "pts": int(frame.pts) if frame.pts is not None else None,
                       "time_base": str(frame.time_base), "time_seconds": time,
                       "detection_count": len(boxes), "pixel_change": change,
                       "reason": "face_count_not_one", "fallback": fallback}
                if len(boxes) == 1:
                    box = np.asarray(boxes[0], dtype="float64")
                    points = np.asarray(landmarks[0], dtype="float64")
                    finite = (box.shape == (5,) and points.shape == (5, 2)
                              and np.isfinite(box).all() and np.isfinite(points).all()
                              and box[2] > box[0] and box[3] > box[1])
                    if finite:
                        row.update(reason="ok", box=box[:4].tolist(), confidence=float(box[4]),
                                   landmarks=points.tolist())
                        frames[index] = image
                    else:
                        row["reason"] = "invalid_geometry"
                if getattr(frame, "is_corrupt", False):
                    row["reason"] = "corrupt_frame"
                if time is None:
                    row["reason"] = "missing_timestamp"
                records.append(row)
        result["scanned_frames"] = len(records)
        selected, longest = select_window(records, 32, args.minimum_iou, args.maximum_change)
        result.update(longest_eligible_run=longest,
                      detection_count_histogram={str(n): sum(r["detection_count"] == n for r in records)
                                                 for n in sorted({r["detection_count"] for r in records})})
        if not selected:
            result["status"] = "no_eligible_window"
        else:
            sheet = Image.new("RGB", (8 * 128, 4 * 148), "white")
            pen = ImageDraw.Draw(sheet)
            for j, row in enumerate(selected):
                index = row["decoded_frame_index"]
                crop, _ = align(frames[index], np.asarray(row["landmarks"], dtype="float32"),
                                target_size=(224, 224), scale=1.3)
                if crop.shape != (224, 224, 3):
                    raise ValueError("Unexpected aligned crop shape")
                name = "frame_{:06d}.png".format(index)
                if not cv2.imwrite(str(destination / name), crop):
                    raise IOError("Failed crop write")
                row["crop_file"] = name
                tile = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)).resize((128, 128))
                x, y = (j % 8) * 128, (j // 8) * 148
                sheet.paste(tile, (x, y))
                pen.text((x + 2, y + 129), "{} {:.3f}s".format(index, row["time_seconds"]), fill="black")
            sheet.save(str(destination / "contact_sheet.png"))
            indices = [r["decoded_frame_index"] for r in selected]
            assert len(indices) == 32 and all(b == a + 1 for a, b in zip(indices, indices[1:]))
            result.update(status="diagnostic_window_written", frame_indices=indices,
                          first_to_last_seconds=selected[-1]["time_seconds"] - selected[0]["time_seconds"],
                          time_step_min_seconds=min(b["time_seconds"] - a["time_seconds"]
                                                    for a, b in zip(selected, selected[1:])),
                          time_step_max_seconds=max(b["time_seconds"] - a["time_seconds"]
                                                    for a, b in zip(selected, selected[1:])),
                          selected=selected, contact_sheet="contact_sheet.png")
    except Exception as error:
        result.update(status="error", error=repr(error), scanned_frames=len(records))
    write_json(destination / "detections.json", records)
    write_json(destination / "result.json", result)
    return result


def cohort_coverage(results):
    groups = {}
    for row in results:
        key = (row["dataset"], row["role"], row["label"], row.get("engine", ""))
        group = groups.setdefault(key, {"dataset": key[0], "role": key[1], "label": key[2],
                                       "engine": key[3], "attempted": 0, "windows_written": 0,
                                       "no_eligible_window": 0, "errors": 0})
        group["attempted"] += 1
        group["windows_written"] += row["status"] == "diagnostic_window_written"
        group["no_eligible_window"] += row["status"] == "no_eligible_window"
        group["errors"] += row["status"] == "error"
    return [groups[key] for key in sorted(groups)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("/data/datasets/shuang"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--scope", choices=("smoke", "expanded"), default="smoke")
    parser.add_argument("--max-frames", type=int, default=128)
    parser.add_argument("--minimum-iou", type=float, default=.3)
    parser.add_argument("--maximum-change", type=float, default=.35)
    args = parser.parse_args()
    if not 32 <= args.max_frames <= 256:
        parser.error("Bounded pilot requires 32..256 maximum frames")
    if not 0 <= args.minimum_iou <= 1 or not 0 <= args.maximum_change <= 1:
        parser.error("Diagnostic guards must be finite values in [0,1]")
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    legacy = args.project / "GenD_anomaly_detector"
    weight = args.project / "work/weights/det_10g.onnx"
    if sha256(weight) != WEIGHT_SHA256:
        raise ValueError("RetinaFace weight differs from the checked legacy file")
    samples = sample_videos(args.project, args.data_root, args.scope)
    if args.output.exists():
        raise FileExistsError("Use a new output directory; this script never overwrites a run")
    sys.path[:0] = [str(legacy / "scripts"), str(legacy)]
    from preprocess_videos import build_detector
    from gad.face_detection import detect_with_policy
    model = build_detector(str(weight), cpu=args.device == "cpu")
    providers = model.session.get_providers()
    if args.device == "cuda" and "CUDAExecutionProvider" not in providers:
        raise RuntimeError("CUDA requested but unavailable; do not silently substitute CPU")
    from detector import align_face
    args.output.mkdir(parents=True, exist_ok=False)
    contract = {"purpose": "bounded preprocessing diagnostic, not final manifest or training",
                "scope": args.scope, "sample_selection": "fixed before detection, hash-ranked in expanded scope",
                "cohort_quota": "expanded: HDTF real8, DeepSpeak training real8, validation real8, fake4 per engine",
                "visibility_policy": "No automatic occlusion/lighting exclusion; manual review pending",
                "scan": "first at most max_frames native decoded frames; no resampling/padding missing frames",
                "window": "center of longest eligible single-face run in scanned prefix; earliest tie",
                "guard_limitations": "IoU and image-change guards do not prove person/shot identity; review sheets",
                "formal_sampling_policy_locked": False, "device": args.device, "providers": providers,
                "max_frames": args.max_frames, "minimum_iou": args.minimum_iou,
                "maximum_change": args.maximum_change, "detection_policy": "pad_on_empty_v1",
                "weight_sha256": WEIGHT_SHA256, "script_sha256": sha256(__file__),
                "legacy_detector_code_sha256": sha256(legacy / "scripts/preprocess_videos.py"),
                "legacy_policy_code_sha256": sha256(legacy / "gad/face_detection.py"),
                "alignment_code_sha256": sha256(inspect.getfile(align_face)), "samples": samples,
                "runtime": {n: getattr(importlib.import_module(n), "__version__", "unknown")
                            for n in ("av", "cv2", "numpy", "onnxruntime", "PIL")}}
    write_json(args.output / "contract.json", contract)
    fields = sorted({key for row in samples for key in row})
    with (args.output / "samples.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(samples)
    results = []
    for index, sample in enumerate(samples):
        name = "{:02d}_{}".format(index, sample["dataset"])
        destination = args.output / name
        destination.mkdir()
        result = inspect_video(sample, args, model, detect_with_policy, align_face, destination)
        result["output_subdirectory"] = name
        results.append(result)
        print(json.dumps({"sample": sample["relative_path"], "status": result["status"],
                          "longest_run": result.get("longest_eligible_run"),
                          "error": result.get("error")}, ensure_ascii=False), flush=True)
        write_json(args.output / "summary.json", {"complete": False, "results": results})
    coverage = cohort_coverage(results)
    write_json(args.output / "summary.json", {"complete": True, "samples": len(samples),
               "windows_written": sum(r["status"] == "diagnostic_window_written" for r in results),
               "coverage": coverage, "not_final_eligibility_decisions": True, "results": results})
    for row in coverage:
        print("COVERAGE: " + json.dumps(row, ensure_ascii=False), flush=True)
    with zipfile.ZipFile(str(args.output / "review.zip"), "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(args.output.rglob("*")):
            if path.is_file() and (path.name in ("contract.json", "summary.json", "samples.csv", "result.json",
                                                "detections.json", "contact_sheet.png")):
                archive.write(str(path), str(path.relative_to(args.output)))
    print("OUTPUT: " + str(args.output), flush=True)
    print("REVIEW_ARCHIVE: " + str(args.output / "review.zip"), flush=True)
    return int(any(r["status"] == "error" for r in results))


if __name__ == "__main__":
    raise SystemExit(main())
