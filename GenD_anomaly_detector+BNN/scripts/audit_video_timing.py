"""CPU header audit of candidate train/validation data, plus three PTS checks.

No DFD or official DeepSpeak test videos, no reencoding/resampling, no inference.
Only the three named, previously inspected validation videos are decoded by
ffprobe -show_frames. All other videos receive a header probe only.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import statistics
import subprocess
import zipfile


PTS_CHECKS = (
    "DeepSpeak-v2/extracted/liveportrait/liveportrait-14526-14516-real.mp4",
    "DeepSpeak-v2/extracted/facefusion/facefusion-13281-13395.mp4",
    "DeepSpeak-v2/extracted/real/442-11063.mp4",
)


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False), encoding="utf-8")


def write_csv(path, rows):
    fields = sorted({key for row in rows for key in row})
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def positive_number(value):
    try:
        number = float(Fraction(str(value)))
        return number if math.isfinite(number) and number > 0 else None
    except (ValueError, ZeroDivisionError, TypeError, OverflowError):
        return None


def build_candidates(parents, old_candidates, definitions, real_rows, fake_rows):
    ids = [r["identity"].strip() for r in definitions]
    if len(set(ids)) != len(ids) or len(ids) != 280:
        raise ValueError("Expected 280 unique official identities")
    official_train = sorted(r["identity"].strip() for r in definitions if r["split"].strip() == "train")
    if len(official_train) != 224:
        raise ValueError("Expected 224 official train identities")
    random.Random(42).shuffle(official_train)
    validation, training = set(official_train[:45]), set(official_train[45:])
    rows = []
    for r in parents:
        if r["dataset"] == "HDTF":
            if r["split"] not in ("train", "calibration"):
                raise ValueError("Unexpected HDTF legacy role")
            rows.append(dict(dataset="HDTF", role="legacy_" + r["split"] + "_candidate", label="real",
                             engine="", relative_path=r["rel_path"], source_family=r["source_clip"]))
    for r in old_candidates:
        if r["dataset"] == "DFDC-Kaggle" and r["split"] == "dev":
            if r["label"] not in ("0", "1"):
                raise ValueError("Unexpected DFDC label")
            rows.append(dict(dataset="DFDC-Kaggle", role="previously_exposed_validation", engine="",
                             label="real" if r["label"] == "0" else "fake", relative_path=r["rel_path"],
                             source_family=r["source_clip"]))
    for r in real_rows:
        identity = r["identity"].strip()
        if identity in training or identity in validation:
            rows.append(dict(dataset="DeepSpeak-v2", role="training_candidate" if identity in training else "validation",
                             label="real", engine="", relative_path="DeepSpeak-v2/extracted/real/" + r["video-file"].strip(),
                             identity=identity))
    for r in fake_rows:
        source, target = r["identity-source"].strip(), r["identity-target"].strip()
        if source in validation and target in validation:
            engine = r["engine"].strip()
            rows.append(dict(dataset="DeepSpeak-v2", role="validation", label="fake", engine=engine,
                             relative_path="DeepSpeak-v2/extracted/{}/{}".format(engine, r["video-file"].strip()),
                             identity_source=source, identity_target=target))
    unique = {}
    for row in rows:
        path = row["relative_path"]
        if Path(path).is_absolute() or ".." in Path(path).parts:
            raise ValueError("Expected dataset-relative path")
        if path in unique and unique[path] != row:
            raise ValueError("Conflicting metadata for " + path)
        unique[path] = row
    return sorted(unique.values(), key=lambda r: (r["dataset"], r["role"], r["label"], r["engine"], r["relative_path"]))


def parse_header(data):
    streams = data.get("streams", [])
    if not streams:
        raise ValueError("No first video stream")
    video, container = streams[0], data.get("format", {})
    result = {key: video.get(key) for key in ("codec_name", "profile", "width", "height", "pix_fmt",
              "r_frame_rate", "avg_frame_rate", "time_base", "nb_frames")}
    result.update(avg_fps=positive_number(video.get("avg_frame_rate")),
                  base_fps=positive_number(video.get("r_frame_rate")),
                  stream_duration=positive_number(video.get("duration")),
                  container_duration=positive_number(container.get("duration")),
                  video_bit_rate=positive_number(video.get("bit_rate")),
                  container_bit_rate=positive_number(container.get("bit_rate")),
                  format_name=container.get("format_name"),
                  stream_encoder=video.get("tags", {}).get("encoder"),
                  container_encoder=container.get("tags", {}).get("encoder"))
    fps = result["avg_fps"]
    result["header_estimated_32_frame_span"] = 31 / fps if fps else None
    result["header_estimate_exceeds_1p28s"] = (31 / fps > 1.28) if fps else None
    return result


def probe(row, args):
    result = dict(row)
    path = args.data_root / row["relative_path"]
    try:
        if not path.is_file():
            raise FileNotFoundError(str(path))
        process = subprocess.run([args.ffprobe, "-v", "error", "-threads", "1", "-select_streams", "v:0",
            "-show_entries", "stream=codec_name,profile,width,height,pix_fmt,r_frame_rate,avg_frame_rate,time_base,nb_frames,duration,bit_rate:stream_tags=encoder:format=duration,format_name,bit_rate:format_tags=encoder",
            "-of", "json", str(path)], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            encoding="utf-8", errors="replace", timeout=args.timeout)
        if process.returncode:
            raise RuntimeError(process.stderr[:500])
        result.update(parse_header(json.loads(process.stdout)), status="ok", warning=process.stderr[:500])
    except Exception as error:
        result.update(status="error", error=repr(error)[:700])
    return result


def count_within_span(times, span):
    if len(times) < 1 or any(t is None or not math.isfinite(t) for t in times):
        return None
    if any(b <= a for a, b in zip(times, times[1:])):
        return None
    left, best = 0, 0
    for right, time in enumerate(times):
        while time - times[left] > span + 1e-8:
            left += 1
        best = max(best, right - left + 1)
    return best


def check_pts(relative, args, pilot_results):
    process = subprocess.run([args.ffprobe, "-v", "error", "-threads", "1", "-select_streams", "v:0",
        "-show_frames", "-show_entries", "frame=best_effort_timestamp_time,pts_time,duration_time",
        "-of", "json", str(args.data_root / relative)], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        encoding="utf-8", errors="replace", timeout=90)
    if process.returncode:
        raise RuntimeError(process.stderr[:500])
    data = json.loads(process.stdout)
    if not data.get("frames"):
        raise ValueError("No decoded video frames returned")
    times = []
    for frame in data.get("frames", []):
        raw = frame.get("best_effort_timestamp_time", frame.get("pts_time"))
        try:
            time = float(raw)
            times.append(time if math.isfinite(time) else None)
        except (ValueError, TypeError):
            times.append(None)
    gaps = [b - a for a, b in zip(times, times[1:]) if a is not None and b is not None]
    previous = pilot_results.get(relative)
    comparisons = []
    if previous:
        records = json.loads((args.pilot_run / previous["output_subdirectory"] / "detections.json").read_text(encoding="utf-8"))
        for row in records:
            index, time = row["decoded_frame_index"], row["time_seconds"]
            if index < len(times) and time is not None and times[index] is not None:
                comparisons.append(abs(time - times[index]))
    return {"relative_path": relative, "status": "ok", "full_ffprobe_frame_count": len(times),
            "missing_timestamps": sum(t is None for t in times), "nonincreasing_steps": sum(d <= 0 for d in gaps),
            "step_min": min(gaps) if gaps else None, "step_median": statistics.median(gaps) if gaps else None,
            "step_max": max(gaps) if gaps else None, "pilot_pts_compared": len(comparisons),
            "pilot_pts_max_difference_seconds": max(comparisons) if comparisons else None,
            "maximum_available_frames_within_span": {str(t): count_within_span(times, t) for t in (1.28, 2., 4.2)},
            "interpretation": "Availability only, not a sampler/face-track check. Matching decoders does not prove a correct capture clock.",
            "frames": data.get("frames", []), "warning": process.stderr[:500]}


def aggregate(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["dataset"], row["role"], row["label"], row["engine"])].append(row)
    result = []
    for key, group in sorted(groups.items()):
        ok = [r for r in group if r["status"] == "ok"]
        fps = [r["avg_fps"] for r in ok if r.get("avg_fps")]
        item = dict(zip(("dataset", "role", "label", "engine"), key))
        item.update(videos=len(group), ok=len(ok), errors=len(group) - len(ok),
                    codec_counts=dict(Counter(r.get("codec_name", "unknown") for r in ok)),
                    header_avg_fps_min=min(fps) if fps else None,
                    header_avg_fps_median=statistics.median(fps) if fps else None,
                    header_avg_fps_max=max(fps) if fps else None,
                    top_header_avg_rates=Counter(r.get("avg_frame_rate", "unknown") for r in ok).most_common(8),
                    estimated_span_exceeds_1p28s=sum(r.get("header_estimate_exceeds_1p28s") is True for r in ok),
                    unknown_avg_fps=sum(not r.get("avg_fps") for r in ok))
        result.append(item)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("/data/datasets/shuang"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pilot-run", type=Path)
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=20.)
    args = parser.parse_args()
    if not 1 <= args.workers <= 8 or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("Require 1..8 workers and positive finite timeout")
    args.ffprobe = shutil.which(args.ffprobe)
    if not args.ffprobe:
        parser.error("ffprobe not found")
    args.pilot_run = args.pilot_run or args.project / "work/face_pilot_expanded_20261215_111837"
    old = args.project / "work/segment_data_v1_20261126_132052"
    ds = args.data_root / "DeepSpeak-v2"
    files = [old / "parents.csv", old / "candidate_videos.csv", ds / "annotations-split-def.csv",
             ds / "annotations-real.csv", ds / "annotations-fake.csv"]
    rows = build_candidates(*(read_csv(path) for path in files))
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "candidates.csv", rows)
    contract = {"purpose": "candidate train/validation metadata audit; no model fitting or test adaptation",
                "official_test_and_DFD_selected": False, "candidate_count": len(rows),
                "candidate_sha256": digest(args.output / "candidates.csv"), "script_sha256": digest(__file__),
                "inputs": {str(p): digest(p) for p in files}, "workers": args.workers,
                "ffprobe": args.ffprobe, "timestamp_checks": list(PTS_CHECKS),
                "scope_note": "HDTF legacy roles and all DeepSpeak candidate real videos are not finalized fitting quotas.",
                "estimate_note": "31/avg_frame_rate is a header estimate, not local PTS or fixed-duration eligibility."}
    write_json(args.output / "contract.json", contract)
    print("CANDIDATE_VIDEOS: " + str(len(rows)), flush=True)
    results = []
    with (args.output / "progress.jsonl").open("w", encoding="utf-8") as progress:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {executor.submit(probe, row, args): row for row in rows}
            for future in as_completed(futures):
                result = future.result()
                results.append(result)
                progress.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
                progress.flush()
                if len(results) % 250 == 0:
                    print("PROGRESS: {}/{}".format(len(results), len(rows)), flush=True)
    results.sort(key=lambda r: r["relative_path"])
    write_csv(args.output / "headers.csv", results)
    timing = []
    pilot_path = args.pilot_run / "summary.json"
    pilot = json.loads(pilot_path.read_text(encoding="utf-8")) if pilot_path.is_file() else {}
    pilot_results = {r["relative_path"]: r for r in pilot.get("results", [])}
    allowed = {r["relative_path"] for r in rows if r["role"] == "validation"}
    for index, relative in enumerate(PTS_CHECKS):
        if relative not in allowed:
            timing.append({"relative_path": relative, "status": "not_in_validation_scope"})
            continue
        try:
            value = check_pts(relative, args, pilot_results)
        except Exception as error:
            value = {"relative_path": relative, "status": "error", "error": repr(error)}
        write_json(args.output / ("pts_check_{}.json".format(index)), value)
        timing.append({k: v for k, v in value.items() if k != "frames"})
    grouped = aggregate(results)
    summary = {"complete": True, "candidate_count": len(rows), "header_errors": sum(r["status"] != "ok" for r in results),
               "groups": grouped, "timestamp_checks": timing,
               "no_data_excluded_or_resampled": True, "no_detection_or_training": True}
    write_json(args.output / "summary.json", summary)
    for row in grouped:
        print("GROUP: " + json.dumps(row, ensure_ascii=False), flush=True)
    for row in timing:
        print("TIMING: " + json.dumps(row, ensure_ascii=False), flush=True)
    with zipfile.ZipFile(str(args.output / "review.zip"), "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(args.output.iterdir()):
            if path.suffix in (".csv", ".json"):
                archive.write(str(path), path.name)
    print("OUTPUT: " + str(args.output), flush=True)
    print("REVIEW_ARCHIVE: " + str(args.output / "review.zip"), flush=True)


if __name__ == "__main__":
    main()
