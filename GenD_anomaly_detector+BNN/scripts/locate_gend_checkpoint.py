"""Read-only lookup of the previously locked GenD selection, no torch/CUDA calls."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

EXPECTED = "29104894f4c0b433a34c3bfaf8b1d909eac6f69092f85aa1961f0c8ae6ae5570"
SKIP = {".git", ".cache", "__pycache__", "faces", "frames", "face_cache", "features", "feature_cache", "raw", "datasets"}


def sha256(path):
    value=hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""):
            value.update(chunk)
    return value.hexdigest()


def locate(project, expected=EXPECTED, max_directories=50000):
    root=Path(project)/"work"
    if not root.is_dir():
        raise FileNotFoundError("Missing legacy work directory: "+str(root))
    records,errors,visited,definitions=[],[],0,0
    digests={}
    def onerror(error):
        errors.append(str(error))
    for base,dirs,files in os.walk(str(root),followlinks=False,onerror=onerror):
        visited+=1
        if visited>max_directories:
            raise RuntimeError("Directory limit reached; search is incomplete")
        dirs[:]=sorted(d for d in dirs if d not in SKIP and not d.startswith(".venv"))
        if "ablation_selection.json" not in files:
            continue
        definitions+=1
        selection=Path(base)/"ablation_selection.json"
        try:
            data=json.loads(selection.read_text(encoding="utf-8-sig"))
            if data.get("ablation_run")!="ln_b128_s42" or data.get("checkpoint_sha256")!=expected:
                continue
            if not data.get("checkpoint"):
                raise ValueError("Selection lacks checkpoint path")
            checkpoint=Path(data["checkpoint"])
            row=dict(selection=str(selection),checkpoint=str(checkpoint),declared_sha256=expected)
            if not checkpoint.is_absolute():
                row["status"]="relative_record_path_needs_resolution"
            elif not checkpoint.is_file():
                row["status"]="recorded_checkpoint_missing"
            else:
                key=str(checkpoint.resolve())
                if key not in digests:
                    digests[key]=sha256(checkpoint)
                row.update(actual_sha256=digests[key],status="verified" if digests[key]==expected else "hash_mismatch")
            records.append(row)
        except Exception as error:
            errors.append(str(selection)+": "+type(error).__name__+": "+str(error)[:200])
    return dict(search_complete=not errors,selection_files=definitions,matches=records,errors=errors,
                verified=any(r["status"]=="verified" for r in records))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project",type=Path,required=True)
    args=parser.parse_args()
    report=locate(args.project)
    report["python"]=sys.executable
    report["modules_available"]={name:importlib.util.find_spec(name) is not None for name in ("torch","pyro","timm")}
    report["no_inference_or_training"]=True
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
    raise SystemExit(0 if report["verified"] and report["search_complete"] else 1)


if __name__=="__main__":
    main()
