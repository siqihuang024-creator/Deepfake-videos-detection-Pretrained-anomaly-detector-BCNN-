"""Frozen GenD feature preflight on the already reviewed expanded face pilot.

No BNN updates, resampling, replacement videos, new face detection or test access.
"""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from leyva_bnn.data import read_manifest, sha256
from leyva_bnn.workflows import extract, new_directory, write_json, write_rows

CHECKPOINT_SHA="29104894f4c0b433a34c3bfaf8b1d909eac6f69092f85aa1961f0c8ae6ae5570"
SUMMARY_SHA="62542a8615eb557a28e6995e5b48fc7dce1775bb43095ec46de793259c1aa12a"
CONTRACT_SHA="67a0f09f769c2fa5781f8588fac10fbd3d382edb25d17e9184b8cfc7f7e142ec"


def within(root,relative):
    value=Path(relative)
    if value.is_absolute() or ".." in value.parts:
        raise ValueError("Expected a safe pilot-relative path")
    target=(root/value).resolve()
    try:
        target.relative_to(root.resolve())
    except ValueError:
        raise ValueError("Pilot input escapes its recorded directory")
    return target


def build_manifest(summary,expected,pilot,verify_files=True):
    """All preselected videos stay in ledger; only recorded complete windows yield frames."""
    if summary.get("complete") is not True:
        raise ValueError("Face diagnostic has not completed")
    canonical={r["relative_path"]:r for r in expected}
    results=summary.get("results",[])
    if (len(canonical)!=len(expected) or len(results)!=len(expected)
            or {r["relative_path"] for r in results}!=set(canonical)):
        raise ValueError("Pilot result membership differs from preselected videos")
    rows,ledger,used_dirs=[],[],set()
    for result in results:
        expected_row=canonical[result["relative_path"]]
        if any(result.get(key)!=value for key,value in expected_row.items()):
            raise ValueError("Recorded role/identity/source metadata differs from selection")
        dataset,role,label=(result[k] for k in ("dataset","role","label"))
        if dataset=="HDTF" and role=="legacy_train_candidate_diagnostic_only" and label=="real":
            split,source="train","HDTF:"+result["source_family"]
        elif dataset=="DeepSpeak-v2" and role=="training_candidate" and label=="real":
            split,source="train","DeepSpeak:identity:"+result["identity"]
        elif dataset=="DeepSpeak-v2" and role=="validation" and label in ("real","fake"):
            split="validation"
            source=("DeepSpeak:identity:"+result["identity"] if label=="real" else
                    "DeepSpeak:pair:"+result["identity_source"]+":"+result["identity_target"])
        else:
            raise ValueError("Unexpected pilot dataset/role; no official test input allowed")
        record=dict(expected_row,split=split,status=result["status"],error=result.get("error"),frames=0)
        selected=result.get("selected",[])
        if result["status"]!="diagnostic_window_written":
            if selected:
                raise ValueError("Failed window unexpectedly has selected frames")
            ledger.append(record)
            continue
        if len(selected)!=32:
            raise ValueError("Exactly 32 recorded original frames required")
        numbers=[r["decoded_frame_index"] for r in selected]
        times=[r["time_seconds"] for r in selected]
        if (any(type(n) is not int or n<0 for n in numbers)
                or any(b!=a+1 for a,b in zip(numbers,numbers[1:]))
                or numbers!=result.get("frame_indices")):
            raise ValueError("Original frame continuity is not preserved")
        if (any(t is None or not math.isfinite(t) or t<0 for t in times)
                or any(b<=a for a,b in zip(times,times[1:]))):
            raise ValueError("Original PTS must be finite and increasing")
        directory=within(pilot,result["output_subdirectory"])
        if directory in used_dirs:
            raise ValueError("Duplicate crop directory")
        used_dirs.add(directory)
        for item,number,time in zip(selected,numbers,times):
            name="frame_{:06d}.png".format(number)
            if item.get("crop_file")!=name:
                raise ValueError("Crop name does not match original frame index")
            image=within(pilot,Path(result["output_subdirectory"])/name)
            digest="not_checked_in_test"
            if verify_files:
                from PIL import Image
                if not image.is_file():
                    raise FileNotFoundError(str(image))
                with Image.open(str(image)) as picture:
                    if picture.size!=(224,224):
                        raise ValueError("Unexpected aligned crop size")
                    picture.verify()
                digest=sha256(image)
            row=dict(sample_id=result["relative_path"]+"::"+str(number),video_id=result["relative_path"],
                     source_id=source,split=split,label=label,dataset=dataset,engine=result.get("engine",""),
                     kind=result.get("kind",""),path=str(image),crop_sha256=digest,
                     frame_index=number,timestamp_seconds=time,
                     track_id="diagnostic_single_face_run",
                     track_status="not_identity_certified",scope="pilot_only_not_formal_manifest")
            rows.append(row)
        record["frames"]=32
        ledger.append(record)
    if not rows or not any(r["split"]=="train" for r in rows) or not any(r["split"]=="validation" and r["label"]=="real" for r in rows):
        raise ValueError("Need genuine pilot train and genuine validation windows")
    return rows,ledger


def stats(values,rows):
    import numpy as np
    if values.shape!=(len(rows),1024) or not np.isfinite(values).all():
        raise ValueError("Feature cache is not finite Nx1024")
    groups=defaultdict(list)
    for i,r in enumerate(rows):
        groups[(r["dataset"],r["split"],r["label"],r.get("engine", ""))].append(i)
    report=[]
    for key,indices in sorted(groups.items()):
        block=np.asarray(values[indices],dtype=np.float64)
        norms=np.linalg.norm(block,axis=1)
        record=dict(zip(("dataset","split","label","engine"),key))
        record.update(frames=len(indices),videos=len({rows[i]["video_id"] for i in indices}),all_finite=True,
                      norm_min=float(norms.min()),norm_p05=float(np.percentile(norms,5)),
                      norm_median=float(np.median(norms)),norm_p95=float(np.percentile(norms,95)),norm_max=float(norms.max()),
                      component_rms=float(np.sqrt(np.mean(block**2))),component_mean=float(block.mean()),
                      component_max_abs=float(np.abs(block).max()),zero_norm_frames=int((norms==0).sum()))
        report.append(record)
    return report


def verify_payload():
    path=ROOT/"payload_manifest.json"
    if not path.is_file():
        return {"source":"local checkout", "script_sha256":sha256(__file__)}
    data=json.loads(path.read_text(encoding="utf-8"))
    for name,digest in data["files_sha256"].items():
        if sha256(within(ROOT,name))!=digest:
            raise ValueError("Code bundle hash mismatch: "+name)
    return {"payload_manifest_sha256":sha256(path),"files":len(data["files_sha256"])}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project",type=Path,required=True,help="Legacy project used for metadata only")
    parser.add_argument("--data-root",type=Path,default=Path("/data/datasets/shuang"))
    parser.add_argument("--pilot-run",type=Path)
    parser.add_argument("--checkpoint",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    parser.add_argument("--batch-size",type=int,default=16)
    args=parser.parse_args()
    if args.batch_size<1:
        parser.error("Positive batch size required")
    import numpy as np
    import torch
    import timm
    import PIL
    if args.device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable inside allocation")
    pilot=args.pilot_run or args.project/"work/face_pilot_expanded_20261215_111837"
    if sha256(pilot/"summary.json")!=SUMMARY_SHA or sha256(pilot/"contract.json")!=CONTRACT_SHA:
        raise ValueError("Pilot differs from the previously reviewed expanded run")
    if sha256(args.checkpoint)!=CHECKPOINT_SHA:
        raise ValueError("GenD checkpoint differs from the locked selection")
    from scripts.pilot_consecutive_faces import sample_videos
    expected=sample_videos(args.project,args.data_root,"expanded")
    summary=json.loads((pilot/"summary.json").read_text(encoding="utf-8"))
    rows,ledger=build_manifest(summary,expected,pilot)
    payload=verify_payload()
    out=new_directory(args.out)
    write_rows(out/"pilot_manifest.csv",rows)
    read_manifest(out/"pilot_manifest.csv")
    write_json(out/"video_ledger.json",ledger)
    coverage=dict(attempted=len(ledger),windows=len({r["video_id"] for r in rows}),frames=len(rows),
                  failures=[r for r in ledger if r["frames"]==0],
                  frame_roles=dict(Counter(r["split"]+":"+r["label"] for r in rows)))
    registration=dict(purpose="frozen GenD real-feature preflight only; not training or formal evaluation",
                      checkpoint_sha256=CHECKPOINT_SHA,pilot_summary_sha256=SUMMARY_SHA,pilot_contract_sha256=CONTRACT_SHA,
                      script_sha256=sha256(__file__),payload=payload,coverage=coverage,
                      source_manifest_sha256=sha256(out/"pilot_manifest.csv"),
                      normalization="none",precision="float32 without autocast",device=args.device,
                      gpu=torch.cuda.get_device_name(0) if args.device=="cuda" else None,
                      torch_cuda_build=torch.version.cuda,bnn_updates=0,final_test_read=False,
                      runtime=dict(python=sys.version,timm=timm.__version__,pillow=PIL.__version__,
                                   torch=str(torch.__version__),numpy=str(np.__version__)),
                      allow_tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
                      sampler_note="Reuse reviewed prefix windows; not proof of full-video/multiface tracking")
    write_json(out/"registration.json",registration)
    print("PILOT_COVERAGE: "+json.dumps(coverage),flush=True)
    info=extract(out/"pilot_manifest.csv",args.checkpoint,out/"features",batch_size=args.batch_size,
                 device=args.device,normalization="none",expected_sha256=CHECKPOINT_SHA,progress=True)
    cached=read_manifest(out/"features/manifest.csv")
    groups=stats(np.load(str(out/"features/features.npy"),mmap_mode="r",allow_pickle=False),cached)
    write_json(out/"feature_stats.json",groups)
    completion=dict(complete=True,coverage=coverage,groups=groups,cache_metadata=info,
                    bnn_updates=0,final_test_read=False,source_only_code_payload=payload)
    write_json(out/"completion.json",completion)
    for row in groups:
        print("FEATURE_STATS: "+json.dumps(row),flush=True)
    print("OUTPUT: "+str(out),flush=True)


if __name__=="__main__":
    main()
