"""Build a small source-only transfer bundle; never include faces, caches or weights."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

ROOT=Path(__file__).resolve().parents[1]


def build(out):
    out=Path(out)
    if out.exists():
        raise FileExistsError("Use a new bundle filename")
    names=[p.relative_to(ROOT).as_posix() for p in (ROOT/"leyva_bnn").glob("*.py")]
    names += [p.relative_to(ROOT).as_posix() for p in (ROOT/"configs").glob("*.json")]
    names += ["run.py", "scripts/__init__.py","scripts/setup_pilot_env.py","scripts/real_feature_pilot.py",
              "scripts/diagnose_feature_geometry.py",
              "scripts/derive_l2_cache.py", "scripts/run_l2_diagnostic.py", "scripts/diagnose_input_adapters.py",
              "scripts/pilot_consecutive_faces.py","requirements.txt",
              "third_party/GenD/LICENSE","third_party/GenD/src/encoders/perception_encoder.py"]
    files={name:(ROOT/name).read_bytes() for name in sorted(set(names))}
    manifest=dict(purpose="source-only GenD/BNN commands; execution requires an explicit command; no third-party example data",
                  files_sha256={name:hashlib.sha256(data).hexdigest() for name,data in files.items()})
    out.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(str(out),"w",compression=zipfile.ZIP_DEFLATED) as archive:
        for name,data in files.items():
            archive.writestr(name,data)
        archive.writestr("payload_manifest.json",json.dumps(manifest,indent=2))
    return dict(bundle=str(out.resolve()),sha256=hashlib.sha256(out.read_bytes()).hexdigest(),
                source_files=len(files),bytes=out.stat().st_size)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    print(json.dumps(build(parser.parse_args().out),indent=2))
