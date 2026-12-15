"""Read-only inventory of the exact paper and all supplied author Python files."""
import argparse
import hashlib
import json
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--author-root", type=Path, required=True)
    parser.add_argument("--paper", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    records = []
    candidates = sorted(args.author_root.rglob("*.py")) + sorted(args.author_root.glob("*.sh"))
    for path in candidates:
        if any(part in (".git", "__pycache__", ".ipynb_checkpoints") for part in path.parts):
            continue
        lines = path.read_text(encoding="utf-8-sig").splitlines()
        keys = ("def model(", "def guide(", "class BCNN", "SVI(", "obs=", "obs =",
                "svi.step", "ExponentialLR", "torch.prod", "torch.mean", "Model = BCNN")
        records.append({"file": path.relative_to(args.author_root).as_posix(), "sha256": digest(path),
                        "bytes": path.stat().st_size,
                        "relevant_lines": [{"line": i, "text": line.strip(),
                                            "commented": line.lstrip().startswith("#")}
                                           for i, line in enumerate(lines, 1) if any(k in line for k in keys)]})
    result = {"paper": {"filename": args.paper.name, "sha256": digest(args.paper)},
              "author_files": records,
              "note": "Inventory records active/commented text, not proof that the supplied version produced published results"}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
