"""Read-only inventory: no decoding, model inference, manifest writing or mutation."""
import argparse
import csv
import json
import os
import time
from collections import Counter
from pathlib import Path


VIDEO_EXTENSIONS = {'.mp4', '.mov', '.mkv', '.avi', '.webm', '.m4v', '.mpeg', '.mpg'}
SKIP_DIRECTORIES = {'frames', 'faces', 'aligned', 'cropped_faces', 'cropped_mouths',
                    'face_cache', 'features', 'feature_cache', 'subset', '.git',
                    '__pycache__', '.cache'}
KEYWORDS = ('hdtf', 'talkinghead', 'deepspeak', 'dfd', 'polyglot', 'celeb')


def emit(kind, **values):
    print(json.dumps(dict(kind=kind, **values), ensure_ascii=False), flush=True)


def inventory(folder, seconds):
    started = time.monotonic()
    buckets, errors = Counter(), []
    skipped = 0
    partial = False
    try:
        children = sorted(p.name for p in folder.iterdir())[:12]
        for base, directories, files in os.walk(str(folder), followlinks=False,
                                                 onerror=lambda e: errors.append(str(e))):
            if time.monotonic() - started > seconds:
                partial = True
                break
            keep = [d for d in directories if d.lower() not in SKIP_DIRECTORIES
                    and not d.lower().startswith(('face_cache', 'feature_cache'))]
            skipped += len(directories) - len(keep)
            directories[:] = keep
            relative = Path(base).relative_to(folder)
            bucket = relative.parts[0] if relative.parts else '.'
            buckets[bucket] += sum(Path(name).suffix.lower() in VIDEO_EXTENSIONS
                                   for name in files)
    except OSError as error:
        children = []
        errors.append(str(error))
    emit('dataset_inventory', path=str(folder), first_children=children,
         video_files_observed=sum(buckets.values()),
         video_counts_by_top_folder=dict(sorted((k, v) for k, v in buckets.items() if v)),
         partial_or_errors=partial or bool(errors), elapsed_seconds=round(time.monotonic()-started, 2),
         pruned_cache_directories=skipped, follows_directory_symlinks=False,
         errors=errors[:5], note='Inventory only: counts are not unique/decoded/eligible videos.')


def inspect_deepspeak_tables(folder):
    for name in ('annotations-real.csv', 'annotations-fake.csv', 'annotations-split-def.csv'):
        path = folder / name
        if not path.is_file():
            emit('annotation_missing', path=str(path))
            continue
        try:
            with path.open(encoding='utf-8-sig', newline='') as stream:
                reader = csv.DictReader(stream)
                fields = reader.fieldnames or []
                selected = [k for k in ('split', 'kind', 'engine') if k in fields]
                counts = {key: Counter() for key in selected}
                rows = 0
                for row in reader:
                    rows += 1
                    for key in selected:
                        counts[key][row.get(key, '')] += 1
            emit('annotation_summary', path=str(path), fields=fields, rows=rows,
                 categories={key: dict(value) for key, value in counts.items()})
        except (OSError, UnicodeError, csv.Error) as error:
            emit('annotation_error', path=str(path), error=str(error))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('/data/datasets/shuang'))
    parser.add_argument('--seconds-per-dataset', type=float, default=90.)
    args = parser.parse_args()
    if args.seconds_per_dataset <= 0:
        parser.error('--seconds-per-dataset must be positive')
    if not args.root.is_dir():
        parser.error('Dataset root does not exist: ' + str(args.root))
    emit('scope', root=str(args.root), read_only=True, reads_video_content=False,
         test_inference=False, time_limit_per_dataset=args.seconds_per_dataset,
         note='Known cache folders and nested directory symlinks are skipped; partial counts are flagged.')
    candidates = sorted(p for p in args.root.iterdir()
                        if p.is_dir() and any(k in p.name.lower() for k in KEYWORDS))
    if not candidates:
        emit('no_matching_datasets', root=str(args.root),
             directory_names=sorted(p.name for p in args.root.iterdir() if p.is_dir()))
    for folder in candidates:
        inventory(folder, args.seconds_per_dataset)
        if 'deepspeak' in folder.name.lower():
            inspect_deepspeak_tables(folder)


if __name__ == '__main__':
    main()
