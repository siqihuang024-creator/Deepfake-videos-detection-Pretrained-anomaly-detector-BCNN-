"""Index variable-length videos without reducing time or inventing timestamps."""
import re
from collections import OrderedDict
from pathlib import PurePosixPath

import numpy as np


def frame_index(row):
    value = row.get("frame_index", "")
    if value not in ("", None):
        value = int(value)
        if value < -1:
            raise ValueError("frame_index must be nonnegative, or -1 for unknown")
        return value
    name = PurePosixPath(str(row.get("path", row["sample_id"])).replace("\\", "/")).name
    match = re.fullmatch(r"frame_(\d+)\.[^.]+", name)
    return int(match.group(1)) if match else -1


def sequence_layout(rows):
    groups = OrderedDict()
    for i, row in enumerate(rows):
        groups.setdefault(row["video_id"], []).append(i)
    order, offsets, videos, summaries = [], [0], [], []
    for key, indices in groups.items():
        numbered = [(frame_index(rows[i]), i) for i in indices]
        known = [number >= 0 for number, _ in numbered]
        if any(known) and not all(known):
            raise ValueError("Mixed known/unknown frame order inside a video: " + key)
        if all(known):
            if len({n for n, _ in numbered}) != len(numbered):
                raise ValueError("Duplicate frame_index inside a video: " + key)
            indices = [i for _, i in sorted(numbered)]
        labels = {rows[i]["label"] for i in indices}
        if len(labels) != 1:
            raise ValueError("Inconsistent video labels")
        start = len(order)
        order.extend(indices)
        videos.append(key)
        offsets.append(len(order))
        summaries.append({"video_id": key, "label": labels.pop(), "frames": len(indices),
                          "sequence_start": start, "sequence_end": len(order),
                          "frame_order": "source_frame_index" if all(known) else "manifest_order",
                          "temporal_reduction": "none"})
    timestamps = []
    for i in order:
        value = rows[i].get("timestamp_seconds", "")
        t = float(value) if value not in ("", None) else np.nan
        if not np.isnan(t) and (not np.isfinite(t) or t < 0):
            raise ValueError("Invalid source timestamp")
        timestamps.append(t)
    arrays = {"video_ids": np.asarray(videos, dtype=str), "offsets": np.asarray(offsets, dtype=np.int64),
              "row_indices": np.asarray(order, dtype=np.int64),
              "sample_ids": np.asarray([rows[i]["sample_id"] for i in order], dtype=str),
              "frame_indices": np.asarray([frame_index(rows[i]) for i in order], dtype=np.int64),
              "timestamps_seconds": np.asarray(timestamps, dtype=np.float64)}
    if rows and all("feature_index" in r for r in rows):
        arrays["feature_indices"] = np.asarray([int(rows[i]["feature_index"]) for i in order], dtype=np.int64)
    return arrays, summaries
