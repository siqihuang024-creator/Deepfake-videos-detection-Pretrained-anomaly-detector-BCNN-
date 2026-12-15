"""Identical, ordered, fixed-length clips for mean/CNN/TCN comparisons."""
import json
import math
from collections import OrderedDict

import numpy as np
import torch
from torch.utils.data import Dataset

from .temporal import frame_index


class VideoObservations(Dataset):
    def __init__(self, rows, config, features, require_targets=True):
        if features is None:
            raise ValueError("Video experiments require provenance-checked per-frame GenD features")
        self.features, self.config = features, config
        self.clips = []
        groups = OrderedDict()
        for row in rows:
            groups.setdefault(row["video_id"], []).append(row)
        short, dropped, used = [], 0, 0
        for video, members in groups.items():
            if config.clip_policy == "single_window" and len(members) != config.sequence_length:
                raise ValueError("single_window requires exactly sequence_length frames per video; select/register a window first: " + video)
            for name in ("source_id", "label", "split", "track_id", "dataset", "method", "engine",
                         "manipulation", "condition", "condition_value"):
                if len({r.get(name, "") for r in members}) != 1:
                    raise ValueError("Inconsistent video/face-track metadata: " + video)
            numbers = [frame_index(r) for r in members]
            times = [r.get("timestamp_seconds", "") for r in members]
            known_times = all(t not in ("", None) for t in times)
            if all(n >= 0 for n in numbers):
                members = sorted(members, key=frame_index)
                positions = np.asarray([frame_index(r) for r in members], dtype=np.float64)
            elif known_times:
                members = sorted(members, key=lambda r: float(r["timestamp_seconds"]))
                positions = np.asarray([float(r["timestamp_seconds"]) for r in members])
            else:
                raise ValueError("Video needs explicit frame indices or timestamps; manifest order is insufficient: " + video)
            if not np.isfinite(positions).all() or np.any(positions < 0) or np.any(np.diff(positions) <= 0):
                raise ValueError("Duplicate/nonfinite/nonmonotonic frame positions: " + video)
            if any(t not in ("", None) for t in times) and not known_times:
                raise ValueError("Mixed known/unknown timestamps: " + video)
            if known_times:
                timeline = np.asarray([float(r["timestamp_seconds"]) for r in members])
                if not np.isfinite(timeline).all() or np.any(timeline < 0) or np.any(np.diff(timeline) <= 0):
                    raise ValueError("Timestamps disagree with frame order: " + video)
            if len(members) < config.sequence_length:
                short.append(video)
            remainder = len(members) % config.sequence_length
            dropped += remainder
            for start in range(0, len(members) - config.sequence_length + 1, config.sequence_length):
                selected = members[start:start + config.sequence_length]
                # Native consecutive frames may have unequal PTS intervals.
                spacing = np.diff(positions[start:start + config.sequence_length])
                if config.frame_sampling == "consecutive" and (not all(n >= 0 for n in numbers) or not np.all(spacing == 1)):
                    raise ValueError("Consecutive sampling requires original frame indices with step 1: " + video)
                if config.frame_sampling == "uniform" and not np.allclose(spacing, spacing[0], rtol=0.02, atol=1.01):
                    raise ValueError("Irregular uniform frame-index spacing inside clip: " + video)
                if known_times:
                    spacing_t = np.diff(timeline[start:start + config.sequence_length])
                indices = [int(r["feature_index"]) for r in selected]
                if min(indices) < 0 or max(indices) >= len(features) or len(set(indices)) != len(indices):
                    raise ValueError("Invalid/duplicate per-frame feature indices")
                value = config.target_value
                if require_targets:
                    targets = ([config.target_value] if config.target_mode == "constant"
                               else [r.get("target") for r in selected])
                    if any(v in (None, "") or not math.isfinite(float(v)) for v in targets):
                        raise ValueError("Explicit finite clip target y_n is required")
                    if len({float(v) for v in targets}) != 1:
                        raise ValueError("One clip output requires a consistent scalar target across its frames")
                    value = float(targets[0])
                record = {"sample_id": video + "::clip_{:06d}".format(start), "video_id": video,
                          "source_id": selected[0]["source_id"], "split": selected[0]["split"],
                          "label": selected[0]["label"], "score_unit": "clip", "frames": len(selected),
                          "first_frame_index": frame_index(selected[0]), "last_frame_index": frame_index(selected[-1]),
                          "sample_period_seconds": float(np.median(spacing_t)) if known_times else "",
                          "first_to_last_seconds": float(timeline[start+config.sequence_length-1]-timeline[start]) if known_times else "",
                          "frame_sampling": config.frame_sampling,
                          "frame_sample_ids": json.dumps([r["sample_id"] for r in selected]),
                          "feature_indices": json.dumps(indices)}
                for key in ("dataset", "method", "engine", "manipulation", "condition", "condition_value"):
                    if key in selected[0]:
                        record[key] = selected[0][key]
                self.clips.append((record, indices, value if require_targets else 0.0))
                used += len(selected)
        self.coverage = {"input_videos": len(groups), "included_videos": len({c[0]["video_id"] for c in self.clips}),
                         "input_frames": len(rows), "used_frames": used, "dropped_frames": dropped,
                         "short_video_ids": short, "clips": len(self.clips),
                         "window_policy": ("one externally selected complete window per video; never pad"
                                           if config.clip_policy == "single_window" else
                                           "legacy nonoverlapping fixed-length clips; discard short tails, never pad"),
                         "physical_time": "source timestamps when provided; no FPS inferred from frame indices"}
        if not self.clips:
            raise ValueError("No complete clips; inspect sequence_length and available frames")

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, index):
        _, indices, target = self.clips[index]
        x = torch.from_numpy(np.asarray(self.features[indices], dtype=np.float32).copy())
        if tuple(x.shape) != (self.config.sequence_length, self.config.input_dim) or not torch.isfinite(x).all():
            raise ValueError("Invalid clip features")
        return x, torch.tensor(float(target), dtype=torch.float32), index

    def records(self):
        return [dict(c[0]) for c in self.clips]
