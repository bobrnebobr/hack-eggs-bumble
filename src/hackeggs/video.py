from __future__ import annotations

from pathlib import Path

import av
import numpy as np
from PIL import Image


def sample_video_frames(video_path: Path, num_frames: int) -> list[Image.Image]:
    """Sample RGB frames uniformly with PyAV."""
    if num_frames <= 0:
        raise ValueError("num_frames must be positive")

    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        total_frames = stream.frames

        if total_frames and total_frames > 0:
            indices = set(np.linspace(0, total_frames - 1, num_frames).round().astype(int).tolist())
            frames = []
            for frame_index, frame in enumerate(container.decode(stream)):
                if frame_index in indices:
                    frames.append(frame.to_image().convert("RGB"))
                if len(frames) >= len(indices):
                    break
            return pad_frames(frames, num_frames)

        decoded = [frame.to_image().convert("RGB") for frame in container.decode(stream)]
        if not decoded:
            raise ValueError(f"No decodable frames in {video_path}")
        indices = np.linspace(0, len(decoded) - 1, num_frames).round().astype(int).tolist()
        return [decoded[index] for index in indices]


def pad_frames(frames: list[Image.Image], target_count: int) -> list[Image.Image]:
    if not frames:
        raise ValueError("Cannot pad an empty frame list")
    while len(frames) < target_count:
        frames.append(frames[-1])
    return frames[:target_count]

