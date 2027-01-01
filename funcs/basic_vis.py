import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def extract_video_features(
    video_path,
    start_secs=0.0,
):
    """
    Basic per-frame visual features: luminance and motion energy.

    start_secs shifts time_sec the same way extract_audio_rms does
    in basic_aud.py, so video and audio (and clutter) all land on
    the same clock before being aligned to TR.
    """

    video_path = Path(video_path)

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise IOError(
            f"Could not open video: {video_path}"
        )

    # Get video information
    fps = cap.get(cv2.CAP_PROP_FPS)
    n_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    print(f"Video FPS: {fps}")
    print(f"Total frames: {n_frames:,}")

    rows = []

    prev_gray = None

    for frame_idx in range(n_frames):

        # Progress message
        if frame_idx % 1000 == 0:
            print(
                f"Processing frame "
                f"{frame_idx:,} / {n_frames:,}"
            )

        success, frame = cap.read()

        if not success:
            print(
                f"Could not read frame "
                f"{frame_idx}"
            )
            break

        # Convert frame to RGB (this is bc of how opencv reads images)
        frame_rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        # Convert from frame to seconds, then shift onto the shared clock
        time_sec = (frame_idx / fps) - start_secs

        # Luminance
        gray = cv2.cvtColor(
            frame_rgb,
            cv2.COLOR_RGB2GRAY
        )

        gray = (
            gray.astype(np.float64) / 255.0
        )

        luminance = np.mean(gray)

        # Get motion energy (mean absolute difference between frames)
        if prev_gray is None:

            motion_energy = 0.0

        else:

            motion_energy = np.mean(
                np.abs(
                    gray - prev_gray
                )
            )

        prev_gray = gray

        # Save
        rows.append({
            "frame": frame_idx,
            "time_sec": time_sec,
            "luminance": luminance,
            "motion_energy": motion_energy,
        })

    cap.release()

    print(
        f"Finished processing "
        f"{len(rows):,} frames."
    )

    return pd.DataFrame(rows)


if __name__ == "__main__":

    # make sure it's run in the Python 3.10 environment (denv)
    req_env = "denv"
    curr_env = os.environ.get("CONDA_DEFAULT_ENV")

    if curr_env != req_env:
        raise EnvironmentError(
            f"Current conda environment is '{curr_env}', "
            f"but '{req_env}' is required. "
        )

    box_dir = Path(
        "/Users/Kira/Library/CloudStorage/Box-Box/Kira_shared/projects/gruffalo_timefc"
    )

    VIDEO_PATH = box_dir / "gruffalo.mp4"

    OUTPUT_DIR = box_dir / "feats"

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    START_SECS = 30

    print("\nExtracting basic visual...")

    video_features = extract_video_features(
        VIDEO_PATH,
        start_secs=START_SECS,
    )

    video_features.to_csv(
        OUTPUT_DIR / "basic_vis_feat.csv",
        index=False,
    )

    print(
        f"Saved {len(video_features):,} "
        "video frames."
    )
