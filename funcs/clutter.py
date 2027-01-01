import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from visual_clutter import Vlc


def calc_clutter(
    video_path,
    sample_rate=1.0,
    max_samples=None
):

    video_path = Path(video_path)

    cap = cv2.VideoCapture(
        str(video_path)
    )

    if not cap.isOpened():
        raise IOError(
            f"Could not open video: {video_path}"
        )

    fps = cap.get(
        cv2.CAP_PROP_FPS
    )

    n_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    print(
        f"Video FPS: {fps}"
    )

    print(
        f"Total frames: {n_frames:,}"
    )

    frame_step = max(
        1,
        round(fps / sample_rate)
    )

    print(
        f"Clutter sampling rate: "
        f"{sample_rate} Hz"
    )

    print(
        f"Analyzing every "
        f"{frame_step} frames"
    )

    rows = []

    sample_count = 0

    for frame_idx in range(n_frames):

        success, frame = cap.read()

        if not success:

            print(
                f"Could not read frame "
                f"{frame_idx}"
            )

            break

        if frame_idx % frame_step != 0:
            continue

        # Stop after max_samples if specified
        if (
            max_samples is not None
            and sample_count >= max_samples
        ):
            break

        print(
            f"Processing sample "
            f"{sample_count + 1:,}"
            f"{' / ' + str(max_samples) if max_samples else ''}"
            f" — frame {frame_idx:,} / {n_frames:,}"
        )

        frame_rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        time_sec = (
            frame_idx / fps
        )

        try:

            clt = Vlc(
                frame_rgb,
                numlevels=3,
                contrast_filt_sigma=1,
                contrast_pool_sigma=3,
                color_pool_sigma=3
            )

            # Feature Congestion
            fc = clt.getClutter_FC(
                p=1,
                pix=1
            )

            # Subband Entropy
            se = clt.getClutter_SE(
                wlevels=3,
                wght_chrom=0.0625
            )

        except Exception as e:

            print(
                f"Clutter calculation failed "
                f"at frame {frame_idx}: {e}"
            )

            fc = np.nan
            se = np.nan

        rows.append({
            "frame": frame_idx,
            "time_sec": time_sec,
            "feature_congestion": fc,
            "subband_entropy": se,
        })

        sample_count += 1

    cap.release()

    print(
        f"\nFinished processing "
        f"{len(rows):,} samples."
    )

    return pd.DataFrame(rows)


if __name__ == "__main__":

    # needs the Python 3.10 environment with the visual-clutter package
    req_env = "clutter_env"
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

    print("\nExtracting clutter...")

    clutter_features = calc_clutter(
        VIDEO_PATH,
        sample_rate=1.0,
        max_samples=None,
    )

    output_path = (
        OUTPUT_DIR / "clutter_feat.csv"
    )

    clutter_features.to_csv(
        output_path,
        index=False
    )

    print(
        f"\nSaved {len(clutter_features):,} "
        f"clutter samples to:"
    )

    print(
        output_path
    )
