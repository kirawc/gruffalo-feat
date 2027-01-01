import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

# make sure it's run in an env with opencv-contrib-python installed
# (cv2.saliency lives in opencv-contrib, not base opencv-python —
# `pip install opencv-contrib-python` into denv if you get an
# AttributeError on cv2.saliency below)
req_env = "denv"
curr_env = os.environ.get("CONDA_DEFAULT_ENV")

if curr_env != req_env:
    raise EnvironmentError(
        f"Current conda environment is '{curr_env}', "
        f"but '{req_env}' is required. "
    )

#
box_dir = Path(
    "/Users/Kira/Library/CloudStorage/Box-Box/Kira_shared/projects/gruffalo_timefc"
)

VIDEO_PATH = box_dir / "gruffalo.mp4"

OUTPUT_DIR = box_dir / "feats"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


def extract_saliency_features(
    video_path,
    sample_rate=5.0,
):
    """
    Compute per-frame visual saliency (spectral residual method,
    Hou & Zhang 2007) at `sample_rate` Hz, then split the saliency
    map into left/right visual field halves.

    This gives a lateralized salience signal — useful for tying
    stimulus-driven attentional pull to your RH vs LH stroke
    comparisons (e.g. right-hemisphere patients showing reduced
    orienting toward left-field salient events).

    Returns a DataFrame with:
        frame, time_sec,
        salience_left, salience_right,
        salience_asymmetry (right - left; positive = rightward pull),
        salience_total (mean over the whole frame)
    """

    video_path = Path(video_path)

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise IOError(
            f"Could not open video: {video_path}"
        )

    fps = cap.get(cv2.CAP_PROP_FPS)
    n_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    frame_step = max(
        1,
        round(fps / sample_rate)
    )

    print(f"Video FPS: {fps}")
    print(f"Total frames: {n_frames:,}")
    print(f"Saliency sampling rate: {sample_rate} Hz")
    print(f"Analyzing every {frame_step} frames")

    saliency_model = (
        cv2.saliency.StaticSaliencySpectralResidual_create()
    )

    rows = []
    sample_count = 0

    for frame_idx in range(n_frames):

        success, frame = cap.read()

        if not success:
            print(f"Could not read frame {frame_idx}")
            break

        if frame_idx % frame_step != 0:
            continue

        if sample_count % 200 == 0:
            print(
                f"Processing sample {sample_count:,} "
                f"— frame {frame_idx:,} / {n_frames:,}"
            )

        time_sec = frame_idx / fps

        success_sal, sal_map = (
            saliency_model.computeSaliency(frame)
        )

        if not success_sal:
            print(f"Saliency computation failed at frame {frame_idx}")
            sample_count += 1
            continue

        sal_map = sal_map.astype(np.float64)

        width = sal_map.shape[1]
        half = width // 2

        left_map = sal_map[:, :half]
        right_map = sal_map[:, half:]

        salience_left = np.mean(left_map)
        salience_right = np.mean(right_map)
        salience_total = np.mean(sal_map)
        salience_asymmetry = salience_right - salience_left

        rows.append({
            "frame": frame_idx,
            "time_sec": time_sec,
            "salience_left": salience_left,
            "salience_right": salience_right,
            "salience_asymmetry": salience_asymmetry,
            "salience_total": salience_total,
        })

        sample_count += 1

    cap.release()

    print(f"\nFinished processing {len(rows):,} samples.")

    return pd.DataFrame(rows)


if __name__ == "__main__":

    print("\nExtracting saliency features...")

    saliency_features = extract_saliency_features(
        VIDEO_PATH,
        sample_rate=5.0,
    )

    output_path = OUTPUT_DIR / "saliency_feat.csv"

    saliency_features.to_csv(
        output_path,
        index=False,
    )

    print(
        f"\nSaved {len(saliency_features):,} saliency samples to:"
    )
    print(output_path)
