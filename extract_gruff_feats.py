from pathlib import Path

import numpy as np
import pandas as pd

from funcs.basic_vis import extract_video_features
from funcs.basic_aud import extract_audio_rms
from funcs.align_to_tr import align_to_tr

# NOTE: clutter extraction is intentionally NOT imported/run here.
# calc_clutter() needs the visual_clutter package, which lives in
# clutter_env — a different conda env than this script needs (denv,
# for cv2 + librosa). Run funcs/clutter.py once, standalone, in
# clutter_env to produce clutter_feat.csv; this script will pick it
# up automatically if it's already there, and skip it (with a
# warning) if not. That avoids needing one env with every package
# installed together.

box_dir = Path(
    "/Users/Kira/Library/CloudStorage/Box-Box/Kira_shared/projects/gruffalo_timefc"
)

VIDEO_PATH = box_dir / "gruffalo.mp4"

OUTPUT_DIR = box_dir / "feats"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# fMRI parameters
TR = 2.0
N_TR = 1096
START_SECS = 30


# TIME GRID
t_tr = (
    np.arange(N_TR) * TR
)


# VISUAL FEATURES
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


# AUDIO FEATURES
print("\nExtracting basic audio...")

audio_features = extract_audio_rms(
    VIDEO_PATH,
    OUTPUT_DIR,
    window_sec=0.05,
    start_secs=START_SECS,
)

audio_features.to_csv(
    OUTPUT_DIR / "basic_aud_feat.csv",
    index=False,
)


# ALIGN TO TR
video_tr = align_to_tr(
    video_features[
        [
            "time_sec",
            "luminance",
            "motion_energy",
        ]
    ],
    t_tr=t_tr,
)

audio_tr = align_to_tr(
    audio_features,
    t_tr=t_tr,
    feature_cols=["audio_rms"],
)

features_tr = video_tr.merge(
    audio_tr,
    on=["TR", "time_sec"],
    how="left",
)


# CLUTTER FEATURES 
clutter_path = OUTPUT_DIR / "clutter_feat.csv"

if clutter_path.exists():

    print(
        f"\nFound clutter features at:\n{clutter_path}"
    )

    clutter_features = pd.read_csv(
        clutter_path
    )

    # clutter.py doesn't apply START_SECS itself (it's run
    # separately, in a different env), so shift it here to match
    # the rest of the features
    clutter_features["time_sec"] = (
        clutter_features["time_sec"] - START_SECS
    )

    clutter_cols = [
        "feature_congestion",
        "subband_entropy",
    ]

    clutter_tr = align_to_tr(
        clutter_features[["time_sec"] + clutter_cols],
        t_tr=t_tr,
        feature_cols=clutter_cols,
    )

    features_tr = features_tr.merge(
        clutter_tr,
        on=["TR", "time_sec"],
        how="left",
    )

else:

    print(
        f"\nNo clutter features found at:\n{clutter_path}\n"
    )


# Save
output_file = (
    OUTPUT_DIR / "features_TR.csv"
)

features_tr.to_csv(
    output_file,
    index=False,
)

print(
    f"\nSaved:\n"
    f"{output_file}"
)

print("\nColumns:")
print(features_tr.columns.tolist())

print("\nFirst rows:")
print(features_tr.head())
