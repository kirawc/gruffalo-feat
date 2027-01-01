import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import open_clip
from PIL import Image

# make sure it's run in an env with torch + open_clip_torch installed
# (recommend a GPU if you have one — CPU works but is slow over a
# full movie). This is likely its own env, separate from denv.
req_env = "semantic_env"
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

MODEL_NAME = "ViT-B-32"
PRETRAINED = "openai"


def extract_semantic_features(
    video_path,
    sample_rate=1.0,
    model_name=MODEL_NAME,
    pretrained=PRETRAINED,
):
    """
    Sample frames at `sample_rate` Hz and encode each with a CLIP
    vision encoder.

    Returns a DataFrame with:
        frame, time_sec,
        semantic_change   (cosine distance from the previous sampled frame),
        semantic_novelty  (cosine distance from the running-mean embedding),
        emb_0 ... emb_{D-1} (raw L2-normalized embedding)

    The emb_* columns are the main payload for IS-RSA (build your
    scene-content RDM directly from these). semantic_change /
    semantic_novelty are scalar summaries for quick visualization
    alongside luminance / motion_energy / hist_diff.

    NOTE ON align_to_tr: that function does linear interpolation
    per column (np.interp), which is fine for scalar signals like
    semantic_change, but doesn't really make sense applied
    column-by-column to a 512-d embedding (interpolating between
    two CLIP vectors doesn't stay on the embedding manifold).
    For RSA purposes, prefer nearest-frame assignment of emb_*
    columns to each TR rather than routing them through
    align_to_tr's interpolation.
    """

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    print(f"Loading {model_name} ({pretrained})...")

    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name,
        pretrained=pretrained,
    )
    model = model.to(device).eval()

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
    print(f"Semantic sampling rate: {sample_rate} Hz")
    print(f"Analyzing every {frame_step} frames")

    rows = []
    prev_emb = None
    running_mean = None
    n_seen = 0

    with torch.no_grad():

        for frame_idx in range(n_frames):

            success, frame = cap.read()

            if not success:
                print(f"Could not read frame {frame_idx}")
                break

            if frame_idx % frame_step != 0:
                continue

            if len(rows) % 200 == 0:
                print(
                    f"Processing sample {len(rows):,} "
                    f"— frame {frame_idx:,} / {n_frames:,}"
                )

            time_sec = frame_idx / fps

            frame_rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            image = Image.fromarray(frame_rgb)
            image_input = preprocess(image).unsqueeze(0).to(device)

            emb = model.encode_image(image_input)
            emb = emb / emb.norm(dim=-1, keepdim=True)
            emb = emb.squeeze(0).cpu().numpy()

            if prev_emb is None:
                semantic_change = 0.0
            else:
                semantic_change = 1.0 - float(np.dot(emb, prev_emb))

            if running_mean is None:
                running_mean = emb.copy()
                semantic_novelty = 0.0
            else:
                normed_mean = (
                    running_mean / np.linalg.norm(running_mean)
                )
                semantic_novelty = 1.0 - float(np.dot(emb, normed_mean))
                n_seen += 1
                running_mean = (
                    running_mean + (emb - running_mean) / (n_seen + 1)
                )

            prev_emb = emb

            row = {
                "frame": frame_idx,
                "time_sec": time_sec,
                "semantic_change": semantic_change,
                "semantic_novelty": semantic_novelty,
            }

            for dim_idx, value in enumerate(emb):
                row[f"emb_{dim_idx}"] = value

            rows.append(row)

    cap.release()

    print(f"\nFinished processing {len(rows):,} samples.")

    return pd.DataFrame(rows)


if __name__ == "__main__":

    print("\nExtracting semantic features...")

    semantic_features = extract_semantic_features(
        VIDEO_PATH,
        sample_rate=1.0,
    )

    output_path = OUTPUT_DIR / "semantic_feat.csv"

    semantic_features.to_csv(
        output_path,
        index=False,
    )

    print(
        f"\nSaved {len(semantic_features):,} semantic samples to:"
    )
    print(output_path)
