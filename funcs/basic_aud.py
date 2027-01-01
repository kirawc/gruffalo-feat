import os
from pathlib import Path
import subprocess

import librosa
import numpy as np
import pandas as pd


def extract_audio_rms(
    video_path,
    output_dir,
    window_sec=0.05,
    start_secs=0.0,
):

    video_path = Path(video_path)
    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Use ffmpeg to extract audio
    audio_path = (
        output_dir
        / f"{video_path.stem}_audio.wav"
    )

    print("Extracting audio with FFmpeg...")

    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "44100",
        "-c:a",
        "pcm_s16le",
        str(audio_path),
    ]

    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    if result.returncode != 0:
        raise RuntimeError(
            "FFmpeg failed to extract audio:\n\n"
            + result.stderr
        )

    print(
        f"Audio extracted to:\n"
        f"{audio_path}"
    )

    # Use librosa to load extracted audio
    print("Loading extracted audio...")

    y, fs = librosa.load(
        audio_path,
        sr=None,
        mono=True,
    )

    print(
        f"Audio sampling rate: {fs:,} Hz"
    )

    print(
        f"Audio duration: "
        f"{len(y) / fs:.2f} seconds"
    )

    # Calculate RMS (avg continous power of audio signal)
    window_samples = round(
        window_sec * fs
    )

    squared = y ** 2

    kernel = (
        np.ones(window_samples)
        / window_samples
    )

    mean_squared = np.convolve(
        squared,
        kernel,
        mode="same",
    )

    rms = np.sqrt(
        mean_squared
    )

    # Align time
    times = (
        np.arange(len(rms)) / fs
    ) - start_secs

    # Return df
    return pd.DataFrame({
        "time_sec": times,
        "audio_rms": rms,
    })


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
