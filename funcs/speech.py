import os
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
from faster_whisper import WhisperModel

# make sure it's run in an env with faster-whisper installed
req_env = "speech_env"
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

# This should match START_SECS in extract_gruff_feats.py / basic_aud.py
# so speech, audio_rms, and video features all share the same clock.
START_SECS = 30

MODEL_SIZE = "base"


def extract_speech_features(
    video_path,
    output_dir,
    model_size=MODEL_SIZE,
    start_secs=0.0,
    grid_hz=100,
):
    """
    Transcribe narration/dialogue with word-level timestamps
    (faster-whisper), then derive:

      words_df:      word, start_sec, end_sec, probability
      timeseries_df: time_sec, speech_active (0/1 at `grid_hz`)

    speech_active is a fine time grid ready to hand to
    align_to_tr for TR-alignment, same as audio_rms.
    """

    video_path = Path(video_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    audio_path = (
        output_dir / f"{video_path.stem}_speech_audio.wav"
    )

    if not audio_path.exists():

        print("Extracting audio with FFmpeg...")

        command = [
            "ffmpeg", "-y",
            "-i", str(video_path),
            "-vn", "-ac", "1", "-ar", "16000",
            "-c:a", "pcm_s16le",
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
                "FFmpeg failed to extract audio:\n\n" + result.stderr
            )

        print(f"Audio extracted to:\n{audio_path}")

    else:
        print(f"Reusing existing audio file:\n{audio_path}")

    print(f"Loading Whisper model ({model_size})...")

    model = WhisperModel(
        model_size,
        compute_type="int8",
    )

    print("Transcribing (this can take a while for a full movie)...")

    segments, info = model.transcribe(
        str(audio_path),
        word_timestamps=True,
    )

    print(
        f"Detected language: {info.language} "
        f"(p={info.language_probability:.2f})"
    )

    word_rows = []

    for segment in segments:

        for word in segment.words:

            word_rows.append({
                "word": word.word.strip(),
                "start_sec": word.start - start_secs,
                "end_sec": word.end - start_secs,
                "probability": word.probability,
            })

    words_df = pd.DataFrame(word_rows)

    print(f"Transcribed {len(words_df):,} words.")

    # Build a continuous speech_active signal
    if len(words_df) == 0:
        max_time = 0.0
    else:
        max_time = words_df["end_sec"].max()

    grid = np.arange(0, max_time + 1.0, 1.0 / grid_hz)
    speech_active = np.zeros_like(grid)

    for _, word in words_df.iterrows():

        mask = (
            (grid >= word["start_sec"])
            & (grid < word["end_sec"])
        )

        speech_active[mask] = 1.0

    timeseries_df = pd.DataFrame({
        "time_sec": grid,
        "speech_active": speech_active,
    })

    return words_df, timeseries_df


if __name__ == "__main__":

    print("\nExtracting speech features...")

    words_df, timeseries_df = extract_speech_features(
        VIDEO_PATH,
        OUTPUT_DIR,
        model_size=MODEL_SIZE,
        start_secs=START_SECS,
    )

    words_path = OUTPUT_DIR / "speech_words.csv"
    timeseries_path = OUTPUT_DIR / "speech_active_feat.csv"

    words_df.to_csv(words_path, index=False)
    timeseries_df.to_csv(timeseries_path, index=False)

    print(f"\nSaved word-level transcript to:\n{words_path}")
    print(f"Saved speech_active timeseries to:\n{timeseries_path}")
