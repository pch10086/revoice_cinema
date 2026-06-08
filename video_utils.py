from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from mapping import DiarizationSegment


class FFmpegNotFoundError(RuntimeError):
    """Raised when ffmpeg or ffprobe is missing."""


def require_executable(name: str) -> str:
    executable = shutil.which(name)
    if executable is not None:
        return executable

    suffix = ".exe" if sys.platform.startswith("win") else ""
    env_root = Path(sys.executable).resolve().parent
    candidates = [
        env_root / f"{name}{suffix}",
        env_root / "Library" / "bin" / f"{name}{suffix}",
        env_root.parent / "Library" / "bin" / f"{name}{suffix}",
    ]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)

    raise FFmpegNotFoundError(
        f"{name} was not found. Install it in the seed-vc conda environment, "
        f"for example: conda install -n seed-vc -c conda-forge ffmpeg"
    )


def run_command(args: list[str]) -> None:
    process = subprocess.run(
        args,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if process.returncode != 0:
        stderr = process.stderr.strip() or process.stdout.strip()
        raise RuntimeError(f"Command failed: {' '.join(args)}\n{stderr}")


def run_ffmpeg(args: list[str]) -> None:
    ffmpeg = require_executable("ffmpeg")
    run_command([ffmpeg, "-y", *args])


def probe_duration_seconds(media_path: str | Path) -> float:
    ffprobe = require_executable("ffprobe")
    process = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(media_path),
        ],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if process.returncode != 0:
        raise RuntimeError(process.stderr.strip())
    return float(process.stdout.strip())


def extract_audio(
    video_path: str | Path,
    output_wav: str | Path,
    sample_rate: int,
    channels: int = 1,
) -> Path:
    output_path = Path(output_wav)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    run_ffmpeg(
        [
            "-i",
            str(video_path),
            "-vn",
            "-ac",
            str(channels),
            "-ar",
            str(sample_rate),
            "-f",
            "wav",
            str(output_path),
        ]
    )
    return output_path


def cut_audio_segment(
    audio_path: str | Path,
    output_wav: str | Path,
    start: float,
    end: float,
    sample_rate: int,
) -> Path:
    if end <= start:
        raise ValueError(f"Invalid segment range: {start} - {end}")
    output_path = Path(output_wav)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    run_ffmpeg(
        [
            "-ss",
            f"{start:.3f}",
            "-to",
            f"{end:.3f}",
            "-i",
            str(audio_path),
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-f",
            "wav",
            str(output_path),
        ]
    )
    return output_path


def load_audio_mono(audio_path: str | Path, sample_rate: int) -> np.ndarray:
    audio, _ = librosa.load(str(audio_path), sr=sample_rate, mono=True)
    return np.asarray(audio, dtype=np.float32)


def write_audio(audio_path: str | Path, audio: np.ndarray, sample_rate: int) -> Path:
    output_path = Path(audio_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(audio, -0.99, 0.99)
    sf.write(str(output_path), clipped, sample_rate)
    return output_path


def load_audio_fit(
    audio_path: str | Path,
    duration: float,
    sample_rate: int,
) -> np.ndarray:
    audio = load_audio_mono(audio_path, sample_rate)
    return fit_audio_to_duration(audio, duration, sample_rate)


def fit_audio_to_duration(
    audio: np.ndarray,
    duration: float,
    sample_rate: int,
) -> np.ndarray:
    target_length = max(1, int(round(duration * sample_rate)))
    if audio.size > target_length:
        return audio[:target_length]
    if audio.size < target_length:
        return np.pad(audio, (0, target_length - audio.size))
    return audio


def slice_audio_window(
    audio: np.ndarray,
    start: float,
    end: float,
    sample_rate: int,
) -> np.ndarray:
    """Return a time window from an already loaded waveform."""
    if end <= start:
        raise ValueError(f"Invalid audio window: {start} - {end}")
    target_duration = end - start
    start_index = max(0, int(round(start * sample_rate)))
    end_index = max(start_index, int(round(end * sample_rate)))
    window = audio[start_index:min(audio.size, end_index)]
    return fit_audio_to_duration(window, target_duration, sample_rate)


def trim_padded_audio_to_segment(
    audio: np.ndarray,
    segment: DiarizationSegment,
    sample_rate: int,
) -> np.ndarray:
    if segment.padded_duration <= segment.duration:
        return fit_audio_to_duration(audio, segment.duration, sample_rate)

    padded_audio = fit_audio_to_duration(audio, segment.padded_duration, sample_rate)
    start_index = int(round(segment.leading_padding * sample_rate))
    target_length = max(1, int(round(segment.duration * sample_rate)))
    end_index = min(padded_audio.size, start_index + target_length)
    trimmed = padded_audio[start_index:end_index]
    return fit_audio_to_duration(trimmed, segment.duration, sample_rate)


def apply_short_fade(audio: np.ndarray, sample_rate: int, fade_ms: float = 8.0) -> np.ndarray:
    if audio.size == 0:
        return audio
    fade_length = min(audio.size // 2, int(sample_rate * fade_ms / 1000.0))
    if fade_length <= 1:
        return audio
    faded = audio.copy()
    ramp_in = np.linspace(0.0, 1.0, fade_length, dtype=np.float32)
    ramp_out = np.linspace(1.0, 0.0, fade_length, dtype=np.float32)
    faded[:fade_length] *= ramp_in
    faded[-fade_length:] *= ramp_out
    return faded


def overlay_segment(
    base: np.ndarray,
    audio: np.ndarray,
    start: float,
    sample_rate: int,
) -> None:
    start_index = max(0, int(round(start * sample_rate)))
    end_index = min(base.size, start_index + audio.size)
    if end_index <= start_index:
        return
    usable = audio[: end_index - start_index]
    existing = base[start_index:end_index]
    mixed = existing + usable
    base[start_index:end_index] = np.clip(mixed, -0.99, 0.99)


def assemble_timeline_audio(
    segments: list[DiarizationSegment],
    converted_dir: str | Path,
    output_wav: str | Path,
    duration: float,
    sample_rate: int,
) -> Path:
    track_length = max(1, int(round(duration * sample_rate)))
    track = np.zeros(track_length, dtype=np.float32)
    converted_path = Path(converted_dir)

    for segment in segments:
        segment_path = converted_path / f"{segment.segment_id}.wav"
        audio = load_audio_mono(segment_path, sample_rate)
        audio = trim_padded_audio_to_segment(audio, segment, sample_rate)
        audio = apply_short_fade(audio, sample_rate)
        overlay_segment(track, audio, segment.start, sample_rate)

    return write_audio(output_wav, track, sample_rate)


def mix_vocals_with_background(
    vocals_audio: str | Path,
    background_audio: str | Path,
    output_wav: str | Path,
    duration: float,
    sample_rate: int,
    vocal_gain: float = 1.0,
    background_gain: float = 0.85,
    background_ducking: float = 0.18,
) -> Path:
    """Mix converted vocals with separated background while keeping speech clear."""
    vocals = load_audio_fit(vocals_audio, duration, sample_rate) * float(vocal_gain)
    background = load_audio_fit(background_audio, duration, sample_rate) * float(background_gain)

    if background_ducking > 0:
        background = apply_vocal_ducking(
            background,
            vocals,
            sample_rate=sample_rate,
            amount=float(background_ducking),
        )

    mixed = vocals + background
    mixed = soft_limit(mixed)
    return write_audio(output_wav, mixed, sample_rate)


def apply_vocal_ducking(
    background: np.ndarray,
    vocals: np.ndarray,
    sample_rate: int,
    amount: float,
) -> np.ndarray:
    """Lower background slightly while converted vocals are active."""
    if background.size == 0 or vocals.size == 0:
        return background

    window = max(1, int(sample_rate * 0.05))
    envelope = np.abs(vocals)
    kernel = np.ones(window, dtype=np.float32) / float(window)
    smoothed = np.convolve(envelope, kernel, mode="same")
    max_value = float(np.max(smoothed))
    if max_value <= 1e-6:
        return background

    mask = np.clip(smoothed / max_value, 0.0, 1.0)
    gain = 1.0 - np.clip(amount, 0.0, 0.75) * mask
    return background * gain.astype(np.float32)


def soft_limit(audio: np.ndarray, threshold: float = 0.96) -> np.ndarray:
    if audio.size == 0:
        return audio
    peak = float(np.max(np.abs(audio)))
    if peak <= threshold:
        return audio.astype(np.float32)
    limited = np.tanh(audio / threshold) * threshold
    limited_peak = float(np.max(np.abs(limited)))
    if limited_peak > 0.99:
        limited = limited / limited_peak * 0.99
    return limited.astype(np.float32)


def mux_video_with_audio(
    video_path: str | Path,
    audio_path: str | Path,
    output_video: str | Path,
) -> Path:
    output_path = Path(output_video)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    run_ffmpeg(
        [
            "-i",
            str(video_path),
            "-i",
            str(audio_path),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-shortest",
            str(output_path),
        ]
    )
    return output_path
