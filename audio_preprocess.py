from __future__ import annotations

import importlib.util
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from video_utils import extract_audio, run_ffmpeg


@dataclass(frozen=True)
class AudioPreprocessSettings:
    """Settings for vocal/background separation and final remixing."""

    enabled: bool = True
    engine: str = "demucs"
    model: str = "htdemucs"
    two_stems: str = "vocals"
    sample_rate: int = 44_100
    fallback_on_error: bool = True
    vocal_gain: float = 1.0
    background_gain: float = 0.85
    background_ducking: float = 0.18


@dataclass(frozen=True)
class AudioPreprocessResult:
    """Files produced by the audio preprocessing stage."""

    full_audio: Path
    vocals_audio: Path
    background_audio: Path | None
    enabled: bool
    engine: str
    message: str


def prepare_audio_sources(
    video_path: str | Path,
    job_dir: str | Path,
    settings: AudioPreprocessSettings,
    diarization_sample_rate: int,
) -> AudioPreprocessResult:
    """Extract video audio, optionally separate vocals/background, and prepare vocals."""
    video = Path(video_path)
    work_dir = Path(job_dir) / "audio_preprocess"
    work_dir.mkdir(parents=True, exist_ok=True)

    full_audio = extract_audio(
        video,
        work_dir / "full_audio.wav",
        sample_rate=settings.sample_rate,
        channels=2,
    )

    if not settings.enabled:
        vocals = extract_audio(
            video,
            work_dir / "vocals_16k.wav",
            sample_rate=diarization_sample_rate,
            channels=1,
        )
        return AudioPreprocessResult(
            full_audio=full_audio,
            vocals_audio=vocals,
            background_audio=None,
            enabled=False,
            engine="disabled",
            message="Audio preprocessing disabled; using original mono audio.",
        )

    if settings.engine.lower() != "demucs":
        raise ValueError(f"Unsupported audio preprocessing engine: {settings.engine}")

    if importlib.util.find_spec("demucs") is None:
        message = (
            "Demucs is not installed in the seed-vc environment. "
            "Install it with: conda run -n seed-vc pip install demucs==4.0.1"
        )
        if not settings.fallback_on_error:
            raise RuntimeError(message)
        vocals = extract_audio(
            video,
            work_dir / "vocals_16k.wav",
            sample_rate=diarization_sample_rate,
            channels=1,
        )
        return AudioPreprocessResult(
            full_audio=full_audio,
            vocals_audio=vocals,
            background_audio=None,
            enabled=False,
            engine="fallback",
            message=message,
        )

    try:
        demucs_dir = work_dir / "demucs"
        _run_demucs(
            full_audio,
            demucs_dir,
            model=settings.model,
            two_stems=settings.two_stems,
        )
        stem_dir = demucs_dir / settings.model / full_audio.stem
        raw_vocals = stem_dir / "vocals.wav"
        raw_background = stem_dir / "no_vocals.wav"
        if not raw_vocals.exists() or not raw_background.exists():
            raise RuntimeError(f"Demucs output not found under {stem_dir}")

        vocals = _convert_wav(
            raw_vocals,
            work_dir / "vocals_16k.wav",
            sample_rate=diarization_sample_rate,
            channels=1,
        )
        background = _convert_wav(
            raw_background,
            work_dir / "background.wav",
            sample_rate=settings.sample_rate,
            channels=1,
        )
        return AudioPreprocessResult(
            full_audio=full_audio,
            vocals_audio=vocals,
            background_audio=background,
            enabled=True,
            engine="demucs",
            message=f"Demucs separation complete with model {settings.model}.",
        )
    except Exception as exc:
        if not settings.fallback_on_error:
            raise
        vocals = extract_audio(
            video,
            work_dir / "vocals_16k.wav",
            sample_rate=diarization_sample_rate,
            channels=1,
        )
        return AudioPreprocessResult(
            full_audio=full_audio,
            vocals_audio=vocals,
            background_audio=None,
            enabled=False,
            engine="fallback",
            message=f"Demucs failed and pipeline fell back to original audio: {exc}",
        )


def _run_demucs(
    audio_path: Path,
    output_dir: Path,
    model: str,
    two_stems: str,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "-m",
        "demucs.separate",
        "-n",
        model,
        "--two-stems",
        two_stems,
        "-o",
        str(output_dir),
        str(audio_path),
    ]
    process = subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if process.returncode != 0:
        stderr = process.stderr.strip() or process.stdout.strip()
        raise RuntimeError(f"Demucs command failed: {' '.join(command)}\n{stderr}")


def _convert_wav(
    input_wav: str | Path,
    output_wav: str | Path,
    sample_rate: int,
    channels: int,
) -> Path:
    output_path = Path(output_wav)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    run_ffmpeg(
        [
            "-i",
            str(input_wav),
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
