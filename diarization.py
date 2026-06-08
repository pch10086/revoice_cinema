from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mapping import (
    DiarizationSegment,
    postprocess_segments,
    relabel_segments,
    save_segments,
)


def _warm_up_librosa_audio() -> None:
    """Load librosa's audio module before SpeechBrain installs lazy imports."""
    try:
        from librosa.core import audio as _audio  # noqa: F401
    except Exception:
        pass


_warm_up_librosa_audio()


@dataclass(frozen=True)
class DiarizationSettings:
    pipeline_name: str = "pyannote/speaker-diarization-3.1"
    token: str | None = None
    device: str | None = None
    merge_gap: float = 0.20
    min_duration: float = 0.15


class SpeakerDiarizer:
    """Thin wrapper around pyannote speaker diarization pipelines."""

    def __init__(self, settings: DiarizationSettings | None = None) -> None:
        self.settings = settings or DiarizationSettings()
        self._pipeline: Any | None = None

    def run(
        self,
        audio_path: str | Path,
        num_speakers: int | None = None,
        min_speakers: int | None = None,
        max_speakers: int | None = None,
    ) -> list[DiarizationSegment]:
        pipeline = self._load_pipeline()
        kwargs: dict[str, int] = {}
        if num_speakers:
            kwargs["num_speakers"] = num_speakers
        if min_speakers:
            kwargs["min_speakers"] = min_speakers
        if max_speakers:
            kwargs["max_speakers"] = max_speakers

        output = pipeline(str(audio_path), **kwargs)
        annotation = getattr(output, "exclusive_speaker_diarization", output)

        segments: list[DiarizationSegment] = []
        for index, (turn, _, speaker) in enumerate(annotation.itertracks(yield_label=True)):
            segments.append(
                DiarizationSegment(
                    segment_id=f"segment_{index + 1:04d}",
                    speaker=str(speaker),
                    start=float(turn.start),
                    end=float(turn.end),
                    source_speaker=str(speaker),
                )
            )

        relabeled = relabel_segments(segments)
        return postprocess_segments(
            relabeled,
            max_gap=self.settings.merge_gap,
            min_duration=self.settings.min_duration,
        )

    def run_to_file(
        self,
        audio_path: str | Path,
        output_json: str | Path,
        num_speakers: int | None = None,
        min_speakers: int | None = None,
        max_speakers: int | None = None,
    ) -> list[DiarizationSegment]:
        segments = self.run(
            audio_path,
            num_speakers=num_speakers,
            min_speakers=min_speakers,
            max_speakers=max_speakers,
        )
        save_segments(output_json, segments)
        return segments

    def _load_pipeline(self) -> Any:
        if self._pipeline is not None:
            return self._pipeline

        try:
            from pyannote.audio import Pipeline
        except ImportError as exc:
            raise RuntimeError(
                "pyannote.audio is not installed in the seed-vc environment. "
                "Install it with: conda run -n seed-vc pip install pyannote.audio"
            ) from exc

        token = self.settings.token or _read_hf_token()
        if not token:
            raise RuntimeError(
                "A Hugging Face token is required for pyannote diarization. "
                "Set HF_TOKEN, HUGGINGFACE_TOKEN, or HUGGING_FACE_HUB_TOKEN, "
                "or paste the token in the app."
            )
        os.environ.setdefault("HF_TOKEN", token)
        os.environ.setdefault("HUGGINGFACE_HUB_TOKEN", token)

        try:
            pipeline = Pipeline.from_pretrained(self.settings.pipeline_name, token=token)
        except TypeError:
            pipeline = Pipeline.from_pretrained(
                self.settings.pipeline_name,
                use_auth_token=token,
            )
        if pipeline is None:
            raise RuntimeError(
                f"Could not download {self.settings.pipeline_name}. "
                "Set a valid Hugging Face token and accept the model user conditions "
                "for both pyannote/speaker-diarization-3.1 and "
                "pyannote/segmentation-3.0 before running speaker analysis."
            )

        device = self.settings.device or _default_device()
        if device:
            try:
                import torch

                pipeline.to(torch.device(device))
            except Exception:
                pass

        self._pipeline = pipeline
        return pipeline


def _read_hf_token() -> str | None:
    for key in ("HF_TOKEN", "HUGGINGFACE_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        value = os.environ.get(key)
        if value:
            return value
    return None


def _default_device() -> str | None:
    try:
        import torch
    except ImportError:
        return None
    if torch.cuda.is_available():
        return "cuda"
    return None
