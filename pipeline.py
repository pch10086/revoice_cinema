from __future__ import annotations

import json
import shutil
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import yaml

from audio_preprocess import (
    AudioPreprocessSettings,
    prepare_audio_sources,
)
from diarization import DiarizationSettings, SpeakerDiarizer
from mapping import (
    DiarizationSegment,
    SpeakerStats,
    TargetVoice,
    apply_segment_padding,
    load_segments,
    save_mapping,
    save_segments,
    speaker_ids,
    speaker_statistics,
    validate_mapping,
)
from metrics import compute_generation_metrics
from vc_converter import SeedVCBatchConverter, SegmentConversionJob, VCSettings
from video_utils import (
    assemble_timeline_audio,
    cut_audio_segment,
    fit_audio_to_duration,
    load_audio_mono,
    mix_vocals_with_background,
    mux_video_with_audio,
    probe_duration_seconds,
    slice_audio_window,
    write_audio,
)


@dataclass(frozen=True)
class PipelineConfig:
    outputs_dir: Path
    pyannote_pipeline: str
    diarization_audio_sample_rate: int = 16_000
    dubbed_audio_sample_rate: int = 22_050
    merge_gap: float = 0.20
    segment_min_duration: float = 0.50
    segment_padding: float = 0.12
    conversion_merge_gap: float = 2.0
    conversion_max_block_duration: float = 12.0
    max_ui_speakers: int = 6
    audio_preprocess: AudioPreprocessSettings = field(default_factory=AudioPreprocessSettings)
    vc: VCSettings = VCSettings()


@dataclass(frozen=True)
class AnalysisResult:
    job_id: str
    job_dir: Path
    source_video: Path
    analysis_audio: Path
    diarization_path: Path
    segments: list[DiarizationSegment]
    duration: float
    full_audio: Path | None = None
    background_audio: Path | None = None
    preprocessing_enabled: bool = False
    preprocessing_engine: str = "disabled"
    preprocessing_message: str = ""

    @property
    def speakers(self) -> list[str]:
        return speaker_ids(self.segments)

    @property
    def stats(self) -> list[SpeakerStats]:
        return speaker_statistics(self.segments)


@dataclass(frozen=True)
class GenerationResult:
    job_id: str
    job_dir: Path
    dubbed_audio: Path
    final_video: Path
    converted_segments_dir: Path
    converted_vocals: Path | None = None
    metrics_path: Path | None = None


@dataclass(frozen=True)
class ConversionBlock:
    """A longer same-speaker span converted in one Seed-VC call."""

    block_id: str
    speaker: str
    segments: list[DiarizationSegment]

    @property
    def padded_start(self) -> float:
        return min(segment.padded_start for segment in self.segments)

    @property
    def padded_end(self) -> float:
        return max(segment.padded_end for segment in self.segments)

    @property
    def padded_duration(self) -> float:
        return max(0.0, self.padded_end - self.padded_start)

    def to_dict(self) -> dict[str, object]:
        return {
            "block_id": self.block_id,
            "speaker": self.speaker,
            "cut_start": self.padded_start,
            "cut_end": self.padded_end,
            "padded_duration": self.padded_duration,
            "segments": [segment.segment_id for segment in self.segments],
        }


def load_config(config_path: str | Path) -> PipelineConfig:
    config_file = Path(config_path).resolve()
    raw = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    vc_raw = raw.get("vc", {})
    vc_settings = VCSettings(
        diffusion_steps=int(vc_raw.get("diffusion_steps", 20)),
        length_adjust=float(vc_raw.get("length_adjust", 1.0)),
        intelligibility_cfg_rate=float(vc_raw.get("intelligibility_cfg_rate", 0.0)),
        similarity_cfg_rate=float(vc_raw.get("similarity_cfg_rate", 0.7)),
        top_p=float(vc_raw.get("top_p", 0.9)),
        temperature=float(vc_raw.get("temperature", 1.0)),
        repetition_penalty=float(vc_raw.get("repetition_penalty", 1.0)),
        convert_style=bool(vc_raw.get("convert_style", False)),
        anonymization_only=bool(vc_raw.get("anonymization_only", False)),
        compile=bool(vc_raw.get("compile", False)),
        ar_checkpoint_path=vc_raw.get("ar_checkpoint_path"),
        cfm_checkpoint_path=vc_raw.get("cfm_checkpoint_path"),
    )
    audio_raw = raw.get("audio_preprocess", {})
    audio_settings = AudioPreprocessSettings(
        enabled=bool(audio_raw.get("enabled", True)),
        engine=str(audio_raw.get("engine", "demucs")),
        model=str(audio_raw.get("model", "htdemucs")),
        two_stems=str(audio_raw.get("two_stems", "vocals")),
        sample_rate=int(audio_raw.get("sample_rate", 44_100)),
        fallback_on_error=bool(audio_raw.get("fallback_on_error", True)),
        vocal_gain=float(audio_raw.get("vocal_gain", 1.0)),
        background_gain=float(audio_raw.get("background_gain", 0.85)),
        background_ducking=float(audio_raw.get("background_ducking", 0.18)),
    )

    outputs_dir = Path(raw.get("outputs_dir", "project/outputs"))
    if not outputs_dir.is_absolute():
        outputs_dir = config_file.parents[1] / outputs_dir

    return PipelineConfig(
        outputs_dir=outputs_dir,
        pyannote_pipeline=str(raw.get("pyannote_pipeline")),
        diarization_audio_sample_rate=int(raw.get("diarization_audio_sample_rate", 16_000)),
        dubbed_audio_sample_rate=int(raw.get("dubbed_audio_sample_rate", 22_050)),
        merge_gap=float(raw.get("merge_gap", 0.20)),
        segment_min_duration=float(raw.get("segment_min_duration", 0.15)),
        segment_padding=float(raw.get("segment_padding", 0.12)),
        conversion_merge_gap=float(raw.get("conversion_merge_gap", 2.0)),
        conversion_max_block_duration=float(raw.get("conversion_max_block_duration", 12.0)),
        max_ui_speakers=int(raw.get("max_ui_speakers", 6)),
        audio_preprocess=audio_settings,
        vc=vc_settings,
    )


def build_conversion_blocks(
    segments: Iterable[DiarizationSegment],
    max_gap: float,
    max_duration: float,
) -> list[ConversionBlock]:
    """Group nearby same-speaker segments into longer conversion blocks."""
    ordered = [
        segment
        for segment in sorted(segments, key=lambda item: (item.start, item.end))
        if segment.duration > 0
    ]
    if not ordered:
        return []

    gap_limit = max(0.0, float(max_gap))
    duration_limit = max(0.0, float(max_duration))
    blocks: list[list[DiarizationSegment]] = []
    current: list[DiarizationSegment] = [ordered[0]]

    for segment in ordered[1:]:
        last = current[-1]
        same_speaker = segment.speaker == last.speaker
        close_enough = segment.start - last.end <= gap_limit
        candidate_start = min(item.padded_start for item in [*current, segment])
        candidate_end = max(item.padded_end for item in [*current, segment])
        within_duration = duration_limit <= 0 or candidate_end - candidate_start <= duration_limit

        if same_speaker and close_enough and within_duration:
            current.append(segment)
            continue

        blocks.append(current)
        current = [segment]

    blocks.append(current)
    return [
        ConversionBlock(
            block_id=f"block_{index + 1:04d}",
            speaker=block_segments[0].speaker,
            segments=block_segments,
        )
        for index, block_segments in enumerate(blocks)
    ]


def split_converted_blocks(
    blocks: Iterable[ConversionBlock],
    converted_blocks_dir: str | Path,
    converted_segments_dir: str | Path,
    sample_rate: int,
) -> None:
    """Slice converted block audio back into per-segment files for timeline assembly."""
    block_dir = Path(converted_blocks_dir)
    segment_dir = Path(converted_segments_dir)
    segment_dir.mkdir(parents=True, exist_ok=True)

    for block in blocks:
        block_audio_path = block_dir / f"{block.block_id}.wav"
        block_audio = load_audio_mono(block_audio_path, sample_rate)
        block_audio = fit_audio_to_duration(block_audio, block.padded_duration, sample_rate)

        for segment in block.segments:
            start_offset = max(0.0, segment.padded_start - block.padded_start)
            end_offset = max(start_offset, segment.padded_end - block.padded_start)
            segment_audio = slice_audio_window(
                block_audio,
                start_offset,
                end_offset,
                sample_rate,
            )
            write_audio(segment_dir / f"{segment.segment_id}.wav", segment_audio, sample_rate)


class RevoicePipeline:
    """High-level orchestration for video analysis and re-dubbing."""

    def __init__(
        self,
        config: PipelineConfig,
        hf_token: str | None = None,
    ) -> None:
        self.config = config
        self.job_root = config.outputs_dir
        self.job_root.mkdir(parents=True, exist_ok=True)
        self.diarizer = SpeakerDiarizer(
            DiarizationSettings(
                pipeline_name=config.pyannote_pipeline,
                token=hf_token,
                merge_gap=config.merge_gap,
                min_duration=config.segment_min_duration,
            )
        )
        self.converter = SeedVCBatchConverter()

    def analyze_video(
        self,
        video_path: str | Path,
        num_speakers: int | None = None,
        min_speakers: int | None = None,
        max_speakers: int | None = None,
    ) -> AnalysisResult:
        video = Path(video_path)
        job_dir = self._make_job_dir(video)
        input_video = job_dir / f"input_video{video.suffix or '.mp4'}"
        shutil.copy2(video, input_video)

        audio_sources = prepare_audio_sources(
            input_video,
            job_dir,
            settings=self.config.audio_preprocess,
            diarization_sample_rate=self.config.diarization_audio_sample_rate,
        )
        analysis_audio = audio_sources.vocals_audio

        diarization_path = job_dir / "diarization.json"
        segments = self.diarizer.run_to_file(
            analysis_audio,
            diarization_path,
            num_speakers=num_speakers,
            min_speakers=min_speakers,
            max_speakers=max_speakers,
        )
        duration = probe_duration_seconds(input_video)
        segments = apply_segment_padding(
            segments,
            audio_duration=duration,
            padding=self.config.segment_padding,
        )
        analysis = AnalysisResult(
            job_id=job_dir.name,
            job_dir=job_dir,
            source_video=input_video,
            analysis_audio=analysis_audio,
            diarization_path=diarization_path,
            segments=segments,
            duration=duration,
            full_audio=audio_sources.full_audio,
            background_audio=audio_sources.background_audio,
            preprocessing_enabled=audio_sources.enabled,
            preprocessing_engine=audio_sources.engine,
            preprocessing_message=audio_sources.message,
        )
        self.save_analysis(analysis)
        return analysis

    def generate_video(
        self,
        analysis: AnalysisResult,
        mapping: dict[str, TargetVoice],
        vc_settings: VCSettings | None = None,
        render_mode: str = "timbre",
        progress_callback: Callable[[str, float], None] | None = None,
    ) -> GenerationResult:
        validate_mapping(mapping, analysis.speakers)
        active_vc_settings = vc_settings or self.config.vc

        job_dir = analysis.job_dir
        block_sources_dir = job_dir / "conversion_blocks"
        converted_blocks_dir = job_dir / "converted_blocks"
        converted_dir = job_dir / "converted_segments"
        block_sources_dir.mkdir(parents=True, exist_ok=True)
        converted_blocks_dir.mkdir(parents=True, exist_ok=True)
        converted_dir.mkdir(parents=True, exist_ok=True)

        self.converter.load_once(active_vc_settings)
        conversion_blocks = build_conversion_blocks(
            analysis.segments,
            max_gap=self.config.conversion_merge_gap,
            max_duration=self.config.conversion_max_block_duration,
        )
        vc_jobs: list[SegmentConversionJob] = []
        for index, block in enumerate(conversion_blocks, start=1):
            speaker_target = mapping[block.speaker]
            source_block = cut_audio_segment(
                analysis.analysis_audio,
                block_sources_dir / f"{block.block_id}.wav",
                block.padded_start,
                block.padded_end,
                sample_rate=self.config.diarization_audio_sample_rate,
            )
            vc_jobs.append(
                SegmentConversionJob(
                    segment_id=block.block_id,
                    source_audio=source_block,
                    reference_audio=speaker_target.reference_audio,
                    output_audio=converted_blocks_dir / f"{block.block_id}.wav",
                )
            )
            if progress_callback:
                progress_callback(
                    f"Prepared {index}/{len(conversion_blocks)} conversion blocks",
                    index / max(1, len(conversion_blocks)),
                )

        def _segment_progress(current: int, total: int, job: SegmentConversionJob) -> None:
            if progress_callback:
                progress_callback(
                    f"Converting block {current}/{total}: {job.segment_id}",
                    current / max(1, total),
                )

        self.converter.convert_segments(
            vc_jobs,
            settings=active_vc_settings,
            progress_callback=_segment_progress,
        )
        split_converted_blocks(
            conversion_blocks,
            converted_blocks_dir,
            converted_dir,
            sample_rate=self.config.dubbed_audio_sample_rate,
        )

        converted_vocals = assemble_timeline_audio(
            analysis.segments,
            converted_dir,
            job_dir / "converted_vocals.wav",
            duration=analysis.duration,
            sample_rate=self.config.dubbed_audio_sample_rate,
        )
        dubbed_audio = job_dir / "dubbed_audio.wav"
        if analysis.background_audio and analysis.background_audio.exists():
            dubbed_audio = mix_vocals_with_background(
                converted_vocals,
                analysis.background_audio,
                dubbed_audio,
                duration=analysis.duration,
                sample_rate=self.config.dubbed_audio_sample_rate,
                vocal_gain=self.config.audio_preprocess.vocal_gain,
                background_gain=self.config.audio_preprocess.background_gain,
                background_ducking=self.config.audio_preprocess.background_ducking,
            )
        else:
            shutil.copy2(converted_vocals, dubbed_audio)

        final_video = mux_video_with_audio(
            analysis.source_video,
            dubbed_audio,
            job_dir / "final_video.mp4",
        )
        metrics_path = job_dir / "metrics.json"
        metrics_payload = compute_generation_metrics(
            segments=analysis.segments,
            analysis_audio=analysis.analysis_audio,
            mapping=mapping,
            converted_segments_dir=converted_dir,
            converted_blocks_dir=converted_blocks_dir,
            conversion_blocks=conversion_blocks,
            dubbed_audio=dubbed_audio,
            output_path=metrics_path,
            sample_rate=self.config.dubbed_audio_sample_rate,
        )

        save_mapping(job_dir / "mapping.json", mapping)
        self._write_manifest(
            job_dir / "generation.json",
            {
                "job_id": analysis.job_id,
                "source_video": str(analysis.source_video),
                "converted_vocals": str(converted_vocals),
                "dubbed_audio": str(dubbed_audio),
                "final_video": str(final_video),
                "metrics": str(metrics_path),
                "mapping": {speaker: target.to_dict() for speaker, target in mapping.items()},
                "render_mode": render_mode,
                "vc_settings": active_vc_settings.to_dict(),
                "segments": [segment.to_dict() for segment in analysis.segments],
                "conversion_blocks": [block.to_dict() for block in conversion_blocks],
                "conversion_block_settings": {
                    "merge_gap": self.config.conversion_merge_gap,
                    "max_block_duration": self.config.conversion_max_block_duration,
                },
                "audio_preprocess": self._preprocess_manifest(analysis),
                "metrics_summary": metrics_payload.get("summary", {}),
            },
        )

        return GenerationResult(
            job_id=analysis.job_id,
            job_dir=job_dir,
            dubbed_audio=dubbed_audio,
            final_video=final_video,
            converted_segments_dir=converted_dir,
            converted_vocals=converted_vocals,
            metrics_path=metrics_path,
        )

    def save_analysis(self, analysis: AnalysisResult) -> None:
        save_segments(analysis.diarization_path, analysis.segments)
        self._write_manifest(
            analysis.job_dir / "analysis.json",
            {
                "job_id": analysis.job_id,
                "source_video": str(analysis.source_video),
                "analysis_audio": str(analysis.analysis_audio),
                "full_audio": str(analysis.full_audio) if analysis.full_audio else None,
                "background_audio": (
                    str(analysis.background_audio) if analysis.background_audio else None
                ),
                "diarization": str(analysis.diarization_path),
                "duration": analysis.duration,
                "segments": [segment.to_dict() for segment in analysis.segments],
                "audio_preprocess": self._preprocess_manifest(analysis),
            },
        )

    def load_analysis(self, job_dir: str | Path) -> AnalysisResult:
        job_path = Path(job_dir)
        manifest = json.loads((job_path / "analysis.json").read_text(encoding="utf-8"))
        segments = load_segments(job_path / "diarization.json")
        return AnalysisResult(
            job_id=str(manifest["job_id"]),
            job_dir=job_path,
            source_video=Path(manifest["source_video"]),
            analysis_audio=Path(manifest["analysis_audio"]),
            diarization_path=Path(manifest["diarization"]),
            segments=segments,
            duration=float(manifest["duration"]),
            full_audio=_optional_path(manifest.get("full_audio")),
            background_audio=_optional_path(manifest.get("background_audio")),
            preprocessing_enabled=bool(
                manifest.get("audio_preprocess", {}).get("enabled", False)
            ),
            preprocessing_engine=str(
                manifest.get("audio_preprocess", {}).get("engine", "disabled")
            ),
            preprocessing_message=str(
                manifest.get("audio_preprocess", {}).get("message", "")
            ),
        )

    def _make_job_dir(self, video: Path) -> Path:
        job_id = f"{video.stem}_{uuid.uuid4().hex[:8]}"
        job_dir = self.job_root / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        return job_dir

    @staticmethod
    def _write_manifest(path: Path, payload: dict[str, object]) -> None:
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    @staticmethod
    def _preprocess_manifest(analysis: AnalysisResult) -> dict[str, object]:
        return {
            "enabled": analysis.preprocessing_enabled,
            "engine": analysis.preprocessing_engine,
            "message": analysis.preprocessing_message,
            "full_audio": str(analysis.full_audio) if analysis.full_audio else None,
            "background_audio": (
                str(analysis.background_audio) if analysis.background_audio else None
            ),
        }


def _optional_path(value: object) -> Path | None:
    if value in (None, ""):
        return None
    return Path(str(value))
