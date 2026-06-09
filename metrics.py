from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import librosa
import numpy as np

from mapping import DiarizationSegment, TargetVoice
from video_utils import (
    fit_audio_to_duration,
    load_audio_mono,
    slice_audio_window,
    trim_padded_audio_to_segment,
)


def compute_generation_metrics(
    *,
    segments: list[DiarizationSegment],
    analysis_audio: Path,
    mapping: dict[str, TargetVoice],
    converted_segments_dir: Path,
    converted_blocks_dir: Path,
    conversion_blocks: list[Any],
    dubbed_audio: Path,
    output_path: Path,
    sample_rate: int,
) -> dict[str, Any]:
    """Compute objective proxy metrics for a generated redub."""
    source_full = load_audio_mono(analysis_audio, sample_rate)
    speaker_payloads: list[dict[str, Any]] = []
    segment_payloads: list[dict[str, Any]] = []
    matrix: dict[str, dict[str, float]] = {}

    reference_audio_by_role = {
        target.role: load_audio_mono(target.reference_audio, sample_rate)
        for target in mapping.values()
    }
    reference_embedding_by_role = {
        role: timbre_embedding(audio, sample_rate)
        for role, audio in reference_audio_by_role.items()
    }

    segments_by_speaker = {
        speaker: [segment for segment in segments if segment.speaker == speaker]
        for speaker in mapping
    }

    for speaker, speaker_segments in segments_by_speaker.items():
        target = mapping[speaker]
        source_audio = concat_source_segments(source_full, speaker_segments, sample_rate)
        converted_audio = concat_converted_segments(
            converted_segments_dir,
            speaker_segments,
            sample_rate,
        )
        source_embedding = timbre_embedding(source_audio, sample_rate)
        converted_embedding = timbre_embedding(converted_audio, sample_rate)
        target_embedding = reference_embedding_by_role[target.role]

        before_similarity = cosine_similarity_01(source_embedding, target_embedding)
        after_similarity = cosine_similarity_01(converted_embedding, target_embedding)
        prosody_score = speaker_prosody_score(
            source_full,
            converted_segments_dir,
            speaker_segments,
            sample_rate,
        )

        matrix[speaker] = {
            role: round(cosine_similarity_01(converted_embedding, embedding), 4)
            for role, embedding in reference_embedding_by_role.items()
        }
        speaker_payloads.append(
            {
                "speaker": speaker,
                "role": target.role,
                "duration": round(sum(segment.duration for segment in speaker_segments), 3),
                "segment_count": len(speaker_segments),
                "before_similarity": round(before_similarity, 4),
                "after_similarity": round(after_similarity, 4),
                "similarity_gain": round(after_similarity - before_similarity, 4),
                "prosody_retention": round(prosody_score, 4),
            }
        )

        for segment in speaker_segments:
            source_segment = slice_audio_window(
                source_full,
                segment.start,
                segment.end,
                sample_rate,
            )
            converted_segment = load_converted_segment(
                converted_segments_dir,
                segment,
                sample_rate,
            )
            target_duration = max(0.001, segment.duration)
            converted_duration = len(converted_segment) / sample_rate
            segment_payloads.append(
                {
                    "segment_id": segment.segment_id,
                    "speaker": speaker,
                    "role": target.role,
                    "start": round(segment.start, 3),
                    "end": round(segment.end, 3),
                    "duration": round(segment.duration, 3),
                    "voice_similarity": round(
                        cosine_similarity_01(
                            timbre_embedding(converted_segment, sample_rate),
                            target_embedding,
                        ),
                        4,
                    ),
                    "prosody_retention": round(
                        prosody_similarity(source_segment, converted_segment, sample_rate),
                        4,
                    ),
                    "duration_error_ms": round(
                        abs(converted_duration - target_duration) * 1000.0,
                        2,
                    ),
                }
            )

    block_sync = compute_block_sync(conversion_blocks, converted_blocks_dir, sample_rate)
    mix_quality = compute_mix_quality(dubbed_audio, sample_rate)
    summary = summarize_metrics(speaker_payloads, segment_payloads, block_sync, mix_quality)
    payload = {
        "summary": summary,
        "speakers": speaker_payloads,
        "similarity_matrix": matrix,
        "segments": segment_payloads,
        "block_sync": block_sync,
        "mix_quality": mix_quality,
        "metric_notes": {
            "voice_similarity": (
                "Acoustic timbre proxy based on MFCC, spectral, energy, and F0 statistics. "
                "It is a relative objective indicator, not a replacement for listening tests."
            ),
            "prosody_retention": "Correlation of RMS/F0 trajectories between source and converted speech.",
            "timeline_sync": "Duration consistency after timeline reconstruction.",
        },
    }
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def concat_source_segments(
    full_audio: np.ndarray,
    segments: list[DiarizationSegment],
    sample_rate: int,
) -> np.ndarray:
    chunks = [
        slice_audio_window(full_audio, segment.start, segment.end, sample_rate)
        for segment in segments
        if segment.duration > 0
    ]
    return concat_or_silence(chunks, sample_rate)


def concat_converted_segments(
    converted_dir: Path,
    segments: list[DiarizationSegment],
    sample_rate: int,
) -> np.ndarray:
    chunks = [
        load_converted_segment(converted_dir, segment, sample_rate)
        for segment in segments
        if segment.duration > 0
    ]
    return concat_or_silence(chunks, sample_rate)


def load_converted_segment(
    converted_dir: Path,
    segment: DiarizationSegment,
    sample_rate: int,
) -> np.ndarray:
    audio = load_audio_mono(converted_dir / f"{segment.segment_id}.wav", sample_rate)
    return trim_padded_audio_to_segment(audio, segment, sample_rate)


def concat_or_silence(chunks: list[np.ndarray], sample_rate: int) -> np.ndarray:
    if not chunks:
        return np.zeros(max(1, sample_rate // 10), dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32)


def timbre_embedding(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """Build a compact acoustic timbre embedding without extra model downloads."""
    y = prepare_audio(audio)
    n_fft = min(2048, max(256, next_power_of_two(max(256, min(len(y), 2048)))))
    hop_length = max(128, n_fft // 4)
    features: list[np.ndarray] = []

    mfcc = librosa.feature.mfcc(y=y, sr=sample_rate, n_mfcc=20, n_fft=n_fft, hop_length=hop_length)
    features.append(stat_vector(mfcc))
    if mfcc.shape[1] >= 3:
        features.append(stat_vector(librosa.feature.delta(mfcc)))

    scalar_features = [
        librosa.feature.rms(y=y, frame_length=n_fft, hop_length=hop_length),
        librosa.feature.zero_crossing_rate(y, frame_length=n_fft, hop_length=hop_length),
        librosa.feature.spectral_centroid(y=y, sr=sample_rate, n_fft=n_fft, hop_length=hop_length),
        librosa.feature.spectral_bandwidth(y=y, sr=sample_rate, n_fft=n_fft, hop_length=hop_length),
        librosa.feature.spectral_rolloff(y=y, sr=sample_rate, n_fft=n_fft, hop_length=hop_length),
        librosa.feature.spectral_flatness(y=y, n_fft=n_fft, hop_length=hop_length),
    ]
    features.extend(stat_vector(item) for item in scalar_features)
    features.append(f0_stats(y, sample_rate))

    embedding = np.concatenate(features).astype(np.float32)
    return np.nan_to_num(embedding, nan=0.0, posinf=0.0, neginf=0.0)


def prepare_audio(audio: np.ndarray) -> np.ndarray:
    y = np.asarray(audio, dtype=np.float32)
    if y.size == 0:
        return np.zeros(2048, dtype=np.float32)
    y = librosa.util.normalize(y)
    try:
        y, _ = librosa.effects.trim(y, top_db=36)
    except Exception:
        pass
    if y.size < 2048:
        y = np.pad(y, (0, 2048 - y.size))
    return y.astype(np.float32)


def stat_vector(feature: np.ndarray) -> np.ndarray:
    values = np.asarray(feature, dtype=np.float32)
    if values.ndim == 1:
        values = values[None, :]
    return np.concatenate(
        [
            np.mean(values, axis=1),
            np.std(values, axis=1),
            np.median(values, axis=1),
        ]
    )


def f0_stats(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    try:
        f0 = librosa.yin(audio, fmin=50, fmax=600, sr=sample_rate)
        f0 = f0[np.isfinite(f0)]
        f0 = f0[(f0 > 40) & (f0 < 700)]
    except Exception:
        f0 = np.asarray([], dtype=np.float32)
    if f0.size == 0:
        return np.zeros(4, dtype=np.float32)
    return np.asarray(
        [np.mean(f0), np.std(f0), np.percentile(f0, 25), np.percentile(f0, 75)],
        dtype=np.float32,
    )


def prosody_similarity(source: np.ndarray, converted: np.ndarray, sample_rate: int) -> float:
    duration = min(len(source), len(converted)) / float(sample_rate)
    if duration <= 0:
        return 0.0
    source = fit_audio_to_duration(source, duration, sample_rate)
    converted = fit_audio_to_duration(converted, duration, sample_rate)

    rms_score = trajectory_correlation(
        rms_trajectory(source, sample_rate),
        rms_trajectory(converted, sample_rate),
    )
    f0_score = trajectory_correlation(
        f0_trajectory(source, sample_rate),
        f0_trajectory(converted, sample_rate),
    )
    return clamp01(0.55 * rms_score + 0.45 * f0_score)


def speaker_prosody_score(
    source_full: np.ndarray,
    converted_dir: Path,
    segments: list[DiarizationSegment],
    sample_rate: int,
) -> float:
    scores = []
    for segment in segments:
        source_segment = slice_audio_window(source_full, segment.start, segment.end, sample_rate)
        converted_segment = load_converted_segment(converted_dir, segment, sample_rate)
        scores.append(prosody_similarity(source_segment, converted_segment, sample_rate))
    return mean_or_zero(scores)


def rms_trajectory(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    frame_length = max(512, int(sample_rate * 0.046))
    hop_length = max(128, frame_length // 4)
    rms = librosa.feature.rms(y=audio, frame_length=frame_length, hop_length=hop_length)[0]
    return smooth_trajectory(rms)


def f0_trajectory(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    try:
        f0 = librosa.yin(audio, fmin=50, fmax=600, sr=sample_rate)
        f0[~np.isfinite(f0)] = 0.0
        f0[(f0 < 40) | (f0 > 700)] = 0.0
        return smooth_trajectory(f0)
    except Exception:
        return np.zeros(1, dtype=np.float32)


def smooth_trajectory(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    if values.size < 3:
        return values
    window = min(9, values.size)
    kernel = np.ones(window, dtype=np.float32) / float(window)
    return np.convolve(values, kernel, mode="same")


def trajectory_correlation(a: np.ndarray, b: np.ndarray) -> float:
    length = min(a.size, b.size)
    if length < 3:
        return 0.0
    a = np.asarray(a[:length], dtype=np.float32)
    b = np.asarray(b[:length], dtype=np.float32)
    if float(np.std(a)) < 1e-6 or float(np.std(b)) < 1e-6:
        return 0.0
    corr = float(np.corrcoef(a, b)[0, 1])
    return clamp01((corr + 1.0) / 2.0)


def compute_block_sync(
    conversion_blocks: list[Any],
    converted_blocks_dir: Path,
    sample_rate: int,
) -> list[dict[str, Any]]:
    payload = []
    for block in conversion_blocks:
        block_audio_path = converted_blocks_dir / f"{block.block_id}.wav"
        if not block_audio_path.exists():
            continue
        audio = load_audio_mono(block_audio_path, sample_rate)
        converted_duration = len(audio) / float(sample_rate)
        expected_duration = max(0.001, float(block.padded_duration))
        payload.append(
            {
                "block_id": block.block_id,
                "speaker": block.speaker,
                "segment_count": len(block.segments),
                "expected_duration": round(expected_duration, 3),
                "converted_duration": round(converted_duration, 3),
                "duration_error_ms": round(abs(converted_duration - expected_duration) * 1000.0, 2),
            }
        )
    return payload


def compute_mix_quality(dubbed_audio: Path, sample_rate: int) -> dict[str, float]:
    audio = load_audio_mono(dubbed_audio, sample_rate)
    if audio.size == 0:
        return {"peak_dbfs": -120.0, "rms_dbfs": -120.0, "clipping_ratio": 0.0}
    peak = float(np.max(np.abs(audio)))
    rms = float(np.sqrt(np.mean(np.square(audio))))
    clipping = float(np.mean(np.abs(audio) >= 0.98))
    return {
        "peak_dbfs": round(amplitude_to_db(peak), 2),
        "rms_dbfs": round(amplitude_to_db(rms), 2),
        "clipping_ratio": round(clipping, 6),
    }


def summarize_metrics(
    speakers: list[dict[str, Any]],
    segments: list[dict[str, Any]],
    block_sync: list[dict[str, Any]],
    mix_quality: dict[str, float],
) -> dict[str, Any]:
    voice_match = mean_or_zero([item["after_similarity"] for item in speakers])
    before_match = mean_or_zero([item["before_similarity"] for item in speakers])
    gain = voice_match - before_match
    prosody = mean_or_zero([item["prosody_retention"] for item in segments])
    mean_duration_error = mean_or_zero([item["duration_error_ms"] for item in segments])
    sync_score = clamp01(1.0 - mean_duration_error / 250.0)
    block_error = mean_or_zero([item["duration_error_ms"] for item in block_sync])
    return {
        "voice_match": round(voice_match, 4),
        "before_voice_match": round(before_match, 4),
        "similarity_gain": round(gain, 4),
        "prosody_retention": round(prosody, 4),
        "timeline_sync": round(sync_score, 4),
        "mean_duration_error_ms": round(mean_duration_error, 2),
        "mean_block_drift_ms": round(block_error, 2),
        "clipping_ratio": mix_quality["clipping_ratio"],
        "peak_dbfs": mix_quality["peak_dbfs"],
    }


def cosine_similarity_01(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    length = min(a.size, b.size)
    if length == 0:
        return 0.0
    a = robust_zscore(a[:length])
    b = robust_zscore(b[:length])
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-8:
        return 0.0
    cosine = float(np.dot(a, b) / denom)
    return clamp01((cosine + 1.0) / 2.0)


def robust_zscore(values: np.ndarray) -> np.ndarray:
    values = np.nan_to_num(values.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    scale = float(np.std(values))
    if scale <= 1e-6:
        return values - float(np.mean(values))
    return (values - float(np.mean(values))) / scale


def amplitude_to_db(value: float) -> float:
    return 20.0 * math.log10(max(float(value), 1e-6))


def mean_or_zero(values: list[float]) -> float:
    finite = [float(value) for value in values if math.isfinite(float(value))]
    return float(np.mean(finite)) if finite else 0.0


def next_power_of_two(value: int) -> int:
    return 1 << (int(value) - 1).bit_length()


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))
