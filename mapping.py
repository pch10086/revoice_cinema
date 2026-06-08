from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable


def _optional_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


@dataclass(frozen=True)
class DiarizationSegment:
    """A single speaker-labeled time span."""

    segment_id: str
    speaker: str
    start: float
    end: float
    source_speaker: str | None = None
    cut_start: float | None = None
    cut_end: float | None = None

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    @property
    def padded_start(self) -> float:
        return self.cut_start if self.cut_start is not None else self.start

    @property
    def padded_end(self) -> float:
        return self.cut_end if self.cut_end is not None else self.end

    @property
    def padded_duration(self) -> float:
        return max(0.0, self.padded_end - self.padded_start)

    @property
    def leading_padding(self) -> float:
        return max(0.0, self.start - self.padded_start)

    @property
    def trailing_padding(self) -> float:
        return max(0.0, self.padded_end - self.end)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["duration"] = self.duration
        data["padded_duration"] = self.padded_duration
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DiarizationSegment":
        return cls(
            segment_id=str(data["segment_id"]),
            speaker=str(data["speaker"]),
            start=float(data["start"]),
            end=float(data["end"]),
            source_speaker=data.get("source_speaker"),
            cut_start=_optional_float(data.get("cut_start")),
            cut_end=_optional_float(data.get("cut_end")),
        )


@dataclass(frozen=True)
class SpeakerStats:
    """Aggregate speaker activity shown in the UI."""

    speaker: str
    duration: float
    segment_count: int

    def to_row(self) -> list[Any]:
        return [self.speaker, round(self.duration, 2), self.segment_count]


@dataclass(frozen=True)
class TargetVoice:
    """Reference voice assigned to a detected speaker."""

    speaker: str
    role: str
    reference_audio: Path

    def to_dict(self) -> dict[str, str]:
        return {
            "speaker": self.speaker,
            "role": self.role,
            "reference_audio": str(self.reference_audio),
        }


def speaker_label(index: int) -> str:
    """Return display labels like 'Speaker A', 'Speaker B', ..."""
    if index < 0:
        raise ValueError("index must be non-negative")
    letters = []
    value = index
    while True:
        letters.append(chr(ord("A") + (value % 26)))
        value = value // 26 - 1
        if value < 0:
            break
    return f"Speaker {''.join(reversed(letters))}"


def speaker_sort_key(label: str) -> tuple[int, str]:
    suffix = label.replace("Speaker", "").strip()
    if suffix.isalpha():
        value = 0
        for char in suffix:
            value = value * 26 + (ord(char.upper()) - ord("A") + 1)
        return value, label
    return 10_000, label


def relabel_segments(
    segments: Iterable[DiarizationSegment],
) -> list[DiarizationSegment]:
    """Map model speaker labels to stable user-facing labels."""
    label_map: dict[str, str] = {}
    relabeled: list[DiarizationSegment] = []

    for segment in sorted(segments, key=lambda item: (item.start, item.end)):
        raw_label = segment.source_speaker or segment.speaker
        if raw_label not in label_map:
            label_map[raw_label] = speaker_label(len(label_map))
        relabeled.append(
            DiarizationSegment(
                segment_id=segment.segment_id,
                speaker=label_map[raw_label],
                start=segment.start,
                end=segment.end,
                source_speaker=raw_label,
            )
        )
    return relabeled


def merge_adjacent_segments(
    segments: Iterable[DiarizationSegment],
    max_gap: float = 0.20,
    min_duration: float = 0.15,
) -> list[DiarizationSegment]:
    """Merge nearby spans from the same speaker and drop tiny fragments."""
    ordered = [
        segment
        for segment in sorted(segments, key=lambda item: (item.start, item.end))
        if segment.duration >= min_duration
    ]
    if not ordered:
        return []

    merged: list[DiarizationSegment] = []
    current = ordered[0]

    for segment in ordered[1:]:
        same_speaker = segment.speaker == current.speaker
        close_enough = segment.start - current.end <= max_gap
        if same_speaker and close_enough:
            current = DiarizationSegment(
                segment_id=current.segment_id,
                speaker=current.speaker,
                start=current.start,
                end=max(current.end, segment.end),
                source_speaker=current.source_speaker,
            )
            continue
        merged.append(current)
        current = segment

    merged.append(current)
    return [
        DiarizationSegment(
            segment_id=f"segment_{index + 1:04d}",
            speaker=segment.speaker,
            start=segment.start,
            end=segment.end,
            source_speaker=segment.source_speaker,
        )
        for index, segment in enumerate(merged)
    ]


def postprocess_segments(
    segments: Iterable[DiarizationSegment],
    max_gap: float = 0.20,
    min_duration: float = 0.50,
) -> list[DiarizationSegment]:
    """Clean diarization spans for VC: resolve overlaps and absorb tiny fragments."""
    cleaned = _basic_clean_segments(segments)
    if not cleaned:
        return []

    cleaned = _resolve_overlaps(cleaned)
    cleaned = _merge_same_speaker(cleaned, max_gap=max_gap)
    cleaned = _absorb_short_segments(cleaned, min_duration=min_duration, max_gap=max_gap)
    cleaned = _merge_same_speaker(cleaned, max_gap=max_gap)
    return renumber_segments(cleaned)


def apply_segment_padding(
    segments: Iterable[DiarizationSegment],
    audio_duration: float,
    padding: float = 0.12,
) -> list[DiarizationSegment]:
    """Add source-audio context without changing timeline placement."""
    if padding <= 0:
        return [
            DiarizationSegment(
                segment_id=segment.segment_id,
                speaker=segment.speaker,
                start=segment.start,
                end=segment.end,
                source_speaker=segment.source_speaker,
                cut_start=segment.start,
                cut_end=segment.end,
            )
            for segment in segments
        ]

    duration = max(0.0, audio_duration)
    padded: list[DiarizationSegment] = []
    for segment in segments:
        padded.append(
            DiarizationSegment(
                segment_id=segment.segment_id,
                speaker=segment.speaker,
                start=segment.start,
                end=segment.end,
                source_speaker=segment.source_speaker,
                cut_start=max(0.0, segment.start - padding),
                cut_end=min(duration, segment.end + padding) if duration else segment.end + padding,
            )
        )
    return padded


def renumber_segments(
    segments: Iterable[DiarizationSegment],
) -> list[DiarizationSegment]:
    ordered = _basic_clean_segments(segments)
    return [
        DiarizationSegment(
            segment_id=f"segment_{index + 1:04d}",
            speaker=segment.speaker,
            start=segment.start,
            end=segment.end,
            source_speaker=segment.source_speaker,
            cut_start=segment.cut_start,
            cut_end=segment.cut_end,
        )
        for index, segment in enumerate(ordered)
    ]


def _basic_clean_segments(
    segments: Iterable[DiarizationSegment],
) -> list[DiarizationSegment]:
    cleaned: list[DiarizationSegment] = []
    for segment in sorted(segments, key=lambda item: (item.start, item.end, item.speaker)):
        start = max(0.0, float(segment.start))
        end = max(0.0, float(segment.end))
        if end <= start:
            continue
        cleaned.append(
            DiarizationSegment(
                segment_id=segment.segment_id,
                speaker=segment.speaker.strip() or "Speaker A",
                start=start,
                end=end,
                source_speaker=segment.source_speaker,
                cut_start=segment.cut_start,
                cut_end=segment.cut_end,
            )
        )
    return cleaned


def _resolve_overlaps(
    segments: list[DiarizationSegment],
) -> list[DiarizationSegment]:
    if not segments:
        return []

    resolved: list[DiarizationSegment] = [segments[0]]
    for segment in segments[1:]:
        previous = resolved[-1]
        if segment.start >= previous.end:
            resolved.append(segment)
            continue

        if segment.speaker == previous.speaker:
            resolved[-1] = DiarizationSegment(
                segment_id=previous.segment_id,
                speaker=previous.speaker,
                start=previous.start,
                end=max(previous.end, segment.end),
                source_speaker=previous.source_speaker,
            )
            continue

        overlap_end = min(previous.end, segment.end)
        midpoint = (segment.start + overlap_end) / 2.0
        previous_end = max(previous.start, midpoint)
        segment_start = min(segment.end, midpoint)
        previous_tail = None
        if previous.end > segment.end:
            previous_tail = DiarizationSegment(
                segment_id=previous.segment_id,
                speaker=previous.speaker,
                start=segment.end,
                end=previous.end,
                source_speaker=previous.source_speaker,
            )

        resolved[-1] = DiarizationSegment(
            segment_id=previous.segment_id,
            speaker=previous.speaker,
            start=previous.start,
            end=previous_end,
            source_speaker=previous.source_speaker,
        )
        if segment.end > segment_start:
            resolved.append(
                DiarizationSegment(
                    segment_id=segment.segment_id,
                    speaker=segment.speaker,
                    start=segment_start,
                    end=segment.end,
                    source_speaker=segment.source_speaker,
                )
            )
        if previous_tail is not None:
            resolved.append(previous_tail)
    return _basic_clean_segments(resolved)


def _merge_same_speaker(
    segments: list[DiarizationSegment],
    max_gap: float,
) -> list[DiarizationSegment]:
    ordered = _basic_clean_segments(segments)
    if not ordered:
        return []

    merged: list[DiarizationSegment] = []
    current = ordered[0]
    for segment in ordered[1:]:
        if segment.speaker == current.speaker and segment.start - current.end <= max_gap:
            current = DiarizationSegment(
                segment_id=current.segment_id,
                speaker=current.speaker,
                start=current.start,
                end=max(current.end, segment.end),
                source_speaker=current.source_speaker,
            )
            continue
        merged.append(current)
        current = segment

    merged.append(current)
    return merged


def _absorb_short_segments(
    segments: list[DiarizationSegment],
    min_duration: float,
    max_gap: float,
) -> list[DiarizationSegment]:
    if min_duration <= 0:
        return segments

    working = _basic_clean_segments(segments)
    index = 0
    while index < len(working):
        segment = working[index]
        if segment.duration >= min_duration or len(working) == 1:
            index += 1
            continue

        neighbor_index = _choose_absorb_neighbor(working, index, max_gap=max_gap)
        if neighbor_index is None:
            working.pop(index)
            continue

        neighbor = working[neighbor_index]
        absorbed = DiarizationSegment(
            segment_id=neighbor.segment_id,
            speaker=neighbor.speaker,
            start=min(neighbor.start, segment.start),
            end=max(neighbor.end, segment.end),
            source_speaker=neighbor.source_speaker,
        )
        working[neighbor_index] = absorbed
        working.pop(index)
        working = _merge_same_speaker(working, max_gap=max_gap)
        index = max(0, min(index, len(working) - 1))

    return working


def _choose_absorb_neighbor(
    segments: list[DiarizationSegment],
    index: int,
    max_gap: float,
) -> int | None:
    segment = segments[index]
    candidates: list[tuple[int, int, float, float]] = []

    if index > 0:
        previous = segments[index - 1]
        gap = max(0.0, segment.start - previous.end)
        if previous.speaker == segment.speaker or gap <= max_gap:
            candidates.append(
                (0 if previous.speaker == segment.speaker else 1, index - 1, gap, -previous.duration)
            )

    if index + 1 < len(segments):
        following = segments[index + 1]
        gap = max(0.0, following.start - segment.end)
        if following.speaker == segment.speaker or gap <= max_gap:
            candidates.append(
                (0 if following.speaker == segment.speaker else 1, index + 1, gap, -following.duration)
            )

    if not candidates:
        return None
    candidates.sort()
    return candidates[0][1]


def speaker_ids(segments: Iterable[DiarizationSegment]) -> list[str]:
    speakers = {segment.speaker for segment in segments}
    return sorted(speakers, key=speaker_sort_key)


def speaker_statistics(
    segments: Iterable[DiarizationSegment],
) -> list[SpeakerStats]:
    totals: dict[str, float] = {}
    counts: dict[str, int] = {}

    for segment in segments:
        totals[segment.speaker] = totals.get(segment.speaker, 0.0) + segment.duration
        counts[segment.speaker] = counts.get(segment.speaker, 0) + 1

    return [
        SpeakerStats(speaker=speaker, duration=totals[speaker], segment_count=counts[speaker])
        for speaker in sorted(totals, key=speaker_sort_key)
    ]


def save_segments(path: str | Path, segments: Iterable[DiarizationSegment]) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = [segment.to_dict() for segment in segments]
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path


def load_segments(path: str | Path) -> list[DiarizationSegment]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("Diarization JSON must contain a list of segments.")
    return [DiarizationSegment.from_dict(item) for item in payload]


def save_mapping(path: str | Path, mapping: dict[str, TargetVoice]) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {speaker: target.to_dict() for speaker, target in mapping.items()}
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return output_path


def validate_mapping(
    mapping: dict[str, TargetVoice],
    required_speakers: Iterable[str],
) -> None:
    missing = [speaker for speaker in required_speakers if speaker not in mapping]
    if missing:
        raise ValueError(f"Missing target voice mapping for: {', '.join(missing)}")

    for speaker, target in mapping.items():
        if not target.role.strip():
            raise ValueError(f"{speaker} has an empty target role name.")
        if not target.reference_audio.exists():
            raise FileNotFoundError(
                f"Reference audio for {speaker} does not exist: {target.reference_audio}"
            )
