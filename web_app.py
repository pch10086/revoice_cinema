from __future__ import annotations

import json
import math
import os
import re
import shutil
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

import yaml
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.datastructures import UploadFile
import uvicorn

from mapping import (
    DiarizationSegment,
    TargetVoice,
    apply_segment_padding,
    postprocess_segments,
)
from pipeline import AnalysisResult, RevoicePipeline, load_config


BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "web"
CONFIG_PATH = BASE_DIR / "configs" / "revoice.yaml"
LOCAL_SECRETS_PATH = BASE_DIR / "configs" / "local_secrets.yaml"
CONFIG = load_config(CONFIG_PATH)
LOG_PATH = CONFIG.outputs_dir / "revoice_app.log"

_PIPELINE: RevoicePipeline | None = None
_PIPELINE_TOKEN: str | None = None

app = FastAPI(title="ReVoice Cinema")
app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")
app.mount("/outputs", StaticFiles(directory=CONFIG.outputs_dir), name="outputs")


def log_event(message: str) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with LOG_PATH.open("a", encoding="utf-8") as handle:
        handle.write(f"[{timestamp}] {message}\n")


def get_pipeline(hf_token: str | None = None) -> RevoicePipeline:
    global _PIPELINE, _PIPELINE_TOKEN
    token = hf_token.strip() if hf_token else _PIPELINE_TOKEN
    should_recreate = _PIPELINE is None or (
        hf_token is not None and token != _PIPELINE_TOKEN
    )
    if should_recreate:
        log_event("Creating RevoicePipeline for web app")
        _PIPELINE = RevoicePipeline(CONFIG, hf_token=token)
        _PIPELINE_TOKEN = token
    return _PIPELINE


@app.get("/")
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/analyze")
async def analyze(request: Request) -> dict[str, Any]:
    form = await request.form()
    upload = form.get("video")
    if not isinstance(upload, UploadFile) or not upload.filename:
        raise HTTPException(status_code=400, detail="Upload an mp4 or mov video first.")

    suffix = Path(upload.filename).suffix.lower()
    if suffix not in {".mp4", ".mov"}:
        raise HTTPException(status_code=400, detail="Only mp4 and mov videos are supported.")

    upload_dir = CONFIG.outputs_dir / "_uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    temp_video = upload_dir / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{safe_filename(upload.filename)}"

    try:
        await save_upload(upload, temp_video)
        pipeline = get_pipeline(str(form.get("hf_token") or "") or read_default_hf_token())
        analysis = pipeline.analyze_video(
            temp_video,
            num_speakers=optional_int(form.get("num_speakers")),
            min_speakers=optional_int(form.get("min_speakers")),
            max_speakers=optional_int(form.get("max_speakers")),
        )
    except Exception as exc:
        log_event(f"Web analysis failed: {exc}")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        temp_video.unlink(missing_ok=True)

    log_event(
        f"Web analysis complete: {analysis.job_id}, "
        f"{len(analysis.speakers)} speaker(s), {len(analysis.segments)} segment(s)"
    )
    return analysis_payload(analysis)


@app.post("/api/corrections")
async def apply_corrections(payload: dict[str, Any]) -> dict[str, Any]:
    analysis = load_analysis_for_job(str(payload.get("job_id") or ""))
    raw_segments = payload.get("segments")
    if not isinstance(raw_segments, list):
        raise HTTPException(status_code=400, detail="segments must be a list.")

    try:
        edited_segments = [
            segment_from_payload(item, index=index + 1, duration=analysis.duration)
            for index, item in enumerate(raw_segments)
        ]
        processed_segments = postprocess_segments(
            edited_segments,
            max_gap=CONFIG.merge_gap,
            min_duration=CONFIG.segment_min_duration,
        )
        processed_segments = apply_segment_padding(
            processed_segments,
            audio_duration=analysis.duration,
            padding=CONFIG.segment_padding,
        )
        updated = replace(analysis, segments=processed_segments)
        get_pipeline().save_analysis(updated)
    except Exception as exc:
        log_event(f"Web corrections failed: {exc}")
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    log_event(f"Web corrections applied: {updated.job_id}")
    return analysis_payload(updated)


@app.post("/api/generate")
async def generate(request: Request) -> dict[str, Any]:
    form = await request.form()
    analysis = load_analysis_for_job(str(form.get("job_id") or ""))

    try:
        role_names = json.loads(str(form.get("role_names") or "[]"))
        assignments = json.loads(str(form.get("assignments") or "{}"))
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail="Invalid role mapping JSON.") from exc

    if not isinstance(role_names, list) or not isinstance(assignments, dict):
        raise HTTPException(status_code=400, detail="Invalid role mapping payload.")
    render_mode = normalize_render_mode(str(form.get("render_mode") or "timbre"))
    vc_settings = build_vc_settings(render_mode)

    references_dir = analysis.job_dir / "references"
    references_dir.mkdir(parents=True, exist_ok=True)
    saved_references: dict[int, Path] = {}
    mapping: dict[str, TargetVoice] = {}

    for speaker in analysis.speakers:
        if speaker not in assignments:
            raise HTTPException(status_code=400, detail=f"Missing role assignment for {speaker}.")
        role_index = int(assignments[speaker])
        if role_index < 0 or role_index >= len(role_names):
            raise HTTPException(status_code=400, detail=f"Invalid role index for {speaker}.")
        reference_path = saved_references.get(role_index)
        if reference_path is None:
            upload = form.get(f"reference_{role_index}")
            if not isinstance(upload, UploadFile) or not upload.filename:
                raise HTTPException(
                    status_code=400,
                    detail=f"Missing reference audio for role {role_index + 1}.",
                )
            reference_path = references_dir / f"role_{role_index + 1}_{safe_filename(upload.filename)}"
            await save_upload(upload, reference_path)
            saved_references[role_index] = reference_path

        role_name = str(role_names[role_index] or f"Role {role_index + 1}").strip()
        mapping[speaker] = TargetVoice(
            speaker=speaker,
            role=role_name,
            reference_audio=reference_path,
        )

    try:
        result = get_pipeline().generate_video(
            analysis,
            mapping,
            vc_settings=vc_settings,
            render_mode=render_mode,
            progress_callback=lambda message, value: log_event(
                f"Web progress {value:.2f}: {message}; render_mode={render_mode}"
            ),
        )
    except Exception as exc:
        log_event(f"Web generation failed: {exc}")
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    log_event(f"Web generation complete: {result.final_video}")
    metrics = read_metrics(result.metrics_path) if result.metrics_path else {}
    return {
        "job_id": result.job_id,
        "final_video": output_url(result.final_video),
        "dubbed_audio": output_url(result.dubbed_audio),
        "converted_vocals": output_url(result.converted_vocals) if result.converted_vocals else "",
        "download": output_url(result.final_video),
        "render_mode": render_mode,
        "metrics": metrics,
    }


@app.get("/api/metrics/{job_id}")
def metrics(job_id: str) -> dict[str, Any]:
    analysis = load_analysis_for_job(job_id)
    metrics_path = analysis.job_dir / "metrics.json"
    if not metrics_path.exists():
        raise HTTPException(status_code=404, detail=f"Metrics not found for job: {job_id}")
    return read_metrics(metrics_path)


async def save_upload(upload: UploadFile, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as handle:
        shutil.copyfileobj(upload.file, handle)
    return output_path


def load_analysis_for_job(job_id: str) -> AnalysisResult:
    if not job_id:
        raise HTTPException(status_code=400, detail="Missing job_id.")

    outputs_root = CONFIG.outputs_dir.resolve()
    job_dir = (outputs_root / job_id).resolve()
    if outputs_root != job_dir and outputs_root not in job_dir.parents:
        raise HTTPException(status_code=400, detail="Invalid job_id.")
    if not (job_dir / "analysis.json").exists():
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
    return get_pipeline().load_analysis(job_dir)


def analysis_payload(analysis: AnalysisResult) -> dict[str, Any]:
    return {
        "job_id": analysis.job_id,
        "duration": round(analysis.duration, 3),
        "source_video": output_url(analysis.source_video),
        "speakers": analysis.speakers,
        "stats": [
            {
                "speaker": stat.speaker,
                "duration": round(stat.duration, 3),
                "segments": stat.segment_count,
            }
            for stat in analysis.stats
        ],
        "segments": [segment_payload(segment) for segment in analysis.segments],
        "preprocessing": {
            "enabled": analysis.preprocessing_enabled,
            "engine": analysis.preprocessing_engine,
            "message": analysis.preprocessing_message,
            "background_audio": (
                output_url(analysis.background_audio) if analysis.background_audio else ""
            ),
        },
        "settings": {
            "segment_min_duration": CONFIG.segment_min_duration,
            "segment_padding": CONFIG.segment_padding,
            "conversion_merge_gap": CONFIG.conversion_merge_gap,
            "conversion_max_block_duration": CONFIG.conversion_max_block_duration,
            "default_render_mode": "performance" if CONFIG.vc.convert_style else "timbre",
            "max_ui_speakers": CONFIG.max_ui_speakers,
        },
    }


def normalize_render_mode(value: str) -> str:
    mode = value.strip().lower()
    if mode in {"performance", "style", "emotion", "accent", "style_emotion_accent"}:
        return "performance"
    if mode in {"timbre", "voice", "voice_only"}:
        return "timbre"
    raise HTTPException(status_code=400, detail=f"Unsupported render mode: {value}")


def build_vc_settings(render_mode: str):
    convert_style = render_mode == "performance"
    return replace(
        CONFIG.vc,
        convert_style=convert_style,
        anonymization_only=False,
    )


def segment_payload(segment: DiarizationSegment) -> dict[str, Any]:
    return {
        "segment_id": segment.segment_id,
        "speaker": segment.speaker,
        "start": round(segment.start, 3),
        "end": round(segment.end, 3),
        "duration": round(segment.duration, 3),
        "padded_start": round(segment.padded_start, 3),
        "padded_end": round(segment.padded_end, 3),
    }


def segment_from_payload(payload: Any, index: int, duration: float) -> DiarizationSegment:
    if not isinstance(payload, dict):
        raise ValueError(f"Segment row {index} is invalid.")

    speaker = normalize_speaker_name(payload.get("speaker"))
    start = parse_seconds(payload.get("start"), field="start", index=index)
    end = parse_seconds(payload.get("end"), field="end", index=index)
    start = max(0.0, min(start, duration))
    end = max(0.0, min(end, duration))
    if end <= start:
        raise ValueError(f"Segment row {index} has invalid time range.")

    return DiarizationSegment(
        segment_id=str(payload.get("segment_id") or f"segment_{index:04d}"),
        speaker=speaker,
        start=start,
        end=end,
        source_speaker=speaker,
    )


def parse_seconds(value: Any, field: str, index: int) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Segment row {index} has invalid {field}.") from exc
    if not math.isfinite(number):
        raise ValueError(f"Segment row {index} has invalid {field}.")
    return number


def normalize_speaker_name(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        raise ValueError("Speaker cannot be empty.")
    speaker_match = re.fullmatch(r"speaker\s*([A-Za-z]+)", text, flags=re.IGNORECASE)
    short_match = re.fullmatch(r"[A-Za-z]{1,2}", text)
    if speaker_match:
        return f"Speaker {speaker_match.group(1).upper()}"
    if short_match:
        return f"Speaker {text.upper()}"
    return text


def optional_int(value: Any) -> int | None:
    if value in (None, "", "0"):
        return None
    number = int(float(value))
    return number if number > 0 else None


def read_default_hf_token() -> str | None:
    if not LOCAL_SECRETS_PATH.exists():
        return None
    raw = yaml.safe_load(LOCAL_SECRETS_PATH.read_text(encoding="utf-8")) or {}
    token = str(raw.get("hf_token") or "").strip()
    return token or None


def safe_filename(filename: str) -> str:
    name = Path(filename).name.strip() or "upload"
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name)


def output_url(path: Path) -> str:
    resolved_root = CONFIG.outputs_dir.resolve()
    resolved_path = path.resolve()
    try:
        relative = resolved_path.relative_to(resolved_root).as_posix()
    except ValueError:
        return ""
    return f"/outputs/{quote(relative, safe='/')}"


def read_metrics(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    log_event("Launching FastAPI web app")
    port = int(os.environ.get("REVOICE_PORT", "7861"))
    uvicorn.run("web_app:app", host="127.0.0.1", port=port, reload=False)
