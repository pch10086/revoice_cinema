from __future__ import annotations

import sys
import threading
from datetime import datetime
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import soundfile as sf
import torch
import yaml


APP_ROOT = Path(__file__).resolve().parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

LOG_PATH = APP_ROOT / "outputs" / "revoice_app.log"


def _warm_up_librosa_audio() -> None:
    """Avoid SpeechBrain optional k2 lazy imports being triggered by librosa."""
    try:
        from librosa.core import audio as _audio  # noqa: F401
    except Exception:
        pass


_warm_up_librosa_audio()


def _drop_speechbrain_lazy_modules() -> None:
    removed: list[str] = []
    for module_name, module in list(sys.modules.items()):
        module_dict = getattr(module, "__dict__", {})
        target = module_dict.get("target")
        is_speechbrain_lazy = (
            module_name.startswith("speechbrain.")
            and type(module).__name__ == "LazyModule"
        )
        is_optional_dependency = target in {
            "speechbrain.integrations.k2_fsa",
            "speechbrain.integrations.nlp",
        }
        if is_speechbrain_lazy or is_optional_dependency:
            sys.modules.pop(module_name, None)
            removed.append(module_name)
    if removed:
        _log_event(f"Removed SpeechBrain lazy modules: {', '.join(removed)}")


def _log_event(message: str) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with LOG_PATH.open("a", encoding="utf-8") as handle:
        handle.write(f"[{timestamp}] {message}\n")


@dataclass(frozen=True)
class VCSettings:
    diffusion_steps: int = 20
    length_adjust: float = 1.0
    intelligibility_cfg_rate: float = 0.0
    similarity_cfg_rate: float = 0.7
    top_p: float = 0.9
    temperature: float = 1.0
    repetition_penalty: float = 1.0
    convert_style: bool = False
    anonymization_only: bool = False
    compile: bool = False
    ar_checkpoint_path: str | None = None
    cfm_checkpoint_path: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "diffusion_steps": self.diffusion_steps,
            "length_adjust": self.length_adjust,
            "intelligibility_cfg_rate": self.intelligibility_cfg_rate,
            "similarity_cfg_rate": self.similarity_cfg_rate,
            "top_p": self.top_p,
            "temperature": self.temperature,
            "repetition_penalty": self.repetition_penalty,
            "convert_style": self.convert_style,
            "anonymization_only": self.anonymization_only,
            "compile": self.compile,
            "ar_checkpoint_path": self.ar_checkpoint_path,
            "cfm_checkpoint_path": self.cfm_checkpoint_path,
        }


@dataclass(frozen=True)
class SegmentConversionJob:
    segment_id: str
    source_audio: Path
    reference_audio: Path
    output_audio: Path


class SeedVCBatchConverter:
    """Load Seed-VC v2 once and reuse it for segment conversion."""

    def __init__(
        self,
        config_path: str | Path | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        self.config_path = Path(config_path) if config_path else APP_ROOT / "configs/v2/vc_wrapper.yaml"
        self.device = device or self._detect_device()
        self.dtype = dtype or self._default_dtype(self.device)
        self._wrapper = None
        self._lock = threading.Lock()

    def load_once(self, settings: VCSettings | None = None) -> None:
        if self._wrapper is not None:
            return

        settings = settings or VCSettings()
        _drop_speechbrain_lazy_modules()
        _log_event(f"Loading Seed-VC wrapper on {self.device} with dtype {self.dtype}")
        from hydra.utils import instantiate
        from omegaconf import DictConfig

        cfg = DictConfig(yaml.safe_load(self.config_path.read_text(encoding="utf-8")))
        wrapper = instantiate(cfg)
        wrapper.load_checkpoints(
            ar_checkpoint_path=settings.ar_checkpoint_path,
            cfm_checkpoint_path=settings.cfm_checkpoint_path,
        )
        wrapper.to(self.device)
        wrapper.eval()
        wrapper.setup_ar_caches(max_batch_size=1, max_seq_len=4096, dtype=self.dtype, device=self.device)

        if settings.compile:
            torch._inductor.config.coordinate_descent_tuning = True
            torch._inductor.config.triton.unique_kernel_names = True
            if hasattr(torch._inductor.config, "fx_graph_cache"):
                torch._inductor.config.fx_graph_cache = True
            wrapper.compile_ar()

        self._wrapper = wrapper
        _log_event("Seed-VC wrapper loaded")

    def convert_segment(
        self,
        job: SegmentConversionJob,
        settings: VCSettings | None = None,
    ) -> Path:
        settings = settings or VCSettings()
        _drop_speechbrain_lazy_modules()
        self.load_once(settings)
        assert self._wrapper is not None

        job.output_audio.parent.mkdir(parents=True, exist_ok=True)
        _log_event(
            f"Converting {job.segment_id}: source={job.source_audio}, "
            f"reference={job.reference_audio}, convert_style={settings.convert_style}, "
            f"anonymization_only={settings.anonymization_only}"
        )
        with self._lock, torch.inference_mode():
            generator = self._wrapper.convert_voice_with_streaming(
                source_audio_path=str(job.source_audio),
                target_audio_path=str(job.reference_audio),
                diffusion_steps=settings.diffusion_steps,
                length_adjust=settings.length_adjust,
                intelligebility_cfg_rate=settings.intelligibility_cfg_rate,
                similarity_cfg_rate=settings.similarity_cfg_rate,
                top_p=settings.top_p,
                temperature=settings.temperature,
                repetition_penalty=settings.repetition_penalty,
                convert_style=settings.convert_style,
                anonymization_only=settings.anonymization_only,
                device=self.device,
                dtype=self.dtype,
                stream_output=True,
            )

            final_audio: tuple[int, np.ndarray] | None = None
            for _, full_audio in generator:
                if full_audio is not None:
                    final_audio = full_audio

        if final_audio is None:
            raise RuntimeError(f"Seed-VC produced no audio for {job.segment_id}.")

        sample_rate, audio = final_audio
        sf.write(str(job.output_audio), np.asarray(audio, dtype=np.float32), sample_rate)
        _log_event(f"Converted {job.segment_id}: output={job.output_audio}")
        return job.output_audio

    def convert_segments(
        self,
        jobs: list[SegmentConversionJob],
        settings: VCSettings | None = None,
        progress_callback: Callable[[int, int, SegmentConversionJob], None] | None = None,
    ) -> list[Path]:
        outputs: list[Path] = []
        total = len(jobs)
        for index, job in enumerate(jobs, start=1):
            if progress_callback:
                progress_callback(index, total, job)
            outputs.append(self.convert_segment(job, settings=settings))
        return outputs

    @staticmethod
    def _detect_device() -> torch.device:
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    @staticmethod
    def _default_dtype(device: torch.device) -> torch.dtype:
        if device.type in {"cuda", "mps"}:
            return torch.float16
        return torch.float32
