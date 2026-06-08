from __future__ import annotations

import sys
from pathlib import Path


APP_ROOT = Path(__file__).resolve().parents[1]
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))


def test_config_loads() -> None:
    from pipeline import load_config

    config = load_config(APP_ROOT / "configs" / "revoice.yaml")
    assert config.outputs_dir == APP_ROOT / "outputs"
    assert config.pyannote_pipeline
    assert config.conversion_merge_gap > 0


def test_conversion_blocks_merge_same_speaker() -> None:
    from mapping import DiarizationSegment
    from pipeline import build_conversion_blocks

    segments = [
        DiarizationSegment("segment_0001", "Speaker A", 0.0, 1.0, cut_start=0.0, cut_end=1.1),
        DiarizationSegment("segment_0002", "Speaker A", 1.6, 2.4, cut_start=1.5, cut_end=2.5),
        DiarizationSegment("segment_0003", "Speaker B", 2.6, 3.2, cut_start=2.5, cut_end=3.3),
    ]
    blocks = build_conversion_blocks(segments, max_gap=2.0, max_duration=12.0)
    assert len(blocks) == 2
    assert [segment.segment_id for segment in blocks[0].segments] == [
        "segment_0001",
        "segment_0002",
    ]
    assert blocks[1].speaker == "Speaker B"


def test_render_modes_toggle_style_conversion() -> None:
    from web_app import build_vc_settings, normalize_render_mode

    timbre = build_vc_settings(normalize_render_mode("timbre"))
    performance = build_vc_settings(normalize_render_mode("performance"))
    assert timbre.convert_style is False
    assert performance.convert_style is True
    assert performance.anonymization_only is False


def test_fastapi_app_imports() -> None:
    from web_app import app

    routes = {route.path for route in app.routes}
    assert "/api/health" in routes
    assert "/api/analyze" in routes
    assert "/api/generate" in routes


def main() -> None:
    tests = [
        test_config_loads,
        test_conversion_blocks_merge_same_speaker,
        test_render_modes_toggle_style_conversion,
        test_fastapi_app_imports,
    ]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")


if __name__ == "__main__":
    main()
