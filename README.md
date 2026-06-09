# ReVoice Cinema Full

ReVoice Cinema Full is a standalone course-demo system built around Seed-VC V2.
It lets a user upload a video, detect speakers, map speakers to role reference
voices, generate converted speech, remix the converted vocals with the original
background, and mux the result back into a final video.

## What Is Included

- FastAPI web app: `web_app.py`
- Frontend: `web/`
- Re-dubbing pipeline: `pipeline.py`
- Speaker diarization wrapper: `diarization.py`
- Audio/video utilities: `audio_preprocess.py`, `video_utils.py`
- Seed-VC batch converter: `vc_converter.py`
- Copied Seed-VC core dependencies: `modules/`, `configs/v2/`, `hf_utils.py`
- Local runtime config: `configs/revoice.yaml`

## Run

Use the existing conda environment:

```powershell
conda activate seed-vc
cd "E:\桌面\大三下\语音信号处理\seed-vc\revoice_cinema_full"
python .\web_app.py
```

Then open:

```text
http://127.0.0.1:7861
```

To run on another port:

```powershell
$env:REVOICE_PORT="7862"
python .\web_app.py
```

## Main Workflow

1. Upload an mp4 or mov video.
2. Click `Analyze Speakers`.
3. Check or edit the diarization timeline.
4. Upload reference audio for each target role.
5. Map detected speakers to roles.
6. Choose rendering mode:
   - `Timbre`: stable voice conversion.
   - `Performance`: enables Seed-VC V2 style/emotion/accent conversion.
7. Click `Generate`.

## Quantitative Evaluation

After generation, the app creates `metrics.json` in the job output directory and
shows an `Evaluation` panel in the web UI.

Current metrics include:

- `Voice Match`: acoustic timbre similarity between converted speech and the
  assigned role reference.
- `Similarity Gain`: converted-target similarity minus source-target
  similarity.
- `Prosody`: RMS/F0 trajectory correlation between source and converted speech.
- `Timeline Sync`: duration consistency after segment reconstruction.
- `Role Similarity Matrix`: speaker-to-role similarity heatmap.

These metrics are objective proxy indicators. They are useful for showing
relative improvement before and after conversion, but they do not replace human
listening tests.

## Important Config

Edit `configs/revoice.yaml`:

```yaml
conversion_merge_gap: 2.0
conversion_max_block_duration: 12.0

vc:
  diffusion_steps: 30
  intelligibility_cfg_rate: 0.7
  similarity_cfg_rate: 0.85
  convert_style: false
```

The frontend rendering switch overrides `convert_style` per generation request,
so the YAML default can stay conservative.

## HuggingFace Token

If needed, place a local token in:

```text
configs/local_secrets.yaml
```

with:

```yaml
hf_token: your_token_here
```

This file is ignored by git.

## Smoke Test

```powershell
python .\tests\smoke_test.py
```

The smoke test checks imports, configuration, conversion-block grouping, and
rendering-mode settings without loading the full Seed-VC model.
