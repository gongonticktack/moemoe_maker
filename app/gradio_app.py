#!/usr/bin/env python3
"""moemoe_maker: Gradio web UI for Irodori-TTS v5.

The page collects plain values, and three small functions turn them into what the runtime
takes: :func:`build_runtime_key`, :func:`build_request` and :class:`CheckpointTraits` (what
the loaded checkpoint supports, which decides the controls that are shown). Requests are
checked by the runtime alone; its error messages are shown as they are.

Controls are registered under a name. A control named after a ``RuntimeKey`` or
``SamplingRequest`` field sets that field and starts at the field's default.
"""

from __future__ import annotations

import argparse
import csv
import functools
import json
import math
import os
from collections.abc import Callable, Mapping
from dataclasses import MISSING, dataclass, fields
from datetime import datetime
from pathlib import Path
from typing import Any

import gradio as gr

from irodori_tts.checkpoint import meanflow_supports_voice_caption
from irodori_tts.codec import FRAMES_PER_SECOND
from irodori_tts.config import SamplingConfig
from irodori_tts.devices import RUNTIME_PRECISIONS
from irodori_tts.inference_runtime import (
    InferenceRuntime,
    RuntimeKey,
    SamplingRequest,
    SamplingResult,
    clear_cached_runtime,
    default_runtime_device,
    download_hf_checkpoint,
    get_cached_runtime,
    list_available_runtime_devices,
    list_available_runtime_precisions,
    save_wav,
)
from irodori_tts.request import (
    DEFAULT_MEANFLOW_STEPS,
    DEFAULT_RF_STEPS,
    DEFAULT_SPEAKER_KV_MIN_T,
)

DEFAULT_HF_CHECKPOINT = "Aratako/Irodori-TTS-v5-Small"
MAX_CANDIDATES = 32
AUDIO_COLUMNS = 4
# Where the manual-length slider starts, in seconds.
INITIAL_MANUAL_SECONDS = 10.0
# Queue group of the actions that use or replace the cached runtime.
RUNTIME_CONCURRENCY_ID = "runtime"

SPEAKER_NONE = "none"
SPEAKER_VOICE_CAPTION = "voice_caption"
SPEAKER_REFERENCE = "reference"
SPEAKER_EMBEDDING = "embedding"
SPEAKER_SOURCE_CHOICES = [
    ("なし", SPEAKER_NONE),
    ("声の説明", SPEAKER_VOICE_CAPTION),
    ("参照音声", SPEAKER_REFERENCE),
    ("話者埋め込みファイル", SPEAKER_EMBEDDING),
]

DURATION_AUTO = "auto"
DURATION_MANUAL = "manual"
DURATION_MODE_CHOICES = [
    ("自動（Duration Predictor）", DURATION_AUTO),
    ("手動", DURATION_MANUAL),
]

SCOPED_TAGS = ("whisper", "emphasis", "soft", "fast", "slow", "stress", "forceful")
TEXT_ELEM_ID = "irodori-text"
# Gradio's waveform defaults to orange; keep it in the pink/violet theme.
WAVEFORM_OPTIONS = gr.WaveformOptions(
    waveform_color="#fa58b6", waveform_progress_color="#ffd3ea"
)

KEY_DEFAULTS = {f.name: f.default for f in fields(RuntimeKey) if f.default is not MISSING}
REQUEST_DEFAULTS = {f.name: f.default for f in fields(SamplingRequest) if f.default is not MISSING}

# Request fields that a control of the same name sets directly.
MF_ONLY_FIELDS = ("mf_cuda_graph",)
RF_ONLY_FIELDS = (
    "rf_cuda_graph",
    "cfg_guidance_mode",
    "cfg_scale_text",
    "cfg_scale_speaker",
    "cfg_scale_voice",
    "cfg_scale_style",
    "cfg_scale_tag",
    "cfg_min_t",
    "cfg_max_t",
    "cfg_min_t_voice",
    "cfg_min_t_style",
    "cfg_min_t_tag",
    "truncation_factor",
    "rescale_k",
    "rescale_sigma",
    "speaker_kv_scale",
    "speaker_kv_min_t",
    "speaker_kv_max_layers",
    "speaker_uncond_mode",
    "t_schedule_mode",
    "sway_coeff",
)
COMMON_FIELDS = (
    "style_caption",
    "lora_adapter",
    "duration_scale",
    "split_long_text",
    "max_seconds",
    "num_steps",
    "num_candidates",
    "context_kv_cache",
    "max_text_len",
    "max_voice_len",
    "max_style_len",
    "decode_mode",
    "trim_tail",
    "tail_window_size",
    "tail_std_threshold",
    "tail_mean_threshold",
)
REFERENCE_FIELDS = ("ref_normalize_db", "ref_ensure_max", "max_ref_seconds")
# Fields typed into a text box that may stay blank, with the label an error names them by.
OPTIONAL_INT_FIELDS = {
    "num_steps": "Sampling steps",
    "speaker_kv_max_layers": "Speaker K/V scaling layers",
    "max_text_len": "Max text tokens",
    "max_voice_len": "Max voice caption tokens",
    "max_style_len": "Max style caption tokens",
}
OPTIONAL_FLOAT_FIELDS = {
    "truncation_factor": "Noise truncation factor",
    "rescale_k": "Score rescaling k",
    "rescale_sigma": "Score rescaling sigma",
    "speaker_kv_scale": "Speaker K/V scale",
    "speaker_kv_min_t": "Speaker K/V scaling down to t",
    "max_ref_seconds": "Max reference seconds",
    "max_seconds": "Max seconds",
}
KEY_FIELDS = tuple(f.name for f in fields(RuntimeKey) if f.name != "checkpoint")

Values = Mapping[str, Any]


# --------------------------------------------------------------- UI values -> runtime inputs


def _blank_to_none(value: Any) -> Any:
    """An empty or whitespace-only text box means "not set"."""
    if isinstance(value, str) and not value.strip():
        return None
    return value


def _optional_int(value: Any, label: str) -> int | None:
    """The integer typed into a text box, or None if it is blank. (Seeds are 63-bit, more
    than a browser number input holds exactly, so they travel as text.)"""
    value = _blank_to_none(value)
    if value is None:
        return None
    try:
        return int(str(value).strip())
    except ValueError as exc:
        raise ValueError(f"{label} must be an integer or blank, got {value!r}") from exc


def _uploaded_paths(files: Any) -> list[str]:
    """Local paths of a file upload: none, one or several files."""
    if files is None:
        return []
    if not isinstance(files, (list, tuple)):
        files = [files]
    return [str(getattr(item, "name", item)) for item in files if item]


def resolve_checkpoint_path(checkpoint: str) -> str:
    """The local file of ``checkpoint``: a ``.safetensors`` / ``.pt`` path as it is, anything
    else downloaded as a Hugging Face repo id (``owner/repo`` or ``owner/repo/subfolder``)."""
    source = str(checkpoint or "").strip()
    if not source:
        raise ValueError("Enter a checkpoint path or a Hugging Face repo id.")
    if Path(source).suffix.lower() in {".pt", ".safetensors"}:
        path = Path(source).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        return str(path)
    return download_hf_checkpoint(source)


def _optional_float(value: Any, label: str) -> float | None:
    """The number typed into a text box, or None if it is blank."""
    value = _blank_to_none(value)
    if value is None:
        return None
    try:
        number = float(str(value).strip())
    except ValueError as exc:
        raise ValueError(f"{label} must be a number or blank, got {value!r}") from exc
    if not math.isfinite(number):
        raise ValueError(f"{label} must be a finite number or blank, got {value!r}")
    return number


def _setting(values: Values, name: str) -> Any:
    """The value of the control ``name`` as the request field of that name takes it."""
    if name in OPTIONAL_INT_FIELDS:
        return _optional_int(values[name], OPTIONAL_INT_FIELDS[name])
    if name in OPTIONAL_FLOAT_FIELDS:
        return _optional_float(values[name], OPTIONAL_FLOAT_FIELDS[name])
    return _blank_to_none(values[name])


def build_runtime_key(values: Values, *, checkpoint_path: str) -> RuntimeKey:
    """The runtime key the model controls describe, for an already resolved checkpoint."""
    return RuntimeKey(checkpoint=checkpoint_path, **{name: values[name] for name in KEY_FIELDS})


def _speaker_fields(values: Values) -> dict[str, Any]:
    """The request fields of the selected speaker source. Inputs left in the panels of the
    other sources are not sent, so a request never names two sources."""
    source = values["speaker_source"]
    if source == SPEAKER_VOICE_CAPTION:
        return {"voice_caption": _blank_to_none(values["voice_caption"])}
    if source == SPEAKER_REFERENCE:
        settings = {name: _setting(values, name) for name in REFERENCE_FIELDS}
        return {"ref_wavs": _uploaded_paths(values["ref_wavs"]) or None, **settings}
    if source == SPEAKER_EMBEDDING:
        paths = _uploaded_paths(values["ref_embed"])
        return {"ref_embed": paths[0] if paths else None}
    return {}


def _continuation_fields(values: Values) -> dict[str, Any]:
    if not values["continuation_enabled"]:
        return {}
    return {
        "original_text": _blank_to_none(values["original_text"]),
        "continuation_wav": _blank_to_none(values["continuation_wav"]),
    }


def build_request(values: Values, *, is_meanflow: bool = False) -> SamplingRequest:
    """The request the page describes.

    A MeanFlow checkpoint has its guidance distilled in, so the RF-only controls (hidden
    for it) are left out and keep their defaults.
    """
    names = COMMON_FIELDS + (MF_ONLY_FIELDS if is_meanflow else RF_ONLY_FIELDS)
    settings = {name: _setting(values, name) for name in names}
    manual = values["duration_mode"] == DURATION_MANUAL
    return SamplingRequest(
        text=str(values["text"] or ""),
        seed=_optional_int(values["seed"], "Seed"),
        seconds=values["seconds"] if manual else None,
        **_speaker_fields(values),
        **_continuation_fields(values),
        **settings,
    )


# ------------------------------------------------------------------- what a checkpoint offers


@dataclass(frozen=True)
class CheckpointTraits:
    """What the page needs to know about the loaded checkpoint to show the right controls."""

    is_meanflow: bool = False
    supports_voice_caption: bool = True
    has_duration_predictor: bool = True
    # Longest audio of one generation, in seconds.
    max_seconds: float = SamplingConfig.max_clip_frames / FRAMES_PER_SECOND

    @classmethod
    def of(cls, runtime: InferenceRuntime) -> CheckpointTraits:
        return cls(
            is_meanflow=runtime.is_meanflow,
            supports_voice_caption=meanflow_supports_voice_caption(
                runtime.model_cfg, runtime.train_cfg
            ),
            has_duration_predictor=bool(runtime.model_cfg.use_duration_predictor),
            max_seconds=runtime.defaults.max_clip_frames / FRAMES_PER_SECOND,
        )

    @property
    def default_steps(self) -> int:
        return DEFAULT_MEANFLOW_STEPS if self.is_meanflow else DEFAULT_RF_STEPS

    @property
    def kind(self) -> str:
        return "MeanFlow" if self.is_meanflow else "RF"


# The page before any checkpoint is loaded: everything an RF checkpoint offers.
UNLOADED_TRAITS = CheckpointTraits()


# The speaker inputs, of which the selected source shows its own.
SPEAKER_PANELS = ("voice_caption", "voice_caption_unsupported", "reference_panel", "ref_embed")


def speaker_panel_visibility(source: str, traits: CheckpointTraits) -> dict[str, bool]:
    """Which speaker inputs are shown for the selected source."""
    voice = source == SPEAKER_VOICE_CAPTION
    return {
        "voice_caption": voice and traits.supports_voice_caption,
        "voice_caption_unsupported": voice and not traits.supports_voice_caption,
        "reference_panel": source == SPEAKER_REFERENCE,
        "ref_embed": source == SPEAKER_EMBEDDING,
    }


def clamp_seconds(value: float | None, traits: CheckpointTraits) -> float | None:
    """A length in seconds within what the checkpoint generates in one pass; a blank
    (None) stays blank. The browser rejects a value above the maximum of its control, so a
    checkpoint with a shorter limit must lower the value too."""
    return None if value is None else min(float(value), traits.max_seconds)


def _max_seconds_text(value: Any, traits: CheckpointTraits) -> str:
    """The content of the "Max seconds" box for a checkpoint: lowered to its limit, blank
    kept blank. Text that is not a number is left for the request to report."""
    try:
        limit = clamp_seconds(_optional_float(value, "Max seconds"), traits)
    except ValueError:
        return str(value)
    return "" if limit is None else f"{limit:g}"


def duration_mode_for(traits: CheckpointTraits, current: str) -> str:
    """The length mode to show: manual is the only one without a Duration Predictor."""
    return current if traits.has_duration_predictor else DURATION_MANUAL


def describe_runtime(runtime: InferenceRuntime, *, loaded_now: bool) -> str:
    """The status text of a loaded runtime."""
    traits = CheckpointTraits.of(runtime)
    key = runtime.key
    lines = [
        "読み込みました。" if loaded_now else "既に読み込み済みです。",
        f"checkpoint: {key.checkpoint}",
        f"モデル: {traits.kind}、標準ステップ {traits.default_steps}、"
        f"1回につき最大 {traits.max_seconds:g} 秒",
        f"デバイス: モデル {key.model_device}（{key.model_precision}）、"
        f"コーデック {key.codec_device}（{key.codec_precision}）",
        "長さ: "
        + (
            "Duration Predictorまたは手動"
            if traits.has_duration_predictor
            else "手動のみ（このチェックポイントはDuration Predictorなし）"
        ),
    ]
    if not traits.supports_voice_caption:
        lines.append("声の説明: 利用不可（このチェックポイントでは対応していません）")
    if key.split_rare_tokens:
        lines.append("珍しいトークンの分割: 有効")
    if not runtime.watermarker.ready:
        lines.append(
            "警告: SilentCipherウォーターマークが利用できないため、"
            "生成音声にはウォーターマークが付きません。"
        )
    return "\n".join(lines)


def format_timings(result: SamplingResult) -> str:
    lines = [f"{name}: {seconds * 1000.0:.1f} ms" for name, seconds in result.stage_timings]
    return "\n".join([*lines, f"total_to_decode: {result.total_to_decode:.3f} s"])


# --------------------------------------------------------------------------------- actions


def load_runtime(values: Values) -> tuple[InferenceRuntime, bool]:
    """The runtime the model controls describe and whether this call loaded it."""
    key = build_runtime_key(
        values, checkpoint_path=resolve_checkpoint_path(values["checkpoint_source"])
    )
    return get_cached_runtime(key)


def generate(
    values: Values,
    *,
    output_dir: Path,
    step_callback: Callable[[int, int], None] | None = None,
) -> tuple[list[str], SamplingResult]:
    """Synthesize the page's request; returns the saved WAV of each candidate and the result."""
    runtime, _ = load_runtime(values)
    request = build_request(values, is_meanflow=runtime.is_meanflow)
    result = runtime.synthesize(request, step_callback=step_callback)
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    paths = [
        str(save_wav(output_dir / f"{stamp}_{i:03d}.wav", audio.float(), result.sample_rate))
        for i, audio in enumerate(result.audios, start=1)
    ]
    return paths, result


def _readable_errors(fn: Callable) -> Callable:
    """Show what an event handler raised as an error message on the page."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except gr.Error:
            raise
        except Exception as exc:
            raise gr.Error(str(exc) or type(exc).__name__) from exc

    return wrapper


# ------------------------------------------------------------------------------ tag helper

TAG_HELPER_CSS = """
/* Glassmorphism theme. Palette seeds (Color Hunt): #1A1A40 #270082 #7A0BC0 #FA58B6,
   expanded into a dark tonal ramp; pink is the accent, violet the sub color.
   Gradio's own variables are set first so every component (slider, radio, file,
   dropdown) inherits the theme instead of its light/orange defaults. */
:root, body.dark, gradio-app, .gradio-container, .gradio-container.dark {
  color-scheme: dark;
  --irodori-text: #f6f0ff;
  --irodori-muted: #c9bde0;
  --irodori-border: rgba(255, 255, 255, 0.18);
  --irodori-accent: #fa58b6;
  --irodori-violet: #7a0bc0;
  --body-background-fill: transparent;
  --body-text-color: #f6f0ff;
  --body-text-color-subdued: #c9bde0;
  --background-fill-primary: rgba(26, 26, 64, 0.55);
  --background-fill-secondary: rgba(255, 255, 255, 0.06);
  --border-color-primary: rgba(255, 255, 255, 0.18);
  --border-color-accent: rgba(250, 88, 182, 0.55);
  --color-accent: #fa58b6;
  --color-accent-soft: rgba(250, 88, 182, 0.22);
  --block-background-fill: rgba(255, 255, 255, 0.05);
  --block-border-color: rgba(255, 255, 255, 0.12);
  --block-label-background-fill: transparent;
  --block-label-text-color: #e9defc;
  --block-title-text-color: #e9defc;
  --block-info-text-color: #c9bde0;
  --input-background-fill: rgba(10, 8, 32, 0.45);
  --input-background-fill-focus: rgba(10, 8, 32, 0.6);
  --input-border-color: rgba(255, 255, 255, 0.16);
  --input-border-color-focus: #fa58b6;
  --input-placeholder-color: #9d8fc0;
  --button-secondary-background-fill: rgba(255, 255, 255, 0.09);
  --button-secondary-background-fill-hover: rgba(255, 255, 255, 0.16);
  --button-secondary-text-color: #f6f0ff;
  --button-secondary-border-color: rgba(255, 255, 255, 0.18);
  --button-primary-background-fill: #fa58b6;
  --button-primary-text-color: #ffffff;
  --slider-color: #fa58b6;
  --checkbox-background-color: rgba(10, 8, 32, 0.5);
  --checkbox-background-color-selected: #fa58b6;
  --checkbox-border-color: rgba(255, 255, 255, 0.35);
  --checkbox-border-color-selected: #fa58b6;
  --checkbox-label-background-fill: rgba(255, 255, 255, 0.06);
  --checkbox-label-background-fill-hover: rgba(255, 255, 255, 0.12);
  --checkbox-label-background-fill-selected: rgba(250, 88, 182, 0.28);
  --checkbox-label-text-color: #f6f0ff;
  --checkbox-label-text-color-selected: #ffffff;
  --checkbox-label-border-color: rgba(255, 255, 255, 0.16);
  --checkbox-label-border-color-selected: rgba(250, 88, 182, 0.7);
  --code-background-fill: rgba(10, 8, 32, 0.55);
  --link-text-color: #ff8acb;
  --table-border-color: rgba(255, 255, 255, 0.14);
  --shadow-drop: 0 14px 36px rgba(0, 0, 0, 0.32);
  --block-radius: 16px;
  --container-radius: 18px;
  --input-radius: 12px;
  --button-large-radius: 14px;
}

/* The gradient lives on html/body, and gradio-app (which Gradio paints opaque
   near-black in dark mode) must not cover it. Glows repeat down the page so the
   glass cards have color behind them at every scroll position. */
html, body {
  background:
    radial-gradient(circle at 8% 4%, rgba(250, 88, 182, 0.30), transparent 34rem),
    radial-gradient(circle at 94% 10%, rgba(122, 11, 192, 0.38), transparent 32rem),
    radial-gradient(circle at 12% 38%, rgba(122, 11, 192, 0.30), transparent 30rem),
    radial-gradient(circle at 88% 62%, rgba(250, 88, 182, 0.24), transparent 30rem),
    radial-gradient(circle at 20% 88%, rgba(250, 88, 182, 0.22), transparent 28rem),
    radial-gradient(circle at 82% 96%, rgba(39, 0, 130, 0.65), transparent 32rem),
    linear-gradient(150deg, #141233 0%, #1e0f4a 45%, #270082 82%, #2c0a52 100%) !important;
  background-attachment: fixed !important;
  min-height: 100vh;
}
gradio-app { background: transparent !important; display: block; }
.gradio-container {
  color: var(--irodori-text) !important;
  background: transparent !important;
  max-width: 960px !important;
  margin: 0 auto !important;
  padding: 36px 28px 56px !important;
}
.gradio-container main { gap: 20px; width: 100%; }
.gradio-container .column { gap: 16px !important; min-width: 0; }
.gradio-container .row { gap: 16px !important; align-items: stretch; flex-wrap: wrap; }
.gradio-container .row > * { min-width: 0 !important; }
.gradio-container .form { gap: 16px !important; padding: 4px !important; background: transparent !important; border: 0 !important; box-shadow: none !important; }

/* Header hero */
.gradio-container .app-header {
  border: 1px solid var(--irodori-border) !important;
  border-radius: 22px !important;
  background: linear-gradient(120deg, rgba(250,88,182,.20), rgba(122,11,192,.18)) !important;
  box-shadow: 0 18px 44px rgba(0,0,0,.38), inset 0 1px 0 rgba(255,255,255,.28) !important;
  backdrop-filter: blur(20px) saturate(160%);
  -webkit-backdrop-filter: blur(20px) saturate(160%);
  padding: 28px 32px !important;
}
.gradio-container h1 {
  margin: 0 0 10px; line-height: 1.25; color: #fff !important; font-size: 2rem; font-weight: 800;
  letter-spacing: -0.02em; text-shadow: 0 2px 18px rgba(250,88,182,.55);
}
.gradio-container p, .gradio-container label, .gradio-container .wrap { color: var(--irodori-text) !important; }
.gradio-container [data-testid="block-info"], .gradio-container .block-label {
  color: #e9defc !important; font-weight: 600;
}
.gradio-container .info-text { color: var(--irodori-muted) !important; line-height: 1.55; }
.gradio-container code {
  background: rgba(10,8,32,.55) !important; color: #ffd3ea !important;
  border: 1px solid rgba(255,255,255,.14); border-radius: 6px; padding: 1px 6px;
}

/* Glass surfaces. No backdrop-filter on .block: it becomes the containing block for
   absolutely positioned dropdown lists and breaks their placement and clicks. */
.gradio-container .gr-group {
  min-width: 0;
  border: 0 !important; background: transparent !important; box-shadow: none !important;
  backdrop-filter: none; -webkit-backdrop-filter: none;
  overflow: visible !important;
}
.gradio-container div.block, .gradio-container fieldset.block {
  min-width: 0;
  border: 1px solid rgba(255,255,255,.16) !important;
  border-radius: 16px !important;
  background: linear-gradient(145deg, rgba(255,255,255,.07), rgba(122,11,192,.10)) !important;
  box-shadow: 0 10px 28px rgba(10,4,40,.28), inset 0 1px 0 rgba(255,255,255,.16) !important;
  overflow: visible !important;
  padding: 14px 16px 16px !important;
}
.gradio-container .gr-group .block, .gradio-container .accordion .block {
  background: linear-gradient(145deg, rgba(250,88,182,.05), rgba(122,11,192,.09)) !important;
}
.gradio-container .gr-group .gr-group { background: rgba(255,255,255,.025) !important; box-shadow: none !important; }
/* The inner .wrap Gradio puts inside every block must not paint a second frame. */
.gradio-container .block > .wrap {
  background: transparent !important; border: 0 !important; box-shadow: none !important;
  padding: 0 !important;
}
/* Accordion: a block whose direct child is the label button. No block padding,
   so a closed accordion is just its header row, not a tall empty box. */
.gradio-container .block:has(> button.label-wrap) { padding: 0 !important; }
.gradio-container button.label-wrap {
  display: flex !important; align-items: center; justify-content: space-between; gap: 12px;
  width: 100%; box-sizing: border-box;
  padding: 14px 20px !important; line-height: 1.5; font-size: 1.02rem;
  min-height: 52px !important; height: auto !important;
  background: transparent !important; border: 0 !important; box-shadow: none !important;
  backdrop-filter: none; -webkit-backdrop-filter: none;
}
.gradio-container .block:has(> button.label-wrap) > .wrap { padding: 2px 16px 16px !important; }
/* Header: no outer frame around the hero card. */
.gradio-container .block:has(.app-header) {
  background: transparent !important; border: 0 !important; box-shadow: none !important;
  padding: 0 !important;
}

/* Text-like inputs only: range/checkbox/radio/file keep their own geometry. */
.gradio-container textarea, .gradio-container select,
.gradio-container input:not([type="range"]):not([type="checkbox"]):not([type="radio"]):not([type="file"]) {
  color: var(--irodori-text) !important;
  border: 1px solid rgba(255,255,255,.16) !important;
  border-radius: 12px !important;
  background: rgba(10,8,32,.45) !important;
  min-height: 46px !important;
  padding: 11px 14px !important;
  line-height: 1.5 !important;
  font-size: 1rem !important;
  box-sizing: border-box !important;
  width: 100%;
}
.gradio-container textarea { min-height: 110px !important; padding: 13px 15px !important; }
.gradio-container input:focus, .gradio-container textarea:focus {
  border-color: var(--irodori-accent) !important;
  box-shadow: 0 0 0 3px rgba(250,88,182,.28) !important;
  outline: none !important;
}
.gradio-container ::placeholder { color: #9d8fc0 !important; }

/* Dropdown: the white shell is Gradio's wrap; make the whole control one glass field. */
.gradio-container .block .container > .wrap { background: transparent !important; border: 0 !important; padding: 0 !important; box-shadow: none !important; }
.gradio-container .wrap-inner { padding: 0 !important; }
.gradio-container .wrap-inner, .gradio-container .secondary-wrap {
  background: rgba(10,8,32,.45) !important;
  border: 1px solid rgba(255,255,255,.16) !important;
  border-radius: 12px !important;
  min-height: 46px; align-items: center;
}
.gradio-container .secondary-wrap { border: 0 !important; background: transparent !important; margin: 0 !important; width: 100%; padding: 0 !important; }
.gradio-container .wrap-inner input[role="combobox"] {
  border: 0 !important; background: transparent !important; box-shadow: none !important;
  min-height: 44px !important; padding: 10px 6px 10px 14px !important; cursor: pointer;
}
.gradio-container .icon-wrap { color: var(--irodori-muted) !important; flex: 0 0 auto; }
.gradio-container .icon-wrap svg { width: 18px !important; height: 18px !important; }
.gradio-container .options, .gradio-container ul.options, .gradio-container [role="listbox"] {
  position: absolute !important; z-index: 9999 !important; pointer-events: auto !important;
  border: 1px solid var(--irodori-border) !important; border-radius: 14px !important;
  background: rgba(30, 18, 64, 0.94) !important;
  box-shadow: 0 22px 48px rgba(0,0,0,.5) !important;
  max-height: 320px; overflow-y: auto; padding: 6px !important;
}
.gradio-container .options li, .gradio-container [role="option"] {
  color: var(--irodori-text) !important; padding: 8px 12px !important; cursor: pointer; border-radius: 9px;
}
.gradio-container .options li:hover, .gradio-container [role="option"]:hover,
.gradio-container .options li.selected { background: rgba(250,88,182,.28) !important; }

/* Slider: label + number on one line, track below, theme pink. */
.gradio-container .head { display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; }
.gradio-container .head label { flex: 1 1 auto; min-width: 0; margin: 0 !important; }
.gradio-container .tab-like-container {
  flex: 0 0 auto; display: flex; align-items: center; gap: 4px;
  background: rgba(10,8,32,.45) !important; border: 1px solid rgba(255,255,255,.16) !important;
  border-radius: 10px !important; padding: 2px 4px 2px 10px;
}
.gradio-container input[data-testid="number-input"] {
  width: 64px !important; min-height: 32px !important; padding: 4px 2px !important;
  border: 0 !important; background: transparent !important; box-shadow: none !important;
  text-align: right; font-size: .95rem !important;
}
.gradio-container .reset-button {
  min-height: 0 !important; padding: 2px 7px !important; border: 0 !important;
  background: transparent !important; color: var(--irodori-muted) !important; box-shadow: none !important;
  backdrop-filter: none; -webkit-backdrop-filter: none;
}
.gradio-container .slider_input_container { display: flex; align-items: center; gap: 10px; margin-top: 10px; }
.gradio-container .min_value, .gradio-container .max_value { color: var(--irodori-muted); font-size: .85rem; flex: 0 0 auto; }
.gradio-container input[type="range"] {
  flex: 1 1 auto; width: 100%; height: 6px; margin: 10px 0; padding: 0 !important;
  appearance: none; -webkit-appearance: none; border: 0 !important; border-radius: 999px;
  background: linear-gradient(to right, var(--irodori-accent) var(--range_progress, 50%), rgba(255,255,255,.22) var(--range_progress, 50%)) !important;
  accent-color: var(--irodori-accent); cursor: pointer;
}
.gradio-container input[type="range"]::-webkit-slider-thumb {
  -webkit-appearance: none; width: 20px; height: 20px; border-radius: 50%;
  background: #fff; border: 3px solid var(--irodori-accent);
  box-shadow: 0 2px 10px rgba(250,88,182,.55); cursor: pointer;
}
.gradio-container input[type="range"]::-moz-range-thumb {
  width: 14px; height: 14px; border-radius: 50%;
  background: #fff; border: 3px solid var(--irodori-accent); cursor: pointer;
}

/* Radio / checkbox: glass pills, selected in pink. */
.gradio-container fieldset.block .wrap { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }
.gradio-container fieldset.block .wrap label, .gradio-container label.checkbox-container {
  display: inline-flex !important; align-items: center; gap: 8px;
  margin: 0 !important; padding: 8px 14px !important; line-height: 1.45;
  background: rgba(255,255,255,.06) !important;
  border: 1px solid rgba(255,255,255,.16) !important; border-radius: 999px !important;
  cursor: pointer; transition: background .15s, border-color .15s;
}
.gradio-container fieldset.block .wrap label:hover, .gradio-container label.checkbox-container:hover {
  background: rgba(255,255,255,.12) !important;
}
.gradio-container fieldset.block .wrap label.selected {
  background: rgba(250,88,182,.28) !important; border-color: rgba(250,88,182,.7) !important; color: #fff !important;
}
.gradio-container input[type="checkbox"], .gradio-container input[type="radio"] {
  width: 17px !important; height: 17px !important; min-height: 0 !important; padding: 0 !important;
  margin: 0 !important; flex: 0 0 auto; accent-color: var(--irodori-accent); cursor: pointer;
}

/* File upload: compact drop zone, small icon (the label icon is 100% sized by default). */
.gradio-container [data-testid="block-label"] {
  display: inline-flex !important; align-items: center; gap: 7px;
  background: rgba(30,18,64,.85) !important; color: #e9defc !important;
  border: 1px solid rgba(255,255,255,.16) !important; border-radius: 999px !important;
  padding: 4px 12px !important; margin: 0 0 10px !important; font-size: .88rem; line-height: 1.4;
  max-width: calc(100% - 92px); box-sizing: border-box;
}
.gradio-container [data-testid="block-label"] svg { width: 14px !important; height: 14px !important; }
.gradio-container .upload-container {
  width: 100%; min-height: 118px !important; max-height: 150px;
  display: flex !important; align-items: center; justify-content: center;
  background: rgba(10,8,32,.35) !important;
  border: 1.5px dashed rgba(250,88,182,.45) !important; border-radius: 14px !important;
  padding: 18px !important; color: var(--irodori-muted) !important; box-shadow: none !important;
}
.gradio-container .upload-container:hover { background: rgba(250,88,182,.10) !important; }
.gradio-container [data-testid="upload-text"] {
  display: flex; flex-direction: column; align-items: center; gap: 6px;
  color: var(--irodori-muted) !important; font-size: .95rem; text-align: center;
}
.gradio-container [data-testid="upload-icon"] svg { width: 30px !important; height: 30px !important; color: var(--irodori-accent); }
.gradio-container .file-preview, .gradio-container .file { color: var(--irodori-text) !important; }
/* Selected-file rows: glass, not Gradio's near-black table row. */
.gradio-container .file-preview-holder { margin-top: 8px; width: 100%; }
.gradio-container table.file-preview { width: 100%; border-collapse: separate; border-spacing: 0 6px; }
.gradio-container table.file-preview tr.file {
  background: rgba(122,11,192,.20) !important; color: var(--irodori-text) !important;
}
.gradio-container table.file-preview td {
  padding: 9px 12px !important; border: 0 !important; vertical-align: middle;
}
.gradio-container table.file-preview td:first-child { border-radius: 10px 0 0 10px; }
.gradio-container table.file-preview td:last-child { border-radius: 0 10px 10px 0; text-align: right; }
.gradio-container table.file-preview .download { color: #ff8acb !important; }

/* Buttons, tabs, audio. The roomy padding is for text buttons only: icon buttons
   (upload/clear/download/share, player controls) keep compact geometry, or their
   glyphs are squeezed to zero width and the row bursts out of the card. */
.gradio-container button:not(.icon-button):not(.label-wrap):not(.icon) {
  color: var(--irodori-text) !important;
  border: 1px solid var(--irodori-border) !important;
  background: rgba(255,255,255,.09) !important; border-radius: 14px !important;
  min-height: 48px !important; padding: 12px 20px !important; line-height: 1.5;
}
.gradio-container button:hover { background: rgba(255,255,255,.16) !important; }
.gradio-container .icon-button-wrapper {
  position: absolute !important; top: 10px !important; right: 12px !important;
  display: flex !important; gap: 6px; align-items: center;
  background: transparent !important; border: 0 !important; box-shadow: none !important;
  padding: 0 !important; margin: 0 !important; z-index: 5;
}
.gradio-container button.icon-button, .gradio-container .icon-button-wrapper a {
  display: inline-flex !important; align-items: center; justify-content: center;
  width: 34px !important; height: 34px !important; min-height: 0 !important;
  padding: 0 !important; margin: 0 !important; box-sizing: border-box;
  color: var(--irodori-text) !important;
  background: rgba(255,255,255,.10) !important;
  border: 1px solid rgba(255,255,255,.18) !important; border-radius: 10px !important;
  box-shadow: none !important; cursor: pointer;
}
.gradio-container button.icon-button:hover { background: rgba(250,88,182,.28) !important; }
.gradio-container .icon-button-wrapper a.download-link {
  background: transparent !important; border: 0 !important; width: auto !important; height: auto !important;
}
.gradio-container button.icon-button button {
  background: transparent !important; border: 0 !important; box-shadow: none !important;
  min-height: 0 !important; padding: 0 !important; width: auto !important; height: auto !important;
}
.gradio-container .gr-group { padding: 0 !important; }
.gradio-container .gr-group .block:not(:has(.wrap-inner)) { overflow: hidden !important; }
.gradio-container button.icon-button svg { width: 16px !important; height: 16px !important; flex: 0 0 auto; }
/* Audio player controls */
.gradio-container .controls { align-items: center; gap: 10px; }
.gradio-container .controls button {
  display: inline-flex !important; align-items: center; justify-content: center;
  min-height: 42px !important; height: 42px; padding: 8px 14px !important; margin: 0 !important;
  color: var(--irodori-text) !important;
  background: rgba(255,255,255,.09) !important;
  border: 1px solid rgba(255,255,255,.18) !important; border-radius: 12px !important;
  box-shadow: none !important; cursor: pointer;
}
.gradio-container .controls button:hover { background: rgba(250,88,182,.26) !important; }
.gradio-container .controls button svg {
  width: 20px !important; height: 20px !important; flex: 0 0 auto; display: block;
}
.gradio-container .controls .play-pause-button { width: 54px; }
.gradio-container .waveform-container { margin-top: 6px; }
.gradio-container .timestamps { color: var(--irodori-muted) !important; }
/* Empty audio drop zone: compact, dashed, themed (not a tall grey slab). */
.gradio-container .audio-container { min-height: 0 !important; }
.gradio-container .audio-container button.center {
  min-height: 132px !important; height: 132px !important; width: 100%; overflow: hidden;
  background: rgba(10,8,32,.35) !important;
  border: 1.5px dashed rgba(250,88,182,.45) !important; border-radius: 14px !important;
  color: var(--irodori-muted) !important; box-shadow: none !important;
}
.gradio-container button.lg.primary.primary {
  color: #fff !important; border: 0 !important; border-radius: 16px !important;
  background: linear-gradient(120deg, var(--irodori-accent), var(--irodori-violet)) !important;
  box-shadow: 0 12px 30px rgba(250,88,182,.38), inset 0 1px 0 rgba(255,255,255,.4) !important;
  font-weight: 800; font-size: 1.05rem; padding: 16px 22px !important; min-height: 56px !important;
}
.gradio-container button.lg.primary.primary:hover { filter: brightness(1.12); }
.gradio-container .tab-nav button { border-radius: 999px !important; }
.gradio-container .tab-nav button.selected { background: rgba(250,88,182,.30) !important; color: #fff !important; }
.gradio-container audio { border-radius: 14px; background: rgba(10,8,32,.5); width: 100%; }
footer, .gradio-container footer { opacity: 0.6; }

.tag-helper { gap: 6px !important; flex-wrap: wrap; }
.tag-helper button { flex: 0 0 auto !important; min-width: 0 !important; min-height: 40px !important; padding: 8px 14px !important; }
.tag-suggestions {
  position: absolute; z-index: 10000; display: none; min-width: 220px; max-width: 480px;
  background: rgba(30,18,64,.94); color: var(--irodori-text);
  border: 1px solid var(--irodori-border); border-radius: 14px;
  box-shadow: 0 18px 40px rgba(0,0,0,.45); font-size: 14px; overflow: hidden;
}
.tag-suggestion {
  padding: 4px 10px; cursor: pointer; white-space: nowrap;
  display: flex; justify-content: space-between; gap: 16px; align-items: baseline;
}
.tag-tier { font-size: 11px; padding: 0 6px; border-radius: 8px; border: 1px solid; }
.tag-tier-1 { color: #4ade80; } .tag-tier-2 { color: #93c5fd; } .tag-tier-3 { color: #c9bde0; }
.tag-suggestion.active, .tag-suggestion:hover { background: rgba(250,88,182,.22); }
"""

RESPONSIVE_LAYOUT_HEAD = """
<style>
@media (max-width: 900px) {
  .gradio-container {
    max-width: 100% !important;
    padding: 20px 14px 40px !important;
  }
  .gradio-container h1 {
    font-size: 1.45rem; white-space: nowrap;
  }
  .gradio-container .row {
    display: grid !important;
    grid-template-columns: 1fr;
  }
  .gradio-container .row > .form {
    display: grid !important;
    grid-template-columns: minmax(0, 1fr);
  }
}
</style>
"""

# Wraps the selection of the text box in a tag pair, or inserts an empty pair at the caret
# (at the end if the box has no caret). The new text is returned to the text component.
_INSERT_TAG_JS = """
(value) => {
  const [open, close] = %s;
  const box = document.querySelector("#%s textarea");
  const text = box ? box.value : (value ?? "");
  const start = box ? box.selectionStart : text.length;
  const end = box ? box.selectionEnd : text.length;
  const selected = text.slice(start, end);
  const caret = start + open.length + selected.length + (selected ? close.length : 0);
  if (box) {
    setTimeout(() => { box.focus(); box.setSelectionRange(caret, caret); }, 50);
  }
  return text.slice(0, start) + open + selected + close + text.slice(end);
}
"""


def insert_tag_js(open_tag: str, close_tag: str) -> str:
    return _INSERT_TAG_JS % (json.dumps([open_tag, close_tag]), TEXT_ELEM_ID)


# The frequent free-form tag descriptions with their frequency tier (1 is the most common).
ROOT_DIR = Path(__file__).resolve().parents[1]
TAG_LIST_PATH = ROOT_DIR / "docs" / "tags.csv"
FAVICON_PATH = ROOT_DIR / "assets" / "moenama.webp"
TAG_TIER_LABELS = {1: "very common", 2: "common", 3: "less common"}

# Offered right after "[" before anything is typed.
TAG_STARTERS = (
    "pause",
    "soft inhalation",
    "breathy sigh",
    "sharp gasp",
    "soft breathy giggle",
    "calm",
    "cheerful",
    "gentle",
    "serious",
    "playful",
    "flustered",
    "breathy",
)


def load_tag_suggestions(path: Path = TAG_LIST_PATH) -> dict[int, list[str]]:
    """The descriptions suggested inside ``[...]``, by frequency tier; none if the list is
    not there (the page then suggests the scoped tags only)."""
    tiers: dict[int, list[str]] = {tier: [] for tier in TAG_TIER_LABELS}
    if not path.is_file():
        return tiers
    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            tiers[int(row["tier"])].append(row["tag"])
    return tiers


# Suggestions while typing a tag in the text box. "[" (and a comma inside brackets) suggests
# free-form descriptions, "<" the scoped tags. Up/Down select, Enter or Tab accept, Escape
# closes. The listeners sit on the document because Gradio creates the text box later.
_TAG_AUTOCOMPLETE_JS = r"""
(() => {
  // FREE: descriptions by frequency tier; TIER: the tier of each description.
  const FREE = %(free)s, LABELS = %(labels)s, STARTERS = %(starters)s, SCOPED = %(scoped)s;
  const TIER = new Map();
  for (const [tier, tags] of Object.entries(FREE)) for (const t of tags) TIER.set(t, Number(tier));
  const ALL = [...TIER.keys()];
  const SELECTOR = "#%(elem_id)s textarea", LIMIT = 12;
  let menu = null, shown = [], active = 0, context = null, box = null, accepting = false;

  // What is being typed at the caret: {kind, start, query} or null.
  function findContext(text, caret) {
    const before = text.slice(0, caret);
    const open = before.lastIndexOf("[");
    if (open > before.lastIndexOf("]")) {
      const inner = before.slice(open + 1);
      if (!inner.includes("\n")) {
        const piece = inner.slice(inner.lastIndexOf(",") + 1);
        const query = piece.replace(/^\s+/, "");
        return { kind: "free", start: caret - query.length, query: query.toLowerCase() };
      }
    }
    const tag = before.match(/<(\/?)([a-z]*)$/);
    if (tag) {
      return { kind: tag[1] ? "close" : "open", start: caret - tag[0].length, query: tag[2] };
    }
    return null;
  }

  function candidates(ctx) {
    if (ctx.kind !== "free") return SCOPED.filter((name) => name.startsWith(ctx.query));
    if (!ctx.query) return STARTERS;
    // More common descriptions first, then shorter ones.
    const order = (a, b) =>
      TIER.get(a) - TIER.get(b) || a.length - b.length || (a < b ? -1 : 1);
    const starts = ALL.filter((t) => t.startsWith(ctx.query)).sort(order);
    if (starts.length >= LIMIT) return starts.slice(0, LIMIT);
    const inside = ALL.filter((t) => !t.startsWith(ctx.query) && t.includes(" " + ctx.query));
    return starts.concat(inside.sort(order)).slice(0, LIMIT);
  }

  function label(ctx, item) {
    if (ctx.kind === "free") return item;
    return ctx.kind === "close" ? "</" + item + ">" : "<" + item + ">…</" + item + ">";
  }

  function hide() {
    if (menu) menu.style.display = "none";
    shown = []; context = null;
  }

  function render() {
    if (!menu) {
      menu = document.createElement("div");
      menu.className = "tag-suggestions";
      document.body.appendChild(menu);
    }
    menu.replaceChildren(...shown.map((item, index) => {
      const row = document.createElement("div");
      row.textContent = label(context, item);
      row.className = "tag-suggestion" + (index === active ? " active" : "");
      const tier = context.kind === "free" ? TIER.get(item) : undefined;
      if (tier) {
        const mark = document.createElement("span");
        mark.className = "tag-tier tag-tier-" + tier;
        mark.textContent = LABELS[tier];
        row.appendChild(mark);
      }
      // mousedown, not click: the text box must keep the focus.
      row.addEventListener("mousedown", (event) => { event.preventDefault(); accept(index); });
      return row;
    }));
    const rect = box.getBoundingClientRect();
    menu.style.left = rect.left + window.scrollX + "px";
    menu.style.top = rect.bottom + window.scrollY + 2 + "px";
    menu.style.display = "block";
  }

  function update(target) {
    box = target;
    const caret = box.selectionStart;
    const ctx = caret === box.selectionEnd ? findContext(box.value, caret) : null;
    const found = ctx ? candidates(ctx) : [];
    // Nothing to offer once the typed word is the only match.
    if (!found.length || (found.length === 1 && ctx.kind === "free" && found[0] === ctx.query)) {
      hide();
      return;
    }
    context = ctx; shown = found; active = 0;
    render();
  }

  function accept(index) {
    const item = shown[index], ctx = context, text = box.value, caret = box.selectionStart;
    let inserted, position;
    if (ctx.kind === "free") {
      const closed = /^[^\[\n]*\]/.test(text.slice(caret));
      inserted = item + (closed ? "" : "]");
      position = ctx.start + item.length;
    } else if (ctx.kind === "close") {
      inserted = "</" + item + ">";
      position = ctx.start + inserted.length;
    } else {
      inserted = "<" + item + "></" + item + ">";
      position = ctx.start + item.length + 2;
    }
    box.value = text.slice(0, ctx.start) + inserted + text.slice(caret);
    box.setSelectionRange(position, position);
    hide();
    // Gradio reads the value of the box on its input event; the menu stays closed for it.
    accepting = true;
    box.dispatchEvent(new Event("input", { bubbles: true }));
    accepting = false;
  }

  document.addEventListener("input", (event) => {
    if (accepting) return;
    if (event.target.matches && event.target.matches(SELECTOR)) update(event.target);
  });
  document.addEventListener("keydown", (event) => {
    if (!shown.length || event.isComposing || event.target !== box) return;
    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      const step = event.key === "ArrowDown" ? 1 : shown.length - 1;
      active = (active + step) %% shown.length;
      render();
    } else if (event.key === "Enter" || event.key === "Tab") {
      accept(active);
    } else if (event.key === "Escape") {
      hide();
    } else {
      return;
    }
    event.preventDefault();
    event.stopPropagation();
  }, true);
  document.addEventListener("focusout", (event) => { if (event.target === box) hide(); });
  document.addEventListener("click", (event) => {
    if (event.target.matches && event.target.matches(SELECTOR)) update(event.target);
  });
})();
"""


def tag_autocomplete_head(tags: Mapping[int, list[str]]) -> str:
    """The ``<script>`` element for the page head that suggests tags in the text box."""
    script = _TAG_AUTOCOMPLETE_JS % {
        "free": json.dumps(tags, ensure_ascii=False),
        "labels": json.dumps(TAG_TIER_LABELS),
        "starters": json.dumps(list(TAG_STARTERS)),
        "scoped": json.dumps(list(SCOPED_TAGS)),
        "elem_id": TEXT_ELEM_ID,
    }
    # "</" would end the script element early if a tag ever contained it.
    return (
        "<script>"
        "document.documentElement.lang='ja';"
        "document.documentElement.setAttribute('lang','ja');"
        "</script>"
        "<script>"
        + script.replace("</script", "<\\/script")
        + "</script>"
    )


def _build_tag_helper(text: gr.Textbox) -> None:
    with gr.Row(elem_classes=["tag-helper"]):
        pairs = [(f"<{name}>", f"</{name}>") for name in SCOPED_TAGS] + [("[", "]")]
        for open_tag, close_tag in pairs:
            label = "[...]" if open_tag == "[" else open_tag
            button = gr.Button(label, size="sm", min_width=0)
            button.click(None, inputs=[text], outputs=[text], js=insert_tag_js(open_tag, close_tag))
    gr.Markdown(
        "タグボタンは、選択したテキストをタグで囲むか、カーソル位置にタグの組を挿入します。"
        "テキスト欄で `[` または `<` を入力すると候補を表示します（↑/↓、Enter/Tabで確定）。"
        "付いたラベルは学習データでの使用頻度です。よく使われる表現ほど安定しやすく、"
        "`<whisper>`、`<emphasis>`、`<soft>`、`<fast>`、`<slow>`、`<stress>`、"
        "`<forceful>` は対応する閉じタグまで適用されます。"
        "`[...]` は `[soft breathy giggle]` のような英語の自由タグです。",
        elem_classes=["tag-helper-note"],
    )


# -------------------------------------------------------------------------------- the page


def _optional_number(label: str, *, placeholder: str) -> gr.Textbox:
    """A box for a number that may stay blank; blank leaves the request field unset. It is
    a text box because a number box cannot be blank (it shows and sends 0)."""
    return gr.Textbox(label=label, value="", placeholder=placeholder, max_lines=1)


def _build_model_section(
    c: dict[str, Any],
    w: dict[str, Any],
    *,
    checkpoint: str,
    codec_repo: str,
    model_precision: str,
    codec_precision: str,
    model_fp16_accum: bool,
    model_deterministic: bool,
    decoder_fp16_accum: bool,
) -> None:
    devices = list_available_runtime_devices()
    device = default_runtime_device()
    precisions = list_available_runtime_precisions(device)
    for mode in (model_precision, codec_precision):
        if mode not in precisions:
            raise ValueError(f"Precision {mode!r} is unavailable on {device}")
    with gr.Accordion("モデル設定", open=False):
        # Checkpoint and LoRA are fixed for this app: kept as hidden values so the
        # actions still receive them, but never shown or typed by hand.
        c["checkpoint_source"] = gr.Textbox(value=checkpoint, visible=False)
        c["lora_adapter"] = gr.Textbox(value="", visible=False)
        with gr.Row():
            c["model_device"] = gr.Dropdown(
                label="モデルデバイス", choices=devices, value=device, allow_custom_value=False
            )
            c["model_precision"] = gr.Dropdown(
                label="モデル精度", choices=precisions, value=model_precision, allow_custom_value=False
            )
        with gr.Row():
            c["codec_device"] = gr.Dropdown(
                label="コーデックデバイス", choices=devices, value=device, allow_custom_value=False
            )
            c["codec_precision"] = gr.Dropdown(
                label="コーデック精度", choices=precisions, value=codec_precision, allow_custom_value=False
            )
        # Codec and precision internals are fixed too: hidden values only.
        c["model_fp16_accum"] = gr.Checkbox(value=model_fp16_accum, visible=False)
        c["decoder_fp16_accum"] = gr.Checkbox(value=decoder_fp16_accum, visible=False)
        c["codec_repo"] = gr.Textbox(value=codec_repo, visible=False)
        c["model_deterministic"] = gr.Checkbox(value=model_deterministic, visible=False)
        c["codec_deterministic_encode"] = gr.Checkbox(
            value=KEY_DEFAULTS["codec_deterministic_encode"], visible=False
        )
        c["codec_deterministic_decode"] = gr.Checkbox(
            value=KEY_DEFAULTS["codec_deterministic_decode"], visible=False
        )
        c["low_vram"] = gr.Checkbox(value=KEY_DEFAULTS["low_vram"], visible=False)
        c["pin_memory"] = gr.Checkbox(value=KEY_DEFAULTS["pin_memory"], visible=False)
        c["split_rare_tokens"] = gr.Checkbox(
            value=KEY_DEFAULTS["split_rare_tokens"], visible=False
        )
        with gr.Row():
            w["load_button"] = gr.Button("モデルを読み込む")
            w["unload_button"] = gr.Button("モデルを解放")
        w["status"] = gr.Textbox(
            label="モデルの状態", value="モデルは読み込まれていません。", lines=3, interactive=False
        )

    for device_control, precision_control in (
        (c["model_device"], c["model_precision"]),
        (c["codec_device"], c["codec_precision"]),
    ):
        device_control.change(
            _precision_choices,
            inputs=[device_control, precision_control],
            outputs=[precision_control],
            api_visibility="private",
        )


def _precision_choices(device: str, precision: str):
    choices = list_available_runtime_precisions(device)
    return gr.update(choices=choices, value=precision if precision in choices else choices[0])


def _build_text_section(c: dict[str, Any]) -> None:
    c["text"] = gr.Textbox(label="テキスト", lines=5, elem_id=TEXT_ELEM_ID)
    with gr.Accordion("タグ", open=False):
        _build_tag_helper(c["text"])


def _build_condition_section(c: dict[str, Any], w: dict[str, Any]) -> None:
    shown = speaker_panel_visibility(SPEAKER_NONE, UNLOADED_TRAITS)
    with gr.Row():
        with gr.Column():
            c["speaker_source"] = gr.Radio(
                label="話者",
                info="声の指定方法を1つ選びます。「なし」では声をランダムに選びます。",
                choices=SPEAKER_SOURCE_CHOICES,
                value=SPEAKER_NONE,
            )
            c["voice_caption"] = gr.Textbox(
                label="声の説明",
                info="年齢・性別・声質など、話者の声を説明します。",
                lines=2,
                visible=shown["voice_caption"],
            )
            w["voice_caption_unsupported"] = gr.Markdown(
                "このMeanFlowチェックポイントは声の説明に対応していません。"
                "別の話者指定を選んでください。",
                visible=shown["voice_caption_unsupported"],
            )
            with gr.Group(visible=shown["reference_panel"]) as w["reference_panel"]:
                c["ref_wavs"] = gr.File(
                    label="参照音声（複数可・この順番で連結）",
                    type="filepath",
                    file_count="multiple",
                    file_types=["audio"],
                    allow_reordering=True,
                )
            c["ref_embed"] = gr.File(
                label="話者埋め込み（.speaker.safetensors）",
                type="filepath",
                file_count="single",
                file_types=[".safetensors"],
                visible=shown["ref_embed"],
            )
        with gr.Column():
            c["style_caption"] = gr.Textbox(
                label="話し方の説明（任意）",
                info="感情、トーン、テンポなど、文章全体の話し方を説明します。",
                lines=2,
            )
            c["continuation_enabled"] = gr.Checkbox(
                label="既存の音声から続きを生成", value=False
            )
            with gr.Group(visible=False) as w["continuation_panel"]:
                gr.Markdown(
                    "続ける元音声と、その台本を指定してください。上の「テキスト」は"
                    "続きの内容だけを入力し、生成音声にも続き部分だけが含まれます。"
                )
                c["original_text"] = gr.Textbox(label="元音声の台本", lines=2)
                c["continuation_wav"] = gr.Audio(
                    label="元の音声", type="filepath", waveform_options=WAVEFORM_OPTIONS
                )

    c["continuation_enabled"].change(
        lambda enabled: gr.update(visible=bool(enabled)),
        inputs=[c["continuation_enabled"]],
        outputs=[w["continuation_panel"]],
        api_visibility="private",
    )


def _build_length_section(c: dict[str, Any]) -> None:
    traits = UNLOADED_TRAITS
    with gr.Accordion("長さ・候補", open=False):
        with gr.Row():
            c["duration_mode"] = gr.Radio(
                label="長さ", choices=DURATION_MODE_CHOICES, value=DURATION_AUTO
            )
            c["seconds"] = gr.Slider(
                label="秒数",
                minimum=REQUEST_DEFAULTS["min_seconds"],
                maximum=traits.max_seconds,
                value=min(INITIAL_MANUAL_SECONDS, traits.max_seconds),
                step=0.1,
                visible=False,
            )
            c["duration_scale"] = gr.Slider(
                label="再生時間倍率",
                info="予測時間を調整します（1より大きいほど長くなります）。",
                minimum=0.5,
                maximum=2.0,
                value=REQUEST_DEFAULTS["duration_scale"],
                step=0.01,
            )
        with gr.Row():
            c["num_candidates"] = gr.Slider(
                label="候補数",
                minimum=1,
                maximum=MAX_CANDIDATES,
                value=REQUEST_DEFAULTS["num_candidates"],
                step=1,
            )
            c["seed"] = gr.Textbox(label="シード", placeholder="ランダム", value="")
            c["num_steps"] = _optional_number("サンプリングステップ", placeholder=_steps_placeholder(traits))

        c["duration_mode"].change(
            _length_controls,
            inputs=[c["duration_mode"]],
            outputs=[c["seconds"], c["duration_scale"]],
            api_visibility="private",
        )
        c["split_long_text"] = gr.Checkbox(
            label="長文を自動分割",
            value=REQUEST_DEFAULTS["split_long_text"],
            info="自動の長さでは「最大秒数」を空欄にします。続き生成は1回で処理します。",
        )


def _steps_placeholder(traits: CheckpointTraits) -> str:
    return f"default: {traits.default_steps} ({traits.kind})"


def _max_seconds_placeholder(traits: CheckpointTraits) -> str:
    return f"checkpoint limit: {traits.max_seconds:g}"


def _length_controls(duration_mode: str):
    manual = duration_mode == DURATION_MANUAL
    return gr.update(visible=manual), gr.update(visible=not manual)


def _build_rf_section(c: dict[str, Any], w: dict[str, Any]) -> None:
    d = REQUEST_DEFAULTS

    def scale(name: str, label: str):
        return gr.Slider(label=label, minimum=0.0, maximum=10.0, value=d[name], step=0.1)

    def flow_time(name: str, label: str):
        return gr.Slider(label=label, minimum=0.0, maximum=1.0, value=d[name], step=0.01)

    with gr.Group(visible=False) as w["meanflow_note"]:
        gr.Markdown("このMeanFlowチェックポイントではガイダンスが重みに組み込まれています。")
        c["mf_cuda_graph"] = gr.Checkbox(
            label="CUDAグラフ再生",
            info="NVIDIA GPUでMeanFlowグラフを再利用します。追加のVRAMを使用します。",
            value=d["mf_cuda_graph"],
        )
    with gr.Group(visible=True) as w["rf_panel"]:
        gr.Markdown("**ガイダンスとサンプラー（RFチェックポイント）**")
        c["rf_cuda_graph"] = gr.Checkbox(
            label="CUDAグラフ再生",
            info="NVIDIA GPUでRFグラフを再利用します。追加のVRAMを使用します。",
            value=d["rf_cuda_graph"],
        )
        with gr.Row():
            c["cfg_guidance_mode"] = gr.Dropdown(
                label="ガイダンスモード",
                info="独立：条件ごとに無条件計算を分けます。交互：ステップごとに条件を切り替えます。",
                choices=[("独立", "independent"), ("交互", "alternating")], allow_custom_value=False,
                value=d["cfg_guidance_mode"],
            )
            c["cfg_scale_text"] = scale("cfg_scale_text", "テキストのガイダンス")
            c["cfg_scale_tag"] = scale("cfg_scale_tag", "タグのガイダンス")
        with gr.Row():
            c["cfg_scale_speaker"] = scale("cfg_scale_speaker", "話者のガイダンス")
            c["cfg_scale_voice"] = scale("cfg_scale_voice", "声の説明ガイダンス")
            c["cfg_scale_style"] = scale("cfg_scale_style", "話し方のガイダンス")
        gr.Markdown("フロー時間でガイダンス範囲を指定します（t=1はノイズ、t=0は音声）。")
        with gr.Row():
            c["cfg_min_t"] = flow_time("cfg_min_t", "開始t（テキスト・話者）")
            c["cfg_max_t"] = flow_time("cfg_max_t", "終了t")
        with gr.Row():
            c["cfg_min_t_voice"] = flow_time("cfg_min_t_voice", "声の説明ガイダンス開始t")
            c["cfg_min_t_style"] = flow_time("cfg_min_t_style", "話し方ガイダンス開始t")
            c["cfg_min_t_tag"] = flow_time("cfg_min_t_tag", "タグガイダンス開始t")
        with gr.Row():
            c["t_schedule_mode"] = gr.Dropdown(
                label="タイムスケジュール",
                info="RFは通常40ステップです。24ステップでは非均等配置を選べます。",
                choices=[("線形", "linear"), ("非均等", "nonuniform"), ("スウェイ", "sway")], allow_custom_value=False,
                value=d["t_schedule_mode"],
            )
            c["sway_coeff"] = gr.Slider(
                label="スウェイ係数",
                info="スウェイスケジュールで使用します。",
                minimum=-1.0,
                maximum=1.5,
                value=d["sway_coeff"],
                step=0.1,
            )
            c["speaker_uncond_mode"] = gr.Dropdown(
                label="無条件話者モード",
                info="マスク：埋め込みをゼロ。ノイズ：同じ大きさのガウスノイズ。",
                choices=[("マスク", "mask"), ("ノイズ", "noise")], allow_custom_value=False,
                value=d["speaker_uncond_mode"],
            )
        with gr.Row():
            c["truncation_factor"] = _optional_number(
                "Noise truncation factor", placeholder="off (e.g. 0.8 flat, 0.9 sharp)"
            )
            c["rescale_k"] = _optional_number(
                "Score rescaling k", placeholder="off (set with sigma)"
            )
            c["rescale_sigma"] = _optional_number(
                "Score rescaling sigma", placeholder="off (set with k)"
            )
        with gr.Row():
            c["speaker_kv_scale"] = _optional_number(
                "Speaker K/V scale", placeholder="off (>1 strengthens the speaker)"
            )
            c["speaker_kv_min_t"] = _optional_number(
                "Speaker K/V scaling down to t",
                placeholder=f"default: {DEFAULT_SPEAKER_KV_MIN_T:g}",
            )
            c["speaker_kv_max_layers"] = _optional_number(
                "Speaker K/V scaling layers", placeholder="all layers"
            )


def _build_advanced_section(c: dict[str, Any], w: dict[str, Any]) -> None:
    d = REQUEST_DEFAULTS
    with gr.Accordion("詳細設定", open=False):
        _build_rf_section(c, w)
        with gr.Group():
            gr.Markdown("**参照音声の処理**")
            with gr.Row():
                c["ref_normalize_db"] = gr.Number(
                    label="参照音声の音量目標（dB）",
                    info="空欄なら音量を変更しません。",
                    value=d["ref_normalize_db"],
                    placeholder="off",
                )
                c["ref_ensure_max"] = gr.Checkbox(
                    label="ピークが1を超える参照音声を下げる",
                    info="音量目標が空欄の場合に適用します。",
                    value=d["ref_ensure_max"],
                )
                c["max_ref_seconds"] = _optional_number(
                    "参照音声の最大秒数", placeholder="チェックポイント上限（0以下で制限なし）"
                )
        with gr.Group():
            gr.Markdown("**上限設定**")
            with gr.Row():
                c["max_seconds"] = _optional_number(
                    "最大秒数",
                    placeholder=_max_seconds_placeholder(UNLOADED_TRAITS),
                )
                c["max_text_len"] = _optional_number(
                    "最大テキストトークン", placeholder="チェックポイント上限"
                )
                c["max_voice_len"] = _optional_number(
                    "最大声説明トークン", placeholder="チェックポイント上限"
                )
                c["max_style_len"] = _optional_number(
                    "最大話し方トークン", placeholder="チェックポイント上限"
                )
        with gr.Group():
            gr.Markdown("**復号設定**")
            with gr.Row():
                c["context_kv_cache"] = gr.Checkbox(
                    label="コンテキストK/Vキャッシュ",
                    info="テキストと話者の投影を事前計算して高速化します。",
                    value=d["context_kv_cache"],
                )
                c["decode_mode"] = gr.Dropdown(
                    label="復号モード",
                    info="順次：候補を1件ずつ生成、バッチ：全候補をまとめて生成。",
                    choices=[("順次", "sequential"), ("バッチ", "batch")], allow_custom_value=False,
                    value=d["decode_mode"],
                )
                c["trim_tail"] = gr.Checkbox(
                    label="無音の末尾を切る",
                    info="潜在表現が一定になる末尾を候補ごとに切り取ります。",
                    value=d["trim_tail"],
                )
            with gr.Row():
                c["tail_window_size"] = gr.Number(
                    label="末尾判定幅（フレーム）", value=d["tail_window_size"], precision=0
                )
                c["tail_std_threshold"] = gr.Number(
                    label="末尾の標準偏差しきい値", value=d["tail_std_threshold"]
                )
                c["tail_mean_threshold"] = gr.Number(
                    label="末尾の平均しきい値", value=d["tail_mean_threshold"]
                )


def _build_output_section(w: dict[str, Any]) -> list[gr.Audio]:
    w["generate_button"] = gr.Button("生成する", variant="primary")
    audios: list[gr.Audio] = []
    for first in range(0, MAX_CANDIDATES, AUDIO_COLUMNS):
        with gr.Row():
            for i in range(first, min(first + AUDIO_COLUMNS, MAX_CANDIDATES)):
                audios.append(
                    gr.Audio(
                        label=f"候補{i + 1}",
                        type="filepath",
                        interactive=False,
                        visible=i == 0,
                        min_width=200,
                        waveform_options=WAVEFORM_OPTIONS,
                    )
                )
    with gr.Accordion("ログ", open=False):
        with gr.Row():
            w["used_seed"] = gr.Textbox(label="使用したシード", interactive=False, scale=1)
            w["messages"] = gr.Textbox(label="メッセージ", lines=6, interactive=False, scale=3)
            w["timings"] = gr.Textbox(label="処理時間", lines=6, interactive=False, scale=2)
    return audios


# Controls whose look depends on the loaded checkpoint, in the order of trait_updates().
TRAIT_OUTPUTS = (
    "voice_caption",
    "voice_caption_unsupported",
    "rf_panel",
    "meanflow_note",
    "num_steps",
    "duration_mode",
    "seconds",
    "duration_scale",
    "max_seconds",
)


def trait_updates(traits: CheckpointTraits, values: Values) -> dict[str, Any]:
    """How the controls named in TRAIT_OUTPUTS change for a checkpoint with ``traits``."""
    shown = speaker_panel_visibility(values["speaker_source"], traits)
    duration_mode = duration_mode_for(traits, values["duration_mode"])
    manual = duration_mode == DURATION_MANUAL
    return {
        **{
            name: gr.update(visible=shown[name])
            for name in ("voice_caption", "voice_caption_unsupported")
        },
        "rf_panel": gr.update(visible=not traits.is_meanflow),
        "meanflow_note": gr.update(visible=traits.is_meanflow),
        "num_steps": gr.update(placeholder=_steps_placeholder(traits)),
        "duration_mode": gr.update(
            value=duration_mode,
            interactive=traits.has_duration_predictor,
            info=""
            if traits.has_duration_predictor
            else "This checkpoint has no Duration Predictor.",
        ),
        "seconds": gr.update(
            maximum=traits.max_seconds,
            value=clamp_seconds(values["seconds"], traits),
            visible=manual,
        ),
        "duration_scale": gr.update(visible=not manual),
        "max_seconds": gr.update(
            value=_max_seconds_text(values["max_seconds"], traits),
            placeholder=_max_seconds_placeholder(traits),
        ),
    }


def candidate_updates(paths: list[str]) -> list[Any]:
    """One update per candidate player: the generated ones shown, the rest hidden."""
    return [
        gr.update(value=paths[i], visible=True)
        if i < len(paths)
        else gr.update(value=None, visible=i == 0)
        for i in range(MAX_CANDIDATES)
    ]


def build_ui(
    *,
    checkpoint: str = DEFAULT_HF_CHECKPOINT,
    output_dir: str | Path = "gradio_outputs",
    codec_repo: str = KEY_DEFAULTS["codec_repo"],
    model_precision: str = KEY_DEFAULTS["model_precision"],
    codec_precision: str = KEY_DEFAULTS["codec_precision"],
    model_fp16_accum: bool = KEY_DEFAULTS["model_fp16_accum"],
    model_deterministic: bool = KEY_DEFAULTS["model_deterministic"],
    decoder_fp16_accum: bool = KEY_DEFAULTS["decoder_fp16_accum"],
) -> tuple[gr.Blocks, dict[str, Any]]:
    """The page and its named controls."""
    # c: the controls whose values the actions read, by name; w: the other widgets.
    c: dict[str, Any] = {}
    w: dict[str, Any] = {}
    with gr.Blocks(title="moemoe_maker") as demo:
        gr.Markdown(
            "# moemoe_maker\nテキストと声を選んで、生成するだけ。",
            elem_classes=["app-header"],
        )
        # Traits of the checkpoint this browser session last loaded.
        traits_state = gr.State(UNLOADED_TRAITS)
        _build_model_section(
            c,
            w,
            checkpoint=checkpoint,
            codec_repo=codec_repo,
            model_precision=model_precision,
            codec_precision=codec_precision,
            model_fp16_accum=model_fp16_accum,
            model_deterministic=model_deterministic,
            decoder_fp16_accum=decoder_fp16_accum,
        )
        _build_text_section(c)
        _build_condition_section(c, w)
        _build_length_section(c)
        _build_advanced_section(c, w)
        audios = _build_output_section(w)

        # Gradio passes a set of inputs as one {component: value} mapping.
        inputs = set(c.values())
        widgets = {**c, **w}

        def named(data: dict) -> dict[str, Any]:
            return {name: data[component] for name, component in c.items()}

        @_readable_errors
        def on_load(data: dict):
            values = named(data)
            runtime, loaded_now = load_runtime(values)
            traits = CheckpointTraits.of(runtime)
            updates = trait_updates(traits, values)
            status = describe_runtime(runtime, loaded_now=loaded_now)
            return [status, traits] + [updates[name] for name in TRAIT_OUTPUTS]

        @_readable_errors
        def on_generate(data: dict, progress=gr.Progress()):  # noqa: B008
            paths, result = generate(
                named(data),
                output_dir=Path(output_dir),
                step_callback=lambda done, total: progress((done, total), desc="Sampling"),
            )
            return [
                *candidate_updates(paths),
                str(result.used_seed),
                "\n".join(result.messages),
                format_timings(result),
            ]

        @_readable_errors
        def on_unload():
            clear_cached_runtime()
            return "No model loaded."

        def on_speaker_source(source: str, traits: CheckpointTraits):
            shown = speaker_panel_visibility(source, traits)
            return [gr.update(visible=shown[name]) for name in SPEAKER_PANELS]

        load_outputs = [w["status"], traits_state, *(widgets[name] for name in TRAIT_OUTPUTS)]
        # Every session shares the one cached runtime: loading, unloading and generating
        # run one at a time across all of them.
        exclusive = {"concurrency_id": RUNTIME_CONCURRENCY_ID, "concurrency_limit": 1}
        w["load_button"].click(
            on_load, inputs=inputs, outputs=load_outputs, api_name="load_model", **exclusive
        )
        w["unload_button"].click(
            on_unload, outputs=[w["status"]], api_name="unload_model", **exclusive
        )
        # Generating loads the model first if needed, so the page shows the controls of
        # the checkpoint before the request is read from it.
        w["generate_button"].click(
            on_load, inputs=inputs, outputs=load_outputs, api_visibility="private", **exclusive
        ).success(
            on_generate,
            inputs=inputs,
            outputs=[*audios, w["used_seed"], w["messages"], w["timings"]],
            api_name="generate",
            **exclusive,
        )
        c["speaker_source"].change(
            on_speaker_source,
            inputs=[c["speaker_source"], traits_state],
            outputs=[widgets[name] for name in SPEAKER_PANELS],
            api_visibility="private",
        )
    return demo, c


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Gradio web UI for Irodori-TTS.", allow_abbrev=False
    )
    parser.add_argument(
        "--checkpoint",
        default=DEFAULT_HF_CHECKPOINT,
        help="Checkpoint the page starts with: a local .safetensors / .pt path or a Hugging "
        "Face repo id (owner/repo or owner/repo/subfolder).",
    )
    parser.add_argument(
        "--output-dir", default="gradio_outputs", help="Directory the generated WAVs are saved to."
    )
    parser.add_argument("--codec-repo", default=KEY_DEFAULTS["codec_repo"])
    for name in ("model", "codec"):
        parser.add_argument(
            f"--{name}-precision",
            choices=RUNTIME_PRECISIONS,
            default=KEY_DEFAULTS[f"{name}_precision"],
        )
    for name in ("model", "decoder"):
        parser.add_argument(
            f"--{name}-fp16-accum",
            action=argparse.BooleanOptionalAction,
            default=KEY_DEFAULTS[f"{name}_fp16_accum"],
        )
    parser.add_argument(
        "--model-deterministic",
        action=argparse.BooleanOptionalAction,
        default=KEY_DEFAULTS["model_deterministic"],
        help="Start with deterministic model inference selected.",
    )
    parser.add_argument("--server-name", default="127.0.0.1")
    parser.add_argument("--server-port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--debug", action="store_true")
    return parser


def launch_options(args: argparse.Namespace) -> dict[str, Any]:
    """The arguments of ``launch()``. The page plays the generated WAVs from the output
    directory, which the server may only serve when it is listed as allowed."""
    os.environ.setdefault("IRODORI_ATTENTION_BACKEND", "sdpa")
    os.environ.setdefault("IRODORI_SDPA_CUDNN", "0")
    os.environ.setdefault("IRODORI_DISABLE_TRITON", "1")
    return {
        "server_name": args.server_name,
        "server_port": args.server_port,
        "share": bool(args.share),
        "debug": bool(args.debug),
        "css": TAG_HELPER_CSS,
        "head": tag_autocomplete_head(load_tag_suggestions()) + RESPONSIVE_LAYOUT_HEAD,
        "allowed_paths": [str(Path(args.output_dir).expanduser().resolve())],
        "favicon_path": str(FAVICON_PATH) if FAVICON_PATH.exists() else None,
    }


def main() -> None:
    args = build_parser().parse_args()
    demo, _ = build_ui(
        checkpoint=args.checkpoint,
        output_dir=args.output_dir,
        codec_repo=args.codec_repo,
        model_precision=args.model_precision,
        codec_precision=args.codec_precision,
        model_fp16_accum=args.model_fp16_accum,
        model_deterministic=args.model_deterministic,
        decoder_fp16_accum=args.decoder_fp16_accum,
    )
    demo.queue(default_concurrency_limit=1)
    demo.launch(**launch_options(args))


if __name__ == "__main__":
    main()
