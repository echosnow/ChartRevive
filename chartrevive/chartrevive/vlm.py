"""Optional VLM arbitration hook.

The deterministic pipeline stays the primary path.  When a VLM endpoint is
configured (any OpenAI-compatible ``/chat/completions`` server), it can be
asked a *second opinion* about ambiguous structures, e.g. "is this a stacked
bar or a normal bar?"  The answer is advisory: it is stored in provenance and
never silently replaces calibrated numeric extraction.

Configuration (environment variables):
    CHARTREVIVE_VLM_BASE_URL   e.g. http://127.0.0.1:8000/v1
    CHARTREVIVE_VLM_API_KEY    optional
    CHARTREVIVE_VLM_MODEL      e.g. qwen2.5-vl-7b-instruct
"""

from __future__ import annotations

import base64
import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass

import cv2
import numpy as np

from chartrevive.vision.plot_area import PlotArea


@dataclass
class VLMConfig:
    base_url: str
    model: str
    api_key: str = ""
    timeout: float = 60.0

    @property
    def endpoint(self) -> str:
        return self.base_url.rstrip("/") + "/chat/completions"


def config_from_env() -> VLMConfig | None:
    base_url = os.environ.get("CHARTREVIVE_VLM_BASE_URL", "").strip()
    model = os.environ.get("CHARTREVIVE_VLM_MODEL", "").strip()
    if not base_url or not model:
        return None
    return VLMConfig(
        base_url=base_url,
        model=model,
        api_key=os.environ.get("CHARTREVIVE_VLM_API_KEY", "").strip(),
    )


def available() -> bool:
    return config_from_env() is not None


def _encode_png(image: np.ndarray) -> str:
    ok, buffer = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("could not encode image for VLM")
    return base64.b64encode(buffer.tobytes()).decode("ascii")


def ask_json(image: np.ndarray, prompt: str, config: VLMConfig | None = None) -> dict | None:
    """Send one image + prompt to the configured VLM and parse a JSON reply."""
    config = config or config_from_env()
    if config is None:
        return None
    payload = {
        "model": config.model,
        "temperature": 0.0,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{_encode_png(image)}"},
                    },
                ],
            }
        ],
    }
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        config.endpoint,
        data=data,
        headers={
            "Content-Type": "application/json",
            **({"Authorization": f"Bearer {config.api_key}"} if config.api_key else {}),
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=config.timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, ValueError, OSError):
        return None
    try:
        content = body["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        return None
    if isinstance(content, list):  # some servers return content parts
        content = " ".join(part.get("text", "") for part in content if isinstance(part, dict))
    start, end = content.find("{"), content.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        parsed = json.loads(content[start : end + 1])
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def arbitrate_structure(
    image: np.ndarray,
    area: PlotArea,
    rule_report: dict,
    config: VLMConfig | None = None,
) -> dict | None:
    """Ask a VLM to confirm/deny the rule-based structure decision."""
    roi = area.crop(image)
    prompt = (
        "You are auditing a scientific chart-extraction tool. "
        "Look at the plot area image. The rule-based detector reported: "
        f"{json.dumps(rule_report, ensure_ascii=False)}. "
        "Answer with JSON only: {\"family\": one of line|scatter|bar|stacked_bar|"
        "heatmap|multi_panel|unsupported, \"supported\": true|false, "
        "\"confidence\": 0..1, \"reason\": short string}."
    )
    return ask_json(roi, prompt, config)
