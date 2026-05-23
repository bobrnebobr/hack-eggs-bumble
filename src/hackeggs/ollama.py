from __future__ import annotations

import base64
import io
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests
from PIL import Image


DEFAULT_MODEL = "qwen2.5vl:7b"


@dataclass(frozen=True)
class OllamaPrediction:
    label: str
    confidence: float
    evidence: str
    raw_text: str


class OllamaVideoClassifier:
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        base_url: str = "http://localhost:11434",
        timeout: int = 300,
        temperature: float = 0.0,
        num_predict: int = 128,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.temperature = temperature
        self.num_predict = num_predict

    def predict(self, frames: list[Image.Image], classes: list[str], video_path: Path) -> OllamaPrediction:
        prompt = build_prompt(classes=classes, video_name=video_path.name)
        payload = {
            "model": self.model,
            "stream": False,
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                    "images": [image_to_base64(frame) for frame in frames],
                }
            ],
            "options": {
                "temperature": self.temperature,
                "num_predict": self.num_predict,
            },
        }
        response = requests.post(
            f"{self.base_url}/api/chat",
            json=payload,
            timeout=self.timeout,
        )
        response.raise_for_status()
        raw_text = response.json().get("message", {}).get("content", "")
        return parse_prediction(raw_text, classes)


def build_prompt(classes: list[str], video_name: str) -> str:
    label_list = "\n".join(f"- {label}" for label in classes)
    return f"""
You are a boxing action recognition model.
You will see sampled frames from one video: {video_name}.

Choose exactly one label from this closed list:
{label_list}

Return only valid JSON with this schema:
{{"label": "<one label from the list>", "confidence": <number from 0 to 1>, "evidence": "<short visual reason>"}}

Prefer the most specific visible boxing action. If the video is ambiguous, still choose the closest label.
Do not include markdown fences, explanations, or extra keys.
""".strip()


def image_to_base64(image: Image.Image, quality: int = 85) -> str:
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=quality, optimize=True)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def parse_prediction(raw_text: str, classes: list[str]) -> OllamaPrediction:
    payload = extract_json(raw_text)
    label = str(payload.get("label", "")).strip()
    confidence = clamp_float(payload.get("confidence", 0.0))
    evidence = str(payload.get("evidence", "")).strip()

    if label not in classes:
        label = nearest_label(label, classes)
        confidence = min(confidence, 0.35)

    return OllamaPrediction(label=label, confidence=confidence, evidence=evidence, raw_text=raw_text)


def extract_json(text: str) -> dict[str, Any]:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return {}
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}


def nearest_label(label: str, classes: list[str]) -> str:
    normalized = normalize_label(label)
    for candidate in classes:
        if normalized == normalize_label(candidate):
            return candidate
    for candidate in classes:
        candidate_norm = normalize_label(candidate)
        if normalized and (normalized in candidate_norm or candidate_norm in normalized):
            return candidate
    return classes[0]


def normalize_label(label: str) -> str:
    return label.casefold().replace("_", " ").replace("-", " ").strip()


def clamp_float(value: object) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(1.0, parsed))

