from __future__ import annotations

import asyncio
import hashlib
import random
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import httpx


@dataclass
class DetectionResult:
    detector_name: str
    model_version: str
    ai_probability: float
    classification: str
    raw_json: dict[str, Any]


class BaseDetector(ABC):
    name: str = "base"

    def __init__(self, api_key: str, ai_threshold: float = 0.50) -> None:
        self.api_key = api_key
        self.ai_threshold = ai_threshold

    def classify(self, prob: float) -> str:
        return "ai" if prob >= self.ai_threshold else "human"

    @abstractmethod
    async def detect(self, client: httpx.AsyncClient, text: str) -> DetectionResult:
        raise NotImplementedError

    async def detect_with_retry(
        self,
        client: httpx.AsyncClient,
        text: str,
        max_retries: int = 4,
    ) -> DetectionResult:
        delay = 2.0
        last_exc: Exception | None = None
        for attempt in range(max_retries + 1):
            try:
                return await self.detect(client, text)
            except httpx.HTTPStatusError as exc:
                last_exc = exc
                if exc.response.status_code in (429, 500, 502, 503, 504) and attempt < max_retries:
                    await asyncio.sleep(delay + random.uniform(0.1, 0.8))
                    delay = min(delay * 2, 32.0)
                    continue
                raise
            except (httpx.RequestError, asyncio.TimeoutError) as exc:
                last_exc = exc
                if attempt < max_retries:
                    await asyncio.sleep(delay + random.uniform(0.1, 0.8))
                    delay = min(delay * 2, 32.0)
                    continue
                raise
        assert last_exc is not None
        raise last_exc


class GPTZeroDetector(BaseDetector):
    name = "gptzero"
    endpoint = "https://api.gptzero.me/v2/predict/text"

    async def detect(self, client: httpx.AsyncClient, text: str) -> DetectionResult:
        resp = await client.post(
            self.endpoint,
            headers={"x-api-key": self.api_key, "Content-Type": "application/json"},
            json={"document": text},
            timeout=30.0,
        )
        resp.raise_for_status()
        data = resp.json()
        doc = (data.get("documents") or [{}])[0]
        prob = float(doc.get("completely_generated_prob", 0.0))
        model_version = str(data.get("version", "v2"))
        return DetectionResult(
            detector_name=self.name,
            model_version=model_version,
            ai_probability=prob,
            classification=self.classify(prob),
            raw_json=data,
        )


class PangramDetector(BaseDetector):
    name = "pangram"
    endpoint = "https://text.api.pangramlabs.com"

    async def detect(self, client: httpx.AsyncClient, text: str) -> DetectionResult:
        resp = await client.post(
            self.endpoint,
            headers={"x-api-key": self.api_key, "Content-Type": "application/json"},
            json={"text": text},
            timeout=30.0,
        )
        resp.raise_for_status()
        data = resp.json()
        prob = float(data.get("ai_likelihood", data.get("probability", 0.0)))
        model_version = str(data.get("model_version", "pangram-v1"))
        return DetectionResult(
            detector_name=self.name,
            model_version=model_version,
            ai_probability=prob,
            classification=self.classify(prob),
            raw_json=data,
        )


class OriginalityDetector(BaseDetector):
    name = "originality"
    endpoint = "https://api.originality.ai/api/v1/scan/ai"

    async def detect(self, client: httpx.AsyncClient, text: str) -> DetectionResult:
        resp = await client.post(
            self.endpoint,
            headers={"X-OAI-API-KEY": self.api_key, "Content-Type": "application/json"},
            json={"content": text, "aiModelVersion": "3"},
            timeout=30.0,
        )
        resp.raise_for_status()
        data = resp.json()
        score = data.get("score", {})
        prob = float(score.get("ai", 0.0))
        return DetectionResult(
            detector_name=self.name,
            model_version="oai-v3",
            ai_probability=prob,
            classification=self.classify(prob),
            raw_json=data,
        )


class MockDetector(BaseDetector):
    """Deterministic local detector for dry-run testing without API spend."""
    name = "mock"

    async def detect(self, client: httpx.AsyncClient, text: str) -> DetectionResult:
        await asyncio.sleep(random.uniform(0.02, 0.08))
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        prob = round((int(digest[:8], 16) % 1000) / 1000.0, 4)
        return DetectionResult(
            detector_name=self.name,
            model_version="mock-1.0",
            ai_probability=prob,
            classification=self.classify(prob),
            raw_json={"mock": True, "ai_probability": prob},
        )


class LocalRobertaDetector(BaseDetector):
    """Local HuggingFace Desklib DeBERTa-v3-large AI detector (0.936 AUC on English benchmarks)."""
    name = "local"
    model_id = "desklib/ai-text-detector-v1.01"

    def __init__(self, api_key: str, ai_threshold: float = 0.50) -> None:
        super().__init__(api_key, ai_threshold)
        self._model = None
        self._tokenizer = None
        self._device = "cpu"

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            return
        import torch
        import torch.nn as nn
        from transformers import AutoConfig, AutoModel, AutoTokenizer, PreTrainedModel

        class DesklibAIDetectionModel(PreTrainedModel):
            config_class = AutoConfig
            all_tied_weights_keys = {}

            def __init__(self, config):
                super().__init__(config)
                self.model = AutoModel.from_config(config)
                self.classifier = nn.Linear(config.hidden_size, 1)
                self.init_weights()

            def forward(self, input_ids, attention_mask=None, labels=None):
                outputs = self.model(input_ids, attention_mask=attention_mask)
                last_hidden_state = outputs[0]
                input_mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
                sum_embeddings = torch.sum(last_hidden_state * input_mask_expanded, 1)
                sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
                pooled_output = sum_embeddings / sum_mask
                logits = self.classifier(pooled_output)
                return {"logits": logits}

        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self._model = DesklibAIDetectionModel.from_pretrained(self.model_id)
        self._model.to(self._device)
        self._model.eval()

    def _score_sync(self, text: str) -> tuple[float, dict[str, Any]]:
        import torch

        self._ensure_loaded()
        assert self._model is not None and self._tokenizer is not None
        encoded = self._tokenizer(
            text,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        input_ids = encoded["input_ids"].to(self._device)
        attention_mask = encoded["attention_mask"].to(self._device)
        with torch.no_grad():
            outputs = self._model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs["logits"]
            ai_prob = float(torch.sigmoid(logits).item())
        return round(ai_prob, 4), {"model": self.model_id, "device": self._device, "ai_probability": round(ai_prob, 4)}

    async def detect(self, client: httpx.AsyncClient, text: str) -> DetectionResult:
        ai_prob, raw = await asyncio.to_thread(self._score_sync, text)
        return DetectionResult(
            detector_name=self.name,
            model_version=self.model_id,
            ai_probability=ai_prob,
            classification=self.classify(ai_prob),
            raw_json=raw,
        )


def build_detector(name: str, api_key: str, ai_threshold: float) -> BaseDetector:
    key = name.lower().strip()
    if key == "gptzero":
        return GPTZeroDetector(api_key, ai_threshold)
    if key == "pangram":
        return PangramDetector(api_key, ai_threshold)
    if key == "originality":
        return OriginalityDetector(api_key, ai_threshold)
    if key == "local":
        return LocalRobertaDetector(api_key, ai_threshold)
    if key == "mock":
        return MockDetector(api_key, ai_threshold)
    raise ValueError(f"Unsupported detector: {name!r}. Choose gptzero, pangram, originality, local, or mock.")
