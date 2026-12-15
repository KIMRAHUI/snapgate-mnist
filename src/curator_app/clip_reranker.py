"""CLIP multimodal image-text reranker using Hugging Face transformers."""

from __future__ import annotations

import io
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import httpx2  # Pydantic이 유지보수하는 httpx 포크 (OS 인증서 저장소 기반 검증, huggingface-hub와 공용)
import numpy as np
from PIL import Image

from curator_app.schemas import PhotoCandidate, RankedPhoto

logger = logging.getLogger(__name__)


def compute_cosine_similarities(
    text_embedding: np.ndarray,
    image_embeddings: np.ndarray,
) -> np.ndarray:
    """Compute cosine similarities between a 1D text vector and (N, D) image vectors."""
    t = np.asarray(text_embedding, dtype=np.float32).reshape(-1)
    imgs = np.asarray(image_embeddings, dtype=np.float32)
    if imgs.ndim != 2 or imgs.shape[1] != t.shape[0]:
        raise ValueError(f"Incompatible shapes: text {t.shape}, images {imgs.shape}")

    t_norm = t / max(float(np.linalg.norm(t)), 1e-8)
    img_norms = np.maximum(np.linalg.norm(imgs, axis=1, keepdims=True), 1e-8)
    imgs_norm = imgs / img_norms
    sims: np.ndarray = imgs_norm @ t_norm
    return sims


def similarity_to_match_percent(similarity: float) -> float:
    """Map typical CLIP cosine similarity [0.15, 0.36] into an intuitive 50..99% score."""
    scaled = (similarity - 0.15) / (0.35 - 0.15)
    clamped = min(max(scaled, 0.0), 1.0)
    return round(50.0 + clamped * 49.0, 1)


def _download_pil_image(url: str, timeout: float = 10.0) -> Image.Image | None:
    try:
        with httpx2.Client(follow_redirects=True, timeout=timeout) as client:
            resp = client.get(url)
            resp.raise_for_status()
            return Image.open(io.BytesIO(resp.content)).convert("RGB")
    except Exception as exc:
        logger.debug("Thumbnail download failed for %s: %s", url, exc)
        return None


class ClipReranker:
    """Loads a Hugging Face CLIP model once and reranks candidate photos by text similarity."""

    def __init__(self, model_id: str = "openai/clip-vit-base-patch32") -> None:
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self._torch = torch
        self._model_id = model_id
        self._processor: Any = CLIPProcessor.from_pretrained(model_id)
        self._model: Any = CLIPModel.from_pretrained(model_id)
        self._model.eval()
        logger.info("Loaded CLIP model: %s", model_id)

    @property
    def model_id(self) -> str:
        return self._model_id

    def rerank(
        self,
        prompt: str,
        candidates: list[PhotoCandidate],
        top_k: int = 6,
    ) -> list[RankedPhoto]:
        """Download candidate thumbnails in parallel, encode with CLIP, and return Top-K."""
        if not candidates:
            return []

        with ThreadPoolExecutor(max_workers=6) as pool:
            pil_images = list(pool.map(lambda c: _download_pil_image(c.thumb_url), candidates))

        valid_pairs = [
            (cand, img)
            for cand, img in zip(candidates, pil_images, strict=True)
            if img is not None
        ]
        if not valid_pairs:
            return [
                RankedPhoto(photo=c, similarity=0.0, match_percent=50.0)
                for c in candidates[:top_k]
            ]

        valid_candidates = [p[0] for p in valid_pairs]
        images = [p[1] for p in valid_pairs]

        with self._torch.no_grad():
            inputs = self._processor(
                text=[prompt],
                images=images,
                return_tensors="pt",
                padding=True,
                truncation=True,
            )
            outputs = self._model(**inputs)
            text_emb = outputs.text_embeds[0].cpu().numpy()
            img_embs = outputs.image_embeds.cpu().numpy()

        sims = compute_cosine_similarities(text_emb, img_embs)
        ranked = [
            RankedPhoto(
                photo=cand,
                similarity=float(sim),
                match_percent=similarity_to_match_percent(float(sim)),
            )
            for cand, sim in zip(valid_candidates, sims, strict=True)
        ]
        ranked.sort(key=lambda item: item.similarity, reverse=True)
        return ranked[:top_k]
