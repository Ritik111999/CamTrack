"""100% local event-triggered Vision-Language AI via Ollama (zero cloud APIs).

Never runs per-frame so live FPS stays untouched. Runs strictly on demand when
the user clicks "Describe Scene" or "Ask AI", or when an alert verification fires.
"""

import base64
import time
from collections import deque
from typing import Deque, List, Optional

import cv2
import httpx
import numpy as np

from app.core.logging import get_logger

logger = get_logger(__name__)

OLLAMA_BASE = "http://127.0.0.1:11434"
VISION_HINTS = ("moondream", "qwen2.5vl", "qwen2-vl", "llava", "llama3.2-vision", "gemma3", "smolvlm", "minicpm-v", "bakllava")


class LocalVLMService:
    """Thin client over local Ollama API for scene captioning, smart search, and alert verification."""

    def __init__(self, base_url: str = OLLAMA_BASE):
        self.base_url = base_url.rstrip("/")
        self.captions: Deque[dict] = deque(maxlen=40)

    def get_status(self) -> dict:
        try:
            resp = httpx.get(f"{self.base_url}/api/tags", timeout=2.0)
            resp.raise_for_status()
            models = [m.get("name", "") for m in resp.json().get("models", [])]
            vision_models = [m for m in models if any(h in m.lower() for h in VISION_HINTS)]
            return {
                "ollama_running": True,
                "models": models,
                "vision_models": vision_models,
                "recommended_model": vision_models[0] if vision_models else None,
                "install_hint": None if vision_models else "ollama pull moondream",
            }
        except Exception as exc:
            return {
                "ollama_running": False,
                "models": [],
                "vision_models": [],
                "recommended_model": None,
                "install_hint": "ollama serve && ollama pull moondream",
                "error": str(exc),
            }

    @staticmethod
    def _encode_frame_b64(frame_bgr: np.ndarray, max_w: int = 768) -> str:
        h, w = frame_bgr.shape[:2]
        if w > max_w:
            scale = max_w / float(w)
            frame_bgr = cv2.resize(frame_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ok:
            raise ValueError("Failed to encode snapshot JPEG.")
        return base64.b64encode(buf.tobytes()).decode("ascii")

    def describe_scene(
        self,
        frame_bgr: np.ndarray,
        prompt: Optional[str] = None,
        model: Optional[str] = None,
        trigger: str = "manual",
    ) -> dict:
        st = self.get_status()
        if not st["ollama_running"]:
            return {"ok": False, "error": "Local Ollama server is not running.", "install_hint": st["install_hint"]}
        chosen = model or st.get("recommended_model")
        if not chosen:
            return {
                "ok": False,
                "error": "No vision model found in Ollama yet (installed models are text-only).",
                "models": st.get("models", []),
                "install_hint": "ollama pull moondream",
            }
        ask = (prompt or "").strip() or (
            "Describe this indoor/CCTV scene briefly in 1-2 factual sentences. "
            "Focus on how many people are visible, their posture/activity, and notable objects. "
            "Do NOT guess identities or names."
        )
        try:
            img_b64 = self._encode_frame_b64(frame_bgr)
            resp = httpx.post(
                f"{self.base_url}/api/generate",
                json={"model": chosen, "prompt": ask, "images": [img_b64], "stream": False},
                timeout=45.0,
            )
            resp.raise_for_status()
            text = (resp.json().get("response") or "").strip()
            entry = {
                "text": text,
                "prompt": ask,
                "model": chosen,
                "trigger": trigger,
                "ts": time.time(),
            }
            self.captions.appendleft(entry)
            return {"ok": True, **entry}
        except Exception as exc:
            logger.warning("Local VLM describe error: %s", exc)
            return {"ok": False, "error": str(exc), "model": chosen}

    def ask_over_captions_or_frame(
        self,
        question: str,
        frame_bgr: Optional[np.ndarray] = None,
        recent_events: Optional[List[str]] = None,
    ) -> dict:
        """Answer plain-English queries over the live frame (if vision model available) or event log."""
        q = question.strip()
        if not q:
            return {"ok": False, "error": "Please enter a question."}
        st = self.get_status()
        if st["ollama_running"] and st.get("recommended_model") and frame_bgr is not None:
            return self.describe_scene(frame_bgr, prompt=q, trigger="smart_search")

        # Fallback: search local captions & recent events with text-only Ollama model if available
        corpus = [c["text"] for c in list(self.captions)[:15]] + (recent_events or [])[:25]
        if st["ollama_running"] and st.get("models") and corpus:
            text_model = st["models"][0]
            prompt = (
                "Based ONLY on these logged scene observations and events, answer concisely:\n"
                + "\n".join(f"- {line}" for line in corpus)
                + f"\n\nQuestion: {q}"
            )
            try:
                resp = httpx.post(
                    f"{self.base_url}/api/generate",
                    json={"model": text_model, "prompt": prompt, "stream": False},
                    timeout=30.0,
                )
                resp.raise_for_status()
                return {"ok": True, "text": (resp.json().get("response") or "").strip(), "model": text_model, "trigger": "log_search"}
            except Exception as exc:
                return {"ok": False, "error": str(exc)}

        # Instant keyword match fallback when Ollama is idle or no vision model pulled
        words = [w.lower() for w in q.split() if len(w) > 2]
        hits = [line for line in corpus if any(w in line.lower() for w in words)]
        return {
            "ok": True,
            "text": ("\n".join(hits[:6]) if hits else "No matching captions yet. Run `ollama pull moondream` for live visual Q&A."),
            "model": "keyword-fallback",
            "trigger": "keyword_search",
            "install_hint": st.get("install_hint"),
        }
