"""FastAPI service for Kai Model (deployment layer).

Endpoints:
  GET  /health   service, checkpoint, PyTorch/CUDA status (loads no model)
  POST /chat     {"question": "..."} -> {"answer": "..."}

FastAPI is optional.  Importing this module without it succeeds with
``FASTAPI_AVAILABLE = False`` and ``app = None``; calling ``create_app()``
then raises an informative error.  The model checkpoint is loaded lazily on
the first chat request, so importing the module and checking health stay
cheap and never pretend a missing checkpoint is ready.

Run locally after ``pip install fastapi uvicorn pydantic``::

    PYTHONPATH=src uvicorn kai_model.api:app --host 127.0.0.1 --port 8000

Checkpoint location defaults to ``<project>/checkpoints`` and can be changed
with the ``KAI_MODEL_CHECKPOINT_DIR`` environment variable.  CORS is disabled
unless ``KAI_API_CORS_ORIGINS`` contains a comma-separated origin list.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any, Callable

try:  # Optional deployment dependency.
    from fastapi import FastAPI, HTTPException
    from fastapi.middleware.cors import CORSMiddleware
    from pydantic import BaseModel, Field, model_validator

    FASTAPI_AVAILABLE = True
    _FASTAPI_IMPORT_ERROR: Exception | None = None
except Exception as exc:  # ImportError, or a broken FastAPI/Pydantic install.
    FastAPI = None  # type: ignore[assignment,misc]
    HTTPException = None  # type: ignore[assignment,misc]
    CORSMiddleware = None  # type: ignore[assignment,misc]
    BaseModel = object  # type: ignore[assignment,misc]
    Field = None  # type: ignore[assignment]
    model_validator = None  # type: ignore[assignment]
    FASTAPI_AVAILABLE = False
    _FASTAPI_IMPORT_ERROR = exc

_FASTAPI_INSTALL_MESSAGE = (
    "FastAPI is not installed or could not be imported. Install the API "
    "dependencies with `pip install fastapi uvicorn pydantic`, then run "
    "`PYTHONPATH=src uvicorn kai_model.api:app --port 8000`."
)

AnswerFunction = Callable[[str, float], str]


def _require_fastapi() -> None:
    if not FASTAPI_AVAILABLE:
        raise RuntimeError(_FASTAPI_INSTALL_MESSAGE) from _FASTAPI_IMPORT_ERROR


def default_checkpoint_dir() -> Path:
    """Resolve the checkpoint directory (environment override first)."""

    configured = os.environ.get("KAI_MODEL_CHECKPOINT_DIR")
    if configured:
        return Path(configured).expanduser()
    # src/kai_model/api.py -> project root is two parents above src/.
    return Path(__file__).resolve().parents[2] / "checkpoints"


class _CheckpointAnswerService:
    """Lazily load the NumPy checkpoint once and answer through cli.answer."""

    def __init__(self, checkpoint_dir: Path):
        self.checkpoint_dir = checkpoint_dir
        self._lock = threading.Lock()
        self._model: Any | None = None
        self._tokenizer: Any | None = None

    @property
    def checkpoint_ready(self) -> bool:
        return (self.checkpoint_dir / "kai-model.npz").is_file() and (
            self.checkpoint_dir / "tokenizer.json"
        ).is_file()

    def _load(self) -> tuple[Any, Any]:
        if self._model is not None and self._tokenizer is not None:
            return self._model, self._tokenizer
        with self._lock:
            if self._model is None or self._tokenizer is None:
                if not self.checkpoint_ready:
                    raise FileNotFoundError(
                        "Kai Model checkpoint not found in "
                        f"{self.checkpoint_dir} (expected kai-model.npz and "
                        "tokenizer.json). Train first or set "
                        "KAI_MODEL_CHECKPOINT_DIR."
                    )
                from .model import KaiModel
                from .tokenizer import BPETokenizer

                self._model = KaiModel.load(
                    self.checkpoint_dir / "kai-model.npz"
                )
                self._tokenizer = BPETokenizer.load(
                    self.checkpoint_dir / "tokenizer.json"
                )
        return self._model, self._tokenizer

    def __call__(self, question: str, temperature: float) -> str:
        from .cli import answer

        model, tokenizer = self._load()
        return answer(model, tokenizer, question, temperature=temperature)


if FASTAPI_AVAILABLE:

    class ChatRequest(BaseModel):
        """Chat input. ``message`` is accepted as an alias for ``question``."""

        question: str | None = Field(default=None, min_length=1, max_length=8000)
        message: str | None = Field(default=None, min_length=1, max_length=8000)
        temperature: float = Field(default=0.7, ge=0.0, le=2.0)

        @model_validator(mode="after")
        def _one_question(self) -> "ChatRequest":
            values = {
                value.strip()
                for value in (self.question, self.message)
                if value and value.strip()
            }
            if not values:
                raise ValueError("question is required")
            if len(values) > 1:
                raise ValueError("send only one of question or message")
            self.question = values.pop()
            return self

    class ChatResponse(BaseModel):
        answer: str
        model: str = "kai-model"

    class HealthResponse(BaseModel):
        status: str
        checkpoint_ready: bool
        checkpoint_dir: str
        fastapi_available: bool = True
        torch: dict[str, Any]

else:
    ChatRequest = None  # type: ignore[assignment,misc]
    ChatResponse = None  # type: ignore[assignment,misc]
    HealthResponse = None  # type: ignore[assignment,misc]


def create_app(
    answer_fn: AnswerFunction | None = None,
    *,
    checkpoint_dir: str | Path | None = None,
) -> Any:
    """Create the FastAPI app.

    ``answer_fn`` can be injected for tests or an alternative runtime; it
    receives ``(question, temperature)`` and returns the answer text.  By
    default the saved Kai Model checkpoint is loaded lazily.
    """

    _require_fastapi()
    resolved_dir = (
        Path(checkpoint_dir).expanduser()
        if checkpoint_dir is not None
        else default_checkpoint_dir()
    )
    service = _CheckpointAnswerService(resolved_dir)
    answer = answer_fn or service

    app = FastAPI(
        title="Kai Model API",
        version="1.0.0",
        description="Sujal's own small AI model, served with FastAPI.",
    )

    cors_origins = [
        origin.strip()
        for origin in os.environ.get("KAI_API_CORS_ORIGINS", "").split(",")
        if origin.strip()
    ]
    if cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=cors_origins,
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type"],
        )

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health() -> dict[str, Any]:
        from .torch_model import torch_status

        ready = service.checkpoint_ready or answer_fn is not None
        return {
            "status": "ok" if ready else "degraded",
            "checkpoint_ready": service.checkpoint_ready,
            "checkpoint_dir": str(resolved_dir),
            "fastapi_available": True,
            "torch": torch_status(),
        }

    @app.post("/chat", response_model=ChatResponse, tags=["chat"])
    def chat(request: ChatRequest) -> dict[str, str]:
        question = (request.question or "").strip()
        if not question:  # Defensive; Pydantic validation normally catches it.
            raise HTTPException(status_code=422, detail="question is required")
        try:
            text = answer(question, request.temperature)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=500, detail="Kai Model could not answer this request."
            ) from exc
        return {"answer": str(text), "model": "kai-model"}

    return app


# ASGI entry point for `uvicorn kai_model.api:app`.  None when FastAPI is not
# installed, so plain imports of this module never fail.
app = create_app() if FASTAPI_AVAILABLE else None


def run(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Run the API with Uvicorn (both are optional dependencies)."""

    _require_fastapi()
    try:
        import uvicorn
    except Exception as exc:
        raise RuntimeError(
            "Uvicorn is not installed. Install it with `pip install uvicorn`."
        ) from exc
    uvicorn.run(create_app(), host=host, port=port)


if __name__ == "__main__":
    run()


__all__ = [
    "FASTAPI_AVAILABLE",
    "ChatRequest",
    "ChatResponse",
    "HealthResponse",
    "app",
    "create_app",
    "default_checkpoint_dir",
    "run",
]
