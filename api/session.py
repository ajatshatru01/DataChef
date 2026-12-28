"""Framework-free session manager mirroring datachef/persistence/session_store.py."""

from __future__ import annotations

import threading
import time
from typing import Any

import polars as pl
import requests

from datachef import config
from datachef.agent.investigation_agent import InvestigationAgent
from datachef.agent.prompt_builder import PromptBuilder
from datachef.analytics.profiler import DatasetProfiler
from datachef.context.dataset_store import DatasetStore
from datachef.context.models import DatasetProfile, InvestigationState
from datachef.persistence.investigation_record import InvestigationRecord
from datachef.providers.registry import get_provider
from datachef.tools.registry import ToolRegistry


class AppSession:
    """Thread-safe local session container without Streamlit dependency."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.state = InvestigationState()
        self.dataset_store = DatasetStore()
        self.profiler = DatasetProfiler()
        self.record_store = InvestigationRecord()
        self.tool_registry = ToolRegistry()

        self.provider: str = config.PROVIDER.lower()
        self.ollama_host: str = config.OLLAMA_HOST
        self.ollama_model: str = config.OLLAMA_MODEL
        self.hf_api_key: str = config.HF_API_KEY
        self.hf_model_id: str = config.HF_MODEL_ID

    def reset(self) -> str:
        with self._lock:
            self.state = InvestigationState()
            self.dataset_store = DatasetStore()
            self.tool_registry = ToolRegistry()
            return self.state.session_id

    def set_dataframe(self, df: pl.DataFrame, source_path: str) -> DatasetProfile:
        with self._lock:
            self.state = InvestigationState()
            self.dataset_store = DatasetStore()
            self.dataset_store.load_dataframe(df, source_path=source_path)
            profile = self.profiler.profile(df, source_path=source_path)
            self.state.dataset_profile = profile
            return profile

    def active_model(self) -> str:
        if self.provider == "ollama":
            return self.ollama_model
        if self.provider == "huggingface":
            return self.hf_model_id
        return "unknown"

    def list_ollama_models(self, host: str | None = None, timeout: float = 1.5) -> tuple[bool, list[str], str | None]:
        target_host = (host or self.ollama_host).rstrip("/")
        try:
            resp = requests.get(f"{target_host}/api/tags", timeout=timeout)
            if resp.status_code != 200:
                return False, [], f"Ollama returned HTTP {resp.status_code} at {target_host}."
            data = resp.json()
            models = [m.get("name", "") for m in data.get("models", []) if m.get("name")]
            return True, models, None
        except Exception as exc:
            return False, [], f"Cannot reach Ollama at {target_host}: {exc}"

    def provider_status(self) -> dict[str, Any]:
        with self._lock:
            provider = self.provider
            model = self.active_model()
            errors: list[str] = []
            local_models: list[str] = []
            model_available: bool | None = None

            if provider == "ollama":
                reachable, local_models, err = self.list_ollama_models()
                if not reachable:
                    errors.append(err or f"Cannot connect to Ollama at {self.ollama_host}.")
                    model_available = False
                elif not self.ollama_model:
                    errors.append("Ollama model name is required.")
                    model_available = False
                else:
                    matched = any(
                        m == self.ollama_model or m.split(":")[0] == self.ollama_model.split(":")[0]
                        and (":" not in self.ollama_model or m == self.ollama_model)
                        for m in local_models
                    )
                    model_available = matched
                    if not matched:
                        errors.append(
                            f"Model '{self.ollama_model}' is not pulled locally in Ollama. "
                            f"Run `ollama pull {self.ollama_model}` or choose an installed model."
                        )
            elif provider == "huggingface":
                if not self.hf_api_key:
                    errors.append("HF_API_KEY is not set.")
                    model_available = False
                if not self.hf_model_id:
                    errors.append("HF_MODEL_ID is not set.")
                    model_available = False
                if not errors:
                    model_available = True
            else:
                errors.append(f"Unknown provider '{provider}'.")

            return {
                "provider": provider,
                "model": model,
                "ollama_host": self.ollama_host,
                "ollama_model": self.ollama_model,
                "hf_model_id": self.hf_model_id,
                "has_hf_api_key": bool(self.hf_api_key),
                "connected": len(errors) == 0,
                "model_available": model_available,
                "local_models": local_models,
                "errors": errors,
            }

    def update_provider(
        self,
        provider: str,
        ollama_host: str | None = None,
        ollama_model: str | None = None,
        hf_api_key: str | None = None,
        hf_model_id: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            norm = provider.strip().lower()
            if norm not in {"ollama", "huggingface"}:
                raise ValueError(f"Unsupported provider '{provider}'.")
            self.provider = norm
            if ollama_host is not None:
                self.ollama_host = ollama_host.strip().rstrip("/")
            if ollama_model is not None:
                self.ollama_model = ollama_model.strip()
            if hf_api_key is not None and hf_api_key.strip() != "":
                self.hf_api_key = hf_api_key.strip()
            if hf_model_id is not None:
                self.hf_model_id = hf_model_id.strip()
        return self.provider_status()

    def test_provider(self, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        start = time.perf_counter()
        p = payload or {}
        prov = str(p.get("provider") or self.provider).strip().lower()
        if prov == "ollama":
            host = str(p.get("ollama_host") or self.ollama_host).strip().rstrip("/")
            model = str(p.get("ollama_model") or self.ollama_model).strip()
            reachable, models, err = self.list_ollama_models(host=host, timeout=3.0)
            latency_ms = int((time.perf_counter() - start) * 1000)
            if not reachable:
                return {
                    "ok": False,
                    "reachable": False,
                    "model_available": False,
                    "latency_ms": latency_ms,
                    "local_models": [],
                    "message": err or f"Ollama unreachable at {host}.",
                }
            matched = any(
                m == model or (":" not in model and m.split(":")[0] == model)
                for m in models
            )
            return {
                "ok": matched,
                "reachable": True,
                "model_available": matched,
                "latency_ms": latency_ms,
                "local_models": models,
                "message": (
                    f"Connected to {host} · model '{model}' ready."
                    if matched
                    else f"Ollama is running at {host}, but '{model}' is not pulled yet."
                ),
            }
        if prov == "huggingface":
            key = str(p.get("hf_api_key") or self.hf_api_key).strip()
            model = str(p.get("hf_model_id") or self.hf_model_id).strip()
            latency_ms = int((time.perf_counter() - start) * 1000)
            if not key:
                return {
                    "ok": False,
                    "reachable": True,
                    "model_available": False,
                    "latency_ms": latency_ms,
                    "local_models": [],
                    "message": "Enter a Hugging Face API token with Inference Providers permission.",
                }
            return {
                "ok": bool(model),
                "reachable": True,
                "model_available": bool(model),
                "latency_ms": latency_ms,
                "local_models": [],
                "message": f"API key present · target model '{model}'." if model else "HF Model ID is required.",
            }
        return {
            "ok": False,
            "reachable": False,
            "model_available": False,
            "latency_ms": 0,
            "local_models": [],
            "message": f"Unknown provider '{prov}'.",
        }

    def build_agent(self) -> InvestigationAgent:
        with self._lock:
            if not self.dataset_store.is_loaded() or self.state.dataset_profile is None:
                raise RuntimeError("No dataset loaded.")
            df = self.dataset_store.get_frame()
            provider = get_provider(
                provider=self.provider,
                api_key=self.hf_api_key if self.provider == "huggingface" else None,
                model_id=self.active_model(),
                host=self.ollama_host if self.provider == "ollama" else None,
            )
            prompt_builder = PromptBuilder(
                profile=self.state.dataset_profile,
                tool_schemas=self.tool_registry.schemas(),
            )
            return InvestigationAgent(
                provider=provider,
                registry=self.tool_registry,
                prompt_builder=prompt_builder,
                df=df,
                state=self.state,
            )


session = AppSession()
