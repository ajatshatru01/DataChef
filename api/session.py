"""Local browser workspaces and isolated investigation runs."""

from __future__ import annotations

import threading
import time
from ipaddress import ip_address
from typing import Annotated, Any
from urllib.parse import urlsplit
from uuid import UUID, uuid4

import polars as pl
import requests
from fastapi import Cookie, Header, HTTPException, Response

from api.schemas import Error, Job, JobStatus, SessionInfo
from datachef import config
from datachef.agent.investigation_agent import InvestigationAgent
from datachef.agent.prompt_builder import PromptBuilder
from datachef.analytics.discovery_engine import DiscoveryEngine
from datachef.analytics.profiler import DatasetProfiler
from datachef.context.dataset_store import DatasetStore
from datachef.context.models import DatasetProfile, Finding, InvestigationState
from datachef.context.sanitizer import PromptPrivacyConfig
from datachef.persistence.investigation_record import InvestigationRecord
from datachef.providers.registry import get_provider
from datachef.tools.registry import ToolRegistry


def _is_local_ollama(host: str) -> bool:
    """Only label explicit loopback endpoints local. Never resolve DNS here."""
    try:
        url = urlsplit(host)
        if url.scheme not in {"http", "https"} or not url.hostname or "\\" in url.netloc:
            return False
        return url.hostname == "localhost" or ip_address(url.hostname).is_loopback
    except ValueError:
        return False


class RunCancelled(Exception):
    """The client stopped this run or replaced its dataset."""


class Run:
    def __init__(self, run_id: UUID, state: InvestigationState) -> None:
        self.id = run_id
        self.cancelled = threading.Event()
        self.events: list[tuple[str, Any]] = []
        self.status: JobStatus = "running"
        self.error: Error | None = None
        self._event_lock = threading.Lock()
        # Agents append to these lists. Publish only completed, accepted results.
        self.state = InvestigationState(
            session_id=state.session_id,
            dataset_profile=state.dataset_profile,
            conversation_history=list(state.conversation_history),
            history_privacy=state.history_privacy,
        )

    def snapshot(self) -> Job:
        with self._event_lock:
            return Job(
                job_id=self.id,
                session_id=self.state.session_id,
                status=self.status,
                event_count=len(self.events),
                error=self.error,
            )

    def emit(self, name: str, data: Any) -> None:
        with self._event_lock:
            self.check()
            self.events.append((name, data))

    def read(self, offset: int):
        with self._event_lock:
            return self.events[offset:], self.status != "running"

    def finish(self, error: Error | None = None, *, cancelled=False) -> None:
        with self._event_lock:
            if self.status != "running":
                return
            if cancelled:
                self.cancelled.set()
                error = Error(code="cancelled", detail="Run stopped.")
            self.error = error
            self.status = "cancelled" if cancelled else "failed" if error else "completed"
            if error:
                self.events.append(("error", {"code": error.code, "message": error.detail}))
            self.events.append(("done", {"ok": error is None}))

    def check(self) -> None:
        if self.cancelled.is_set():
            raise RunCancelled


class AppSession:
    """Thread-safe local session container without Streamlit dependency."""

    def __init__(self, browser_id: UUID) -> None:
        self._lock = threading.RLock()
        self.state = InvestigationState()
        self.dataset_store = DatasetStore()
        self.profiler = DatasetProfiler()
        self.record_store = InvestigationRecord(config.INVESTIGATION_DIR / str(browser_id))
        self.active_run: Run | None = None
        self.dataset_id: UUID | None = None
        self.jobs: dict[UUID, Run] = {}
        self.last_used = time.monotonic()
        self.tool_registry = ToolRegistry()

        self.provider: str = config.PROVIDER.lower()
        self.ollama_host: str = config.OLLAMA_HOST
        self.ollama_model: str = config.OLLAMA_MODEL
        self.hf_api_key: str = config.HF_API_KEY
        self.hf_model_id: str = config.HF_MODEL_ID
        self.privacy_config: PromptPrivacyConfig = PromptPrivacyConfig.from_config()

    def begin(self, run_id: UUID, session_id: str | None = None) -> Run:
        with self._lock:
            if session_id is not None and session_id != self.state.session_id:
                raise HTTPException(404, "Active session not found.")
            if self.active_run:
                raise RuntimeError("An investigation is already running.")
            if self.state.dataset_profile is None:
                raise ValueError("Load a dataset first.")
            self.active_run = Run(run_id, self.state)
            if session_id is not None:
                if len(self.jobs) >= 8:
                    del self.jobs[next(iter(self.jobs))]
                self.jobs[run_id] = self.active_run
            return self.active_run

    def job(self, job_id: UUID) -> Run:
        with self._lock:
            if job_id not in self.jobs:
                raise HTTPException(404, "Job not found.")
            return self.jobs[job_id]

    def cancel_job(self, job_id: UUID) -> Job:
        with self._lock:
            run = self.job(job_id)
            if self.active_run is run:
                self.cancel()
            return run.snapshot()

    def cancel(self, run_id: UUID | None = None) -> None:
        with self._lock:
            if self.active_run and (run_id is None or run_id == self.active_run.id):
                self.active_run.finish(cancelled=True)
                self.active_run = None

    def complete(self, run: Run, error: Error | None) -> None:
        with self._lock:
            if self.active_run is run:
                run.finish(error)
                self.active_run = None
                self.last_used = time.monotonic()

    def release(self, run: Run) -> None:
        """A disconnected worker may finish after a new run has started."""
        with self._lock:
            if self.active_run is run:
                self.cancel()

    def publish(self, run: Run, finding: Finding) -> None:
        with self._lock:
            if self.active_run is not run or finding.session_id != self.state.session_id:
                raise RunCancelled
            self.record_store.save(finding)
            self.state.findings.append(finding)
            run.emit("finding", finding.model_dump(mode="json"))
            self.state.conversation_history = list(run.state.conversation_history)
            self.state.history_privacy = run.state.history_privacy

    def _prepare_replacement(self) -> None:
        """Called under the workspace lock. Independent jobs require explicit cancellation."""
        run = self.active_run
        if run and self.jobs.get(run.id) is run:
            raise HTTPException(409, "Cancel the running job before changing the workspace.")
        self.cancel()

    def reset(self) -> str:
        with self._lock:
            self._prepare_replacement()
            self.dataset_id = None
            self.state = InvestigationState()
            self.dataset_store = DatasetStore()
            self.tool_registry = ToolRegistry()
            return self.state.session_id

    def dataset(self, dataset_id: UUID | None = None) -> tuple[pl.DataFrame, DatasetProfile]:
        """Read the matching table and profile together, including during replacement."""
        with self._lock:
            profile = self.state.dataset_profile
            if profile is None or (dataset_id is not None and dataset_id != self.dataset_id):
                raise HTTPException(404, "No dataset loaded.")
            return self.dataset_store.get_frame(), profile

    def health(self):
        with self._lock:
            return {
                "status": "ok",
                "version": "1.0.0",
                "session_id": self.state.session_id,
                "dataset_loaded": self.dataset_id is not None,
            }

    def models(self):
        _, local, _ = self.list_ollama_models()
        with self._lock:
            return {
                "provider": self.provider,
                "model": self.active_model(),
                "providers": ["ollama", "huggingface"],
                "local_models": local,
                "hf_model_id": self.hf_model_id,
            }

    def profile(self, dataset_id: UUID):
        with self._lock:
            _, profile = self.dataset(dataset_id)
            return {
                "dataset_id": dataset_id,
                "profile": profile,
                "session_id": self.state.session_id,
            }

    def active_info(self, session_id: str) -> SessionInfo | None:
        with self._lock:
            if session_id != self.state.session_id:
                return None
            run = self.active_run
            return SessionInfo(
                session_id=session_id,
                is_active=True,
                dataset_id=self.dataset_id,
                n_findings=len(self.state.findings),
                active_job_id=run.id if run and self.jobs.get(run.id) is run else None,
            )

    def fresh_session(self, dataset_id: UUID) -> SessionInfo:
        with self._lock:
            _, profile = self.dataset(dataset_id)
            self._prepare_replacement()
            self.state = InvestigationState(dataset_profile=profile)
            info = self.active_info(self.state.session_id)
            assert info is not None
            return info

    def set_dataframe(self, df: pl.DataFrame, source_path: str) -> tuple[DatasetProfile, str, UUID]:
        profile = self.profiler.profile(df, source_path=source_path)
        with self._lock:
            self._prepare_replacement()
            self.state = InvestigationState(dataset_profile=profile)
            self.dataset_store = DatasetStore()
            self.dataset_id = uuid4()
            self.dataset_store.load_dataframe(df, source_path=source_path)
            return profile, self.state.session_id, self.dataset_id

    def active_model(self) -> str:
        if self.provider == "ollama":
            return self.ollama_model
        if self.provider == "huggingface":
            return self.hf_model_id
        return "unknown"

    def list_ollama_models(
        self, host: str | None = None, timeout: float = 1.5
    ) -> tuple[bool, list[str], str | None]:
        target_host = (host or self.ollama_host).rstrip("/")
        try:
            resp = requests.get(f"{target_host}/api/tags", timeout=timeout)
            if resp.status_code != 200:
                return False, [], f"Ollama returned HTTP {resp.status_code} at {target_host}."
            data = resp.json()
            models = [m.get("name", "") for m in data.get("models", []) if m.get("name")]
            return True, models, None
        except Exception:
            return False, [], "Cannot reach Ollama. Check the provider settings."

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
                        m == self.ollama_model
                        or m.split(":")[0] == self.ollama_model.split(":")[0]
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
                m == model or (":" not in model and m.split(":")[0] == model) for m in models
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
                "message": f"API key present · target model '{model}'."
                if model
                else "HF Model ID is required.",
            }
        return {
            "ok": False,
            "reachable": False,
            "model_available": False,
            "latency_ms": 0,
            "local_models": [],
            "message": f"Unknown provider '{prov}'.",
        }

    def privacy_settings(self) -> dict[str, Any]:
        with self._lock:
            return self.privacy_config.model_dump()

    def update_privacy_settings(
        self,
        *,
        redact_categorical_values: bool | None = None,
        max_column_name_length: int | None = None,
        max_categorical_value_length: int | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            current = self.privacy_config.model_dump()
            if redact_categorical_values is not None:
                current["redact_categorical_values"] = bool(redact_categorical_values)
            if max_column_name_length is not None:
                current["max_column_name_length"] = max_column_name_length
            if max_categorical_value_length is not None:
                current["max_categorical_value_length"] = max_categorical_value_length
            updated = PromptPrivacyConfig.model_validate(current)
            if updated != self.privacy_config:
                if self.active_run is not None:
                    raise HTTPException(409, "Finish or cancel the run before changing privacy settings.")
                self.state.conversation_history.clear()
                self.state.history_privacy = None
                self.privacy_config = updated
            return self.privacy_config.model_dump()

    def outbound_payload_preview(
        self,
        *,
        question: str | None = None,
        discovery_mode: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            provider = self.provider
            model = self.active_model()
            privacy = self.privacy_config.model_copy()
            profile = self.state.dataset_profile
            df = self.dataset_store.get_frame() if self.dataset_store.is_loaded() else None
            registry = self.tool_registry

            is_remote = provider != "ollama" or not _is_local_ollama(self.ollama_host)
            state = InvestigationState(
                conversation_history=list(self.state.conversation_history),
                history_privacy=self.state.history_privacy,
            )

        if profile is None:
            empty_profile = DatasetProfile(
                source_path="",
                row_count=0,
                column_count=0,
            )
            prompt_builder = PromptBuilder(
                profile=empty_profile,
                registry=registry,
                privacy_config=privacy,
            )
            preview = prompt_builder.inspect_outbound_payload(
                discovery_mode=discovery_mode, system_only=True
            )
            return {
                "provider": provider,
                "model": model,
                "is_remote_provider": is_remote,
                "dataset_loaded": False,
                **preview,
            }

        prompt_builder = PromptBuilder(
            profile=profile,
            registry=registry,
            privacy_config=privacy,
        )
        candidates = (
            DiscoveryEngine().run(profile, df=df) if discovery_mode and df is not None else None
        )
        preview = prompt_builder.inspect_outbound_payload(
            question=question,
            state=state,
            discovery_mode=discovery_mode,
            candidates=candidates,
        )
        return {
            "provider": provider,
            "model": model,
            "is_remote_provider": is_remote,
            "dataset_loaded": True,
            **preview,
        }

    def build_agent(self, run: Run) -> InvestigationAgent:
        with self._lock:
            run.check()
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
                registry=self.tool_registry,
                privacy_config=self.privacy_config.model_copy(),
            )
            return InvestigationAgent(
                provider=provider,
                registry=self.tool_registry,
                prompt_builder=prompt_builder,
                df=df,
                state=run.state,
            )


_sessions: dict[tuple[UUID, UUID | None], AppSession] = {}
_sessions_lock = threading.Lock()
_IDLE_SECONDS = 4 * 60 * 60


def get_session(
    response: Response,
    browser: Annotated[
        UUID | None,
        Header(
            alias="X-DataChef-Browser",
            description="Stable workspace owner ID. Defaults to the datachef cookie.",
        ),
    ] = None,
    tab: Annotated[
        UUID | None,
        Header(
            alias="X-DataChef-Tab", description="Optional separate workspace within this browser."
        ),
    ] = None,
    datachef: Annotated[UUID | None, Cookie()] = None,
) -> AppSession:
    """Group archives by browser, with a separate live workspace per tab.

    Non-React clients can use the default cookie-backed workspace.
    """
    browser_id = browser or datachef or uuid4()
    if not browser and not datachef:
        response.set_cookie("datachef", str(browser_id), httponly=True, samesite="strict")

    key = (browser_id, tab)
    now = time.monotonic()
    with _sessions_lock:
        for stale_key, item in list(_sessions.items()):
            if not item.active_run and now - item.last_used > _IDLE_SECONDS:
                del _sessions[stale_key]
        if key not in _sessions:
            _sessions[key] = AppSession(browser_id)
        session = _sessions[key]
        session.last_used = now
        return session


def shutdown_workspaces() -> None:
    with _sessions_lock:
        for workspace in _sessions.values():
            workspace.cancel()
        _sessions.clear()
