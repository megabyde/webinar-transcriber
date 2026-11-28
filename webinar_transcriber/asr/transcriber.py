"""ASR adapter built on top of pywhispercpp."""

from __future__ import annotations

import importlib
import io
import os
import re
import sys
from contextlib import contextmanager, redirect_stderr
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

import numpy as np

from webinar_transcriber._env import TQDM_DISABLE_ENV, temporary_environment_variable
from webinar_transcriber.asr.carryover import build_prompt_carryover
from webinar_transcriber.asr.config import (
    CARRYOVER_MAX_GAP_SEC,
    WHISPER_CPP_MODEL_EXAMPLE,
    WHISPER_CPP_MODEL_FILENAME,
    WHISPER_ENTROPY_THOLD,
    WHISPER_LOGPROB_THOLD,
    WHISPER_NO_SPEECH_THOLD,
    WHISPER_TEMPERATURE_INC,
)
from webinar_transcriber.models import DecodedWindow, TranscriptSegment
from webinar_transcriber.normalized_audio import sample_index_for_time

if TYPE_CHECKING:
    from collections.abc import Callable, Generator
    from types import TracebackType

    from pywhispercpp.model import Model

    from webinar_transcriber.models import InferenceWindow

# Compiled-in backends print a "CUDA : ARCHS = 860 |" section; older builds print "CUDA = 1"
GPU_BACKEND_PATTERN = re.compile(r"(?i)\b(metal|mtl|cuda)\s*(?::|=\s*(?:1|true)\b)")
_WHISPER_TICKS_PER_SECOND = 100.0


def _missing_model_error_message(model_path: Path) -> str:
    model_path_text = str(model_path)
    example_path = WHISPER_CPP_MODEL_EXAMPLE
    location_hint = f"Download a whisper.cpp model there, or use --asr-model {example_path}."
    return (
        f"whisper.cpp model file does not exist: {model_path_text}. "
        f"{location_hint} See README.md for model setup details."
    )


def _model_prepare_error_message(model_name: str) -> str:
    return (
        f"Could not prepare whisper.cpp model '{model_name}'. "
        "pywhispercpp accepts model identifiers such as 'large-v3-turbo' or local ggml model "
        f"paths such as {WHISPER_CPP_MODEL_EXAMPLE}."
    )


def _model_cls() -> type[Model]:
    return importlib.import_module("pywhispercpp.model").Model


def _looks_like_model_path(model_name: str) -> bool:
    model_path = Path(model_name).expanduser()
    return model_path.suffix == ".bin" or model_path.parent != Path()


@contextmanager
def _disable_tqdm_progress() -> Generator[None, None, None]:
    """Suppress pywhispercpp download progress while constructing a model."""
    # pywhispercpp has no per-call flag for model-download progress. tqdm reads TQDM_DISABLE when
    # it creates the progress bar.
    with temporary_environment_variable(TQDM_DISABLE_ENV, "1"), redirect_stderr(io.StringIO()):
        yield


@contextmanager
def _redirect_native_output(log_path: Path | None) -> Generator[None, None, None]:
    if log_path is None:
        yield
        return

    log_path.parent.mkdir(parents=True, exist_ok=True)
    sys.stdout.flush()
    sys.stderr.flush()
    with log_path.open("a", encoding="utf-8") as log_file:
        saved_fds = _duplicated_output_fds()
        try:
            for fd, _saved_fd in saved_fds:
                os.dup2(log_file.fileno(), fd)
            yield
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            for fd, saved_fd in saved_fds:
                os.dup2(saved_fd, fd)
                os.close(saved_fd)


def _duplicated_output_fds() -> list[tuple[int, int]]:
    saved_fds: list[tuple[int, int]] = []
    for fd in _output_fds():
        try:
            saved_fds.append((fd, os.dup(fd)))
        except OSError:  # pragma: no cover - defensive for invalid inherited descriptors
            continue
    return saved_fds


def _output_fds() -> list[int]:
    fds: list[int] = [1, 2]
    for stream in (sys.stdout, sys.stderr):
        try:
            fd = stream.fileno()
        except (  # pragma: no cover - defensive for streams without OS file descriptors
            AttributeError,
            OSError,
            io.UnsupportedOperation,
        ):
            continue
        if fd not in fds:
            fds.append(fd)
    return fds


class AsrProcessingError(RuntimeError):
    """Raised when the whisper.cpp ASR adapter cannot prepare or run."""


class AsrConfigurationError(AsrProcessingError):
    """Raised when the ASR model itself cannot be resolved or loaded.

    Separate from a decode failure because it depends on the model and host rather than on the
    input, so every input in a batch would hit it identically.
    """


class WhisperCppTranscriber:
    """ASR implementation using pywhispercpp."""

    def __init__(
        self,
        model_name: str | None = None,
        *,
        threads: int,
        language: str | None = None,
    ) -> None:
        """Initialize the whisper.cpp transcriber wrapper."""
        self._model_name = model_name or WHISPER_CPP_MODEL_FILENAME
        self._threads = threads
        self._language = language.strip() if language else None
        self._log_path: Path | None = None
        self._model: Model | None = None

    @property
    def model_name(self) -> str:
        """Return the configured model identifier or explicit local path."""
        return self._model_name

    @property
    def language(self) -> str | None:
        """Return the forced language hint, or None when detection is automatic."""
        return self._language

    @property
    def device_name(self) -> str:
        """Return the detected runtime backend name."""
        if (system_info := self.system_info) is None:
            return "auto"
        return device_name_from_system_info(system_info)

    def __str__(self) -> str:
        """Return the model and runtime device description."""
        return f"{self.model_name} | {self.device_name}"

    @property
    def system_info(self) -> str | None:
        """Return the whisper.cpp runtime system info string when available."""
        if self._model is None:
            return None
        return self._model.system_info()

    def __enter__(self) -> Self:
        """Return the transcriber as a context manager."""
        return self

    def set_log_path(self, log_path: Path) -> None:
        """Set the whisper.cpp native log destination for future model loads."""
        self._log_path = log_path

    def prepare_model(self) -> None:
        """Resolve the model and initialize one pywhispercpp model instance.

        Raises:
            AsrConfigurationError: If model resolution or model creation fails.
        """
        self._model_name = self._resolve_model_name()
        self.close()
        model_kwargs: dict[str, Any] = {
            "n_threads": self._threads,
            "print_realtime": False,
            "print_progress": False,
            "no_context": True,
            "split_on_word": False,
            "entropy_thold": WHISPER_ENTROPY_THOLD,
            "logprob_thold": WHISPER_LOGPROB_THOLD,
            "no_speech_thold": WHISPER_NO_SPEECH_THOLD,
            "temperature_inc": WHISPER_TEMPERATURE_INC,
        }
        try:
            with _redirect_native_output(self._log_path), _disable_tqdm_progress():
                model = _model_cls()(self._model_name, **model_kwargs)
        except Exception as ex:
            raise AsrConfigurationError(_model_prepare_error_message(self._model_name)) from ex
        # pywhispercpp leaves Model._ctx as None when native initialization fails without raising.
        # Only a present None means failure; an absent attribute may be a future API change.
        if getattr(model, "_ctx", "missing") is None:
            raise AsrConfigurationError(_model_prepare_error_message(self._model_name))
        self._model = model

    def transcribe_inference_windows(
        self,
        audio_samples: np.ndarray,
        windows: list[InferenceWindow],
        *,
        progress_callback: Callable[[int, int], None] | None = None,
        warning_callback: Callable[[str], None] | None = None,
    ) -> list[DecodedWindow]:
        """Decode ordered inference windows into transcript segments.

        Returns:
            list[DecodedWindow]: The decoded windows in deterministic order.
        """
        model = self._ensure_model()
        forced_language = self._language
        # pywhispercpp exposes model capabilities through its native context
        context = getattr(model, "_ctx", None)
        if context is not None:
            native = importlib.import_module("_pywhispercpp")
            if not native.whisper_is_multilingual(context):
                if forced_language not in (None, "en"):
                    raise AsrConfigurationError(
                        f"The selected English-only model cannot decode {forced_language!r}."
                    )
                forced_language = "en"
        language_hint: str | None = forced_language
        carryover_prompt = ""
        decoded_windows: list[DecodedWindow] = []
        decoded_segment_count = 0
        previous_region_index: int | None = None
        previous_window_end_sec = 0.0

        for window_index, window in enumerate(windows, start=1):
            if previous_region_index != window.region_index:
                if forced_language is None:
                    language_hint = None
                if window.start_sec - previous_window_end_sec > CARRYOVER_MAX_GAP_SEC:
                    carryover_prompt = ""
            decoded_window = self._transcribe_window(
                model,
                audio_samples,
                window,
                prompt=carryover_prompt,
                language_hint=language_hint,
                warning_callback=warning_callback,
            )
            decoded_windows.append(replace(decoded_window, input_prompt=carryover_prompt or None))
            decoded_segment_count += len(decoded_window.segments)
            next_carryover = build_prompt_carryover(decoded_window)
            if forced_language is None:
                language_hint = decoded_window.detected_language
            previous_region_index = window.region_index
            previous_window_end_sec = window.end_sec
            carryover_prompt = next_carryover
            if progress_callback is not None:
                progress_callback(window_index, decoded_segment_count)
        return decoded_windows

    def close(self) -> None:
        """Release any active pywhispercpp model resources."""
        if self._model is None:
            return
        with _redirect_native_output(self._log_path):
            # pywhispercpp exposes cleanup through Model.__del__, not a public close method.
            # Dropping this reference runs it immediately on CPython unless another owner remains.
            self._model = None

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Close the transcriber when leaving a context manager block."""
        self.close()

    def _ensure_model(self) -> Model:
        if self._model is None:
            self.prepare_model()
        if self._model is None:
            raise AsrConfigurationError(
                "pywhispercpp model was not initialized during model preparation."
            )
        return self._model

    def _resolve_model_name(self) -> str:
        if not _looks_like_model_path(self._model_name):
            return self._model_name
        configured_model_path = Path(self._model_name).expanduser()
        if not configured_model_path.exists():
            raise AsrConfigurationError(_missing_model_error_message(configured_model_path))
        return str(configured_model_path)

    def _transcribe_window(
        self,
        model: Model,
        audio_samples: np.ndarray,
        window: InferenceWindow,
        *,
        prompt: str,
        language_hint: str | None,
        warning_callback: Callable[[str], None] | None,
    ) -> DecodedWindow:
        start_index = sample_index_for_time(window.start_sec)
        end_index = min(len(audio_samples), sample_index_for_time(window.end_sec))
        window_samples = np.ascontiguousarray(
            audio_samples[start_index:end_index], dtype=np.float32
        )
        if window_samples.size == 0:
            return DecodedWindow(window=window, detected_language=language_hint)

        detected_language = language_hint
        if detected_language is None:
            try:
                # pywhispercpp returns (("ru", 0.99), {"ru": 0.99, ...})
                detected_language = model.auto_detect_language(
                    window_samples, n_threads=self._threads
                )[0][0]
            except (RuntimeError, ValueError, IndexError):
                if warning_callback is not None:
                    warning_callback(
                        f"whisper.cpp language detection failed for {window.id}; "
                        "transcribing without an explicit language hint."
                    )

        transcribe_kwargs: dict[str, str] = {}
        if prompt:
            transcribe_kwargs["initial_prompt"] = prompt
        if detected_language is not None:
            transcribe_kwargs["language"] = detected_language
        try:
            # ty cannot match dynamic **transcribe_kwargs to the typed parameters. The runtime call
            # is valid, and ty still infers the return type.
            raw_segments = model.transcribe(window_samples, **transcribe_kwargs)  # type: ignore
        except Exception as ex:
            raise AsrProcessingError(f"whisper.cpp inference failed for {window.id}.") from ex

        segments: list[TranscriptSegment] = []
        for segment_index, raw_segment in enumerate(raw_segments):
            seg_start = window.start_sec + (float(raw_segment.t0) / _WHISPER_TICKS_PER_SECOND)
            seg_end = window.start_sec + (float(raw_segment.t1) / _WHISPER_TICKS_PER_SECOND)
            segments.append(
                TranscriptSegment(
                    id=f"{window.id}-segment-{segment_index + 1}",
                    text=str(raw_segment.text).strip(),
                    start_sec=max(window.start_sec, seg_start),
                    end_sec=min(window.end_sec, max(seg_start, seg_end)),
                )
            )
        return DecodedWindow(
            window=window,
            text=" ".join(segment.text for segment in segments if segment.text).strip(),
            segments=segments,
            detected_language=detected_language,
        )


def device_name_from_system_info(system_info: str) -> str:
    """Return a user-facing ASR device name from pywhispercpp system info."""
    if match := GPU_BACKEND_PATTERN.search(system_info):
        backend_name = match.group(1).lower()
        return "metal" if backend_name == "mtl" else backend_name
    return "cpu"
