"""Tests for the whisper.cpp ASR adapter."""

import os

import numpy as np
import pytest

from webinar_transcriber.asr import (
    WHISPER_CPP_MODEL_EXAMPLE,
    WHISPER_CPP_MODEL_FILENAME,
    AsrProcessingError,
    WhisperCppTranscriber,
)
from webinar_transcriber.asr import transcriber as transcriber_module
from webinar_transcriber.asr.carryover import build_prompt_carryover
from webinar_transcriber.asr.config import DEFAULT_MAX_ASR_THREADS, default_asr_threads
from webinar_transcriber.asr.transcriber import device_name_from_system_info
from webinar_transcriber.models import DecodedWindow, InferenceWindow, TranscriptSegment


class FakeSegment:
    def __init__(self, t0: int, t1: int, text: str) -> None:
        self.t0 = t0
        self.t1 = t1
        self.text = text


class FakeModel:
    def __init__(self) -> None:
        self.init_calls: list[tuple[str, dict[str, object]]] = []
        self.transcribe_calls: list[tuple[np.ndarray, dict[str, str | None]]] = []
        self.auto_detect_calls: list[tuple[np.ndarray, int]] = []
        self.system_info_value = "CPU = 1"
        self.detected_language = "en"
        self.returned_segments = [[FakeSegment(0, 100, "agenda review")]]
        self.init_error: Exception | None = None
        self.transcribe_error: Exception | None = None
        self.auto_detect_error: Exception | None = None

    def __call__(self, model_name: str, **kwargs) -> "FakeModel":
        self.init_calls.append((model_name, kwargs))
        if (init_error := self.init_error) is not None:
            raise init_error
        return self

    def system_info(self) -> str:
        return self.system_info_value

    def transcribe(self, audio_samples: np.ndarray, **kwargs: str | None) -> list[FakeSegment]:
        self.transcribe_calls.append((audio_samples.copy(), kwargs))
        if (transcribe_error := self.transcribe_error) is not None:
            raise transcribe_error
        call_index = len(self.transcribe_calls) - 1
        if call_index < len(self.returned_segments):
            return self.returned_segments[call_index]
        return []

    def auto_detect_language(
        self, audio_samples: np.ndarray, *, n_threads: int
    ) -> tuple[tuple[str, float], dict[str, float]]:
        self.auto_detect_calls.append((audio_samples.copy(), n_threads))
        if (auto_detect_error := self.auto_detect_error) is not None:
            raise auto_detect_error
        return ((self.detected_language, 0.99), {self.detected_language: 0.99})


class FakeModelWithNullContext(FakeModel):
    _ctx = None

    def __call__(self, model_name: str, **kwargs) -> "FakeModelWithNullContext":
        super().__call__(model_name, **kwargs)
        return self


def install_fake_pywhispercpp(
    monkeypatch: pytest.MonkeyPatch, *, model: FakeModel | None = None
) -> FakeModel:
    fake_model = model or FakeModel()
    monkeypatch.setattr("webinar_transcriber.asr.transcriber._model_cls", lambda: fake_model)
    monkeypatch.setattr(
        "webinar_transcriber.asr.transcriber._disable_tqdm_progress",
        lambda: __import__("contextlib").nullcontext(),
    )
    return fake_model


@pytest.fixture
def fake_model(monkeypatch: pytest.MonkeyPatch) -> FakeModel:
    return install_fake_pywhispercpp(monkeypatch)


class TestWhisperCppTranscriber:
    @pytest.mark.parametrize("language", [None, "en", "ru"])
    def test_english_only_model_uses_its_native_language(self, fake_model, monkeypatch, language):
        monkeypatch.setattr(fake_model, "_ctx", object(), raising=False)
        monkeypatch.setattr("_pywhispercpp.whisper_is_multilingual", lambda _context: False)
        transcriber = WhisperCppTranscriber(threads=1, language=language)
        samples = np.zeros(16000, dtype=np.float32)
        windows = [InferenceWindow(id="w1", region_index=0, start_sec=0, end_sec=1)]
        if language == "ru":
            with pytest.raises(AsrProcessingError, match="English-only"):
                transcriber.transcribe_inference_windows(samples, windows)
        else:
            result = transcriber.transcribe_inference_windows(samples, windows)
            assert result[0].detected_language == "en"
        assert not fake_model.auto_detect_calls

    def test_default_model_uses_builtin_identifier(self) -> None:
        transcriber = WhisperCppTranscriber(threads=4)

        assert transcriber.model_name == WHISPER_CPP_MODEL_FILENAME

    def test_prepare_model_requires_model_file(self, tmp_path) -> None:
        with pytest.raises(AsrProcessingError, match="model file does not exist") as ex:
            WhisperCppTranscriber(
                model_name=str(tmp_path / "missing.bin"), threads=4
            ).prepare_model()

        message = str(ex.value)
        assert "--asr-model" in message
        assert "README.md" in message

    def test_prepare_model_missing_default_model_is_actionable(self, tmp_path) -> None:
        with pytest.raises(AsrProcessingError, match="model file does not exist") as ex:
            WhisperCppTranscriber(
                model_name=str(tmp_path / "missing-default-model.bin"), threads=4
            ).prepare_model()

        message = str(ex.value)
        assert "Download a whisper.cpp model there" in message
        assert WHISPER_CPP_MODEL_EXAMPLE in message

    def test_prepare_model_uses_default_model_identifier(self, fake_model: FakeModel) -> None:
        transcriber = WhisperCppTranscriber(threads=4)

        transcriber.prepare_model()

        assert fake_model.init_calls[0][0] == WHISPER_CPP_MODEL_FILENAME
        assert transcriber.model_name == WHISPER_CPP_MODEL_FILENAME

    def test_prepare_model_uses_explicit_model_identifier(self, fake_model: FakeModel) -> None:
        transcriber = WhisperCppTranscriber(model_name="base", threads=4)

        transcriber.prepare_model()

        assert fake_model.init_calls[0][0] == "base"
        assert transcriber.model_name == "base"

    @pytest.mark.usefixtures("fake_model")
    def test_prepare_model_disables_tqdm_progress_during_model_setup(self, monkeypatch) -> None:
        progress_context_calls: list[str] = []

        class _ProgressContext:
            def __enter__(self) -> None:
                progress_context_calls.append("enter")

            def __exit__(self, exc_type, exc, traceback) -> None:
                del exc_type, exc, traceback
                progress_context_calls.append("exit")

        def make_progress_context() -> _ProgressContext:
            return _ProgressContext()

        monkeypatch.setattr(
            "webinar_transcriber.asr.transcriber._disable_tqdm_progress", make_progress_context
        )

        WhisperCppTranscriber(threads=4).prepare_model()

        assert progress_context_calls == ["enter", "exit"]

    def test_prepare_model_passes_decode_settings(self, fake_model: FakeModel) -> None:
        WhisperCppTranscriber(threads=6).prepare_model()

        _, kwargs = fake_model.init_calls[0]
        assert kwargs["n_threads"] == 6
        assert kwargs["no_context"]

    def test_prepare_model_redirects_native_output_to_log(
        self, monkeypatch, tmp_path, capfd
    ) -> None:
        class NativeOutputModel(FakeModel):
            def __call__(self, model_name: str, **kwargs) -> "NativeOutputModel":
                os.write(1, b"native stdout\n")
                os.write(2, b"native stderr\n")
                super().__call__(model_name, **kwargs)
                return self

        native_model = NativeOutputModel()
        install_fake_pywhispercpp(monkeypatch, model=native_model)
        log_path = tmp_path / "whisper-cpp.log"

        transcriber = WhisperCppTranscriber(threads=4)
        transcriber.set_log_path(log_path)
        transcriber.prepare_model()

        captured = capfd.readouterr()
        assert captured.out == ""
        assert captured.err == ""
        assert log_path.read_text(encoding="utf-8") == "native stdout\nnative stderr\n"

    def test_prepare_model_wraps_model_initialization_failures(self, fake_model: FakeModel) -> None:
        fake_model.init_error = RuntimeError("boom")

        with pytest.raises(AsrProcessingError, match=r"Could not prepare whisper\.cpp model"):
            WhisperCppTranscriber(threads=4).prepare_model()

    def test_prepare_model_rejects_model_without_native_context(self, monkeypatch) -> None:
        install_fake_pywhispercpp(monkeypatch, model=FakeModelWithNullContext())

        with pytest.raises(AsrProcessingError, match=r"Could not prepare whisper\.cpp model"):
            WhisperCppTranscriber(threads=4).prepare_model()

    def test_prepare_model_reads_runtime_details(self, fake_model: FakeModel, tmp_path) -> None:
        fake_model.system_info_value = "METAL = 1"
        model_path = tmp_path / "model.bin"
        model_path.write_text("stub", encoding="utf-8")

        transcriber = WhisperCppTranscriber(model_name=str(model_path), threads=4)
        transcriber.prepare_model()

        assert transcriber.device_name == "metal"
        assert transcriber.system_info == "METAL = 1"

    @pytest.mark.usefixtures("fake_model")
    def test_transcriber_context_manager_clears_prepared_model(self, tmp_path) -> None:
        model_path = tmp_path / "model.bin"
        model_path.write_text("stub", encoding="utf-8")

        with WhisperCppTranscriber(model_name=str(model_path), threads=4) as transcriber:
            transcriber.prepare_model()
            assert transcriber.system_info == "CPU = 1"

        assert transcriber.system_info is None

    def test_close_redirects_native_teardown_output_to_log(
        self, monkeypatch, tmp_path, capfd
    ) -> None:
        class NativeTeardownRuntime(FakeModel):
            def __del__(self) -> None:
                os.write(2, b"native teardown\n")

        class NativeTeardownModel(FakeModel):
            def __call__(self, model_name: str, **kwargs) -> NativeTeardownRuntime:
                super().__call__(model_name, **kwargs)
                return NativeTeardownRuntime()

        install_fake_pywhispercpp(monkeypatch, model=NativeTeardownModel())
        log_path = tmp_path / "whisper-cpp.log"
        transcriber = WhisperCppTranscriber(threads=4)
        transcriber.set_log_path(log_path)
        transcriber.prepare_model()

        transcriber.close()

        captured = capfd.readouterr()
        assert captured.err == ""
        assert log_path.read_text(encoding="utf-8") == "native teardown\n"
        assert transcriber.system_info is None

    def test_whisper_cpp_transcriber_carries_input_prompt_into_decoded_windows(
        self, fake_model: FakeModel
    ) -> None:
        fake_model.system_info_value = "CPU = 1 | CUDA = 1"
        fake_model.detected_language = "ru"
        fake_model.returned_segments = [
            [FakeSegment(0, 100, "agenda review")],
            [FakeSegment(0, 100, "agenda review follow up")],
        ]
        progress_updates: list[int] = []

        transcriber = WhisperCppTranscriber(threads=6)
        decoded_windows = transcriber.transcribe_inference_windows(
            np.zeros(32_000, dtype=np.float32),
            [
                InferenceWindow(id="window-1", region_index=0, start_sec=0.0, end_sec=1.0),
                InferenceWindow(id="window-2", region_index=0, start_sec=1.0, end_sec=2.0),
            ],
            progress_callback=lambda completed_windows, _segment_count: progress_updates.append(
                completed_windows
            ),
        )

        assert [w.detected_language for w in decoded_windows] == ["ru", "ru"]
        assert [w.text for w in decoded_windows] == ["agenda review", "agenda review follow up"]
        assert [w.input_prompt for w in decoded_windows] == [None, "agenda review"]
        assert progress_updates == [1, 2]
        assert transcriber.device_name == "cuda"
        assert len(fake_model.auto_detect_calls) == 1
        np.testing.assert_array_equal(
            fake_model.auto_detect_calls[0][0], np.zeros(16_000, dtype=np.float32)
        )
        assert fake_model.auto_detect_calls[0][1] == 6
        assert fake_model.transcribe_calls[0][1] == {"language": "ru"}
        assert fake_model.transcribe_calls[1][1] == {
            "initial_prompt": "agenda review",
            "language": "ru",
        }

    def test_transcribe_inference_windows_does_not_reuse_language_across_speech_regions(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class SequencedLanguageModel(FakeModel):
            def __init__(self) -> None:
                super().__init__()
                self.detected_languages = ["ru", "en"]
                self.returned_segments = [[], [], [], []]

            def auto_detect_language(
                self, audio_samples: np.ndarray, *, n_threads: int
            ) -> tuple[tuple[str, float], dict[str, float]]:
                self.auto_detect_calls.append((audio_samples.copy(), n_threads))
                detected_language = self.detected_languages.pop(0)
                return ((detected_language, 0.99), {detected_language: 0.99})

        fake_model = SequencedLanguageModel()
        install_fake_pywhispercpp(monkeypatch, model=fake_model)

        decoded_windows = WhisperCppTranscriber(threads=4).transcribe_inference_windows(
            np.zeros(80_000, dtype=np.float32),
            [
                InferenceWindow(id="window-1", region_index=0, start_sec=0.0, end_sec=1.0),
                InferenceWindow(id="window-2", region_index=0, start_sec=1.0, end_sec=2.0),
                InferenceWindow(id="window-3", region_index=1, start_sec=3.0, end_sec=4.0),
                InferenceWindow(id="window-4", region_index=1, start_sec=4.0, end_sec=5.0),
            ],
        )

        assert [window.detected_language for window in decoded_windows] == ["ru", "ru", "en", "en"]
        assert len(fake_model.auto_detect_calls) == 2
        assert fake_model.transcribe_calls[0][1] == {"language": "ru"}
        assert fake_model.transcribe_calls[1][1] == {"language": "ru"}
        assert fake_model.transcribe_calls[2][1] == {"language": "en"}
        assert fake_model.transcribe_calls[3][1] == {"language": "en"}

    @pytest.mark.parametrize(
        ("next_region_start_sec", "expected_prompt"),
        [
            pytest.param(2.5, "agenda review", id="sub-second-vad-split-keeps-prompt"),
            pytest.param(6.0, None, id="real-silence-drops-prompt"),
        ],
    )
    def test_prompt_carryover_survives_only_short_gaps_between_speech_regions(
        self, fake_model: FakeModel, next_region_start_sec: float, expected_prompt: str | None
    ) -> None:
        fake_model.returned_segments = [
            [FakeSegment(0, 100, "agenda review")],
            [FakeSegment(0, 100, "unrelated closing remarks")],
        ]

        decoded_windows = WhisperCppTranscriber(threads=4).transcribe_inference_windows(
            np.zeros(160_000, dtype=np.float32),
            [
                InferenceWindow(id="window-1", region_index=0, start_sec=0.0, end_sec=1.0),
                InferenceWindow(
                    id="window-2",
                    region_index=1,
                    start_sec=next_region_start_sec,
                    end_sec=next_region_start_sec + 1.0,
                ),
            ],
        )

        assert decoded_windows[1].input_prompt == expected_prompt
        assert fake_model.transcribe_calls[1][1].get("initial_prompt") == expected_prompt

    @pytest.mark.parametrize(
        ("configured", "expected"),
        [(None, None), ("  ru  ", "ru")],
        ids=["auto-detect", "forced"],
    )
    def test_language_property_reports_the_forced_hint(
        self, configured: str | None, expected: str | None
    ) -> None:
        assert WhisperCppTranscriber(threads=4, language=configured).language == expected

    def test_transcribe_inference_windows_uses_forced_language(self, fake_model: FakeModel) -> None:
        fake_model.detected_language = "ru"

        decoded_windows = WhisperCppTranscriber(
            threads=4, language="en"
        ).transcribe_inference_windows(
            np.zeros(16_000, dtype=np.float32),
            [InferenceWindow(id="window-1", region_index=0, start_sec=0.0, end_sec=1.0)],
        )

        assert [window.detected_language for window in decoded_windows] == ["en"]
        assert fake_model.auto_detect_calls == []
        assert fake_model.transcribe_calls[0][1] == {"language": "en"}

    def test_prepare_model_imports_pywhispercpp_model(self, monkeypatch) -> None:
        fake_model = FakeModel()
        monkeypatch.setattr(
            "webinar_transcriber.asr.transcriber._disable_tqdm_progress",
            lambda: __import__("contextlib").nullcontext(),
        )
        monkeypatch.setattr(
            "webinar_transcriber.asr.transcriber.importlib.import_module",
            lambda _name: type(
                "FakeModelModule", (), {"Model": lambda *_args, **_kwargs: fake_model}
            )(),
        )

        transcriber = WhisperCppTranscriber(threads=4)
        transcriber.prepare_model()

        assert transcriber.system_info == "CPU = 1"

    def test_disable_tqdm_progress_sets_env_var(self, monkeypatch) -> None:
        monkeypatch.delenv("TQDM_DISABLE", raising=False)

        with vars(transcriber_module)["_disable_tqdm_progress"]():
            assert os.environ["TQDM_DISABLE"] == "1"

    def test_disable_tqdm_progress_restores_previous_environment(self, monkeypatch) -> None:
        monkeypatch.setenv("TQDM_DISABLE", "0")

        with vars(transcriber_module)["_disable_tqdm_progress"]():
            assert os.environ["TQDM_DISABLE"] == "1"

        assert os.environ["TQDM_DISABLE"] == "0"

    def test_transcribe_inference_windows_clips_segment_times_to_window(
        self, fake_model: FakeModel
    ) -> None:
        fake_model.returned_segments = [[FakeSegment(-50, 300, "agenda review")]]
        transcriber = WhisperCppTranscriber(threads=4)

        decoded_window = transcriber.transcribe_inference_windows(
            np.zeros(32_000, dtype=np.float32),
            [InferenceWindow(id="window-1", region_index=0, start_sec=1.0, end_sec=2.0)],
        )[0]

        assert decoded_window.segments == [
            TranscriptSegment(
                id="window-1-segment-1", text="agenda review", start_sec=1.0, end_sec=2.0
            )
        ]

    def test_transcribe_inference_windows_returns_empty_window_for_empty_audio(
        self, fake_model: FakeModel
    ) -> None:
        transcriber = WhisperCppTranscriber(threads=4)

        decoded_window = transcriber.transcribe_inference_windows(
            np.zeros(1, dtype=np.float32),
            [InferenceWindow(id="window-1", region_index=0, start_sec=1.0, end_sec=2.0)],
        )[0]

        assert decoded_window.segments == []
        assert fake_model.transcribe_calls == []

    def test_transcribe_inference_windows_handles_model_without_segments(
        self, fake_model: FakeModel
    ) -> None:
        fake_model.returned_segments = []

        decoded_window = WhisperCppTranscriber(threads=4).transcribe_inference_windows(
            np.zeros(16_000, dtype=np.float32),
            [InferenceWindow(id="window-1", region_index=0, start_sec=0.0, end_sec=1.0)],
        )[0]

        assert decoded_window.text == ""
        assert decoded_window.segments == []

    def test_transcribe_inference_windows_warns_when_language_detection_fails(
        self, fake_model: FakeModel
    ) -> None:
        fake_model.auto_detect_error = RuntimeError("boom")
        warnings: list[str] = []

        decoded_window = WhisperCppTranscriber(threads=4).transcribe_inference_windows(
            np.zeros(16_000, dtype=np.float32),
            [InferenceWindow(id="window-1", region_index=0, start_sec=0.0, end_sec=1.0)],
            warning_callback=warnings.append,
        )[0]

        assert decoded_window.detected_language is None
        assert warnings == [
            "whisper.cpp language detection failed for window-1; "
            "transcribing without an explicit language hint."
        ]
        assert fake_model.transcribe_calls[0][1] == {}

    def test_transcribe_inference_windows_wraps_model_failures(self, fake_model: FakeModel) -> None:
        fake_model.transcribe_error = RuntimeError("boom")

        with pytest.raises(AsrProcessingError, match=r"whisper\.cpp inference failed for window-1"):
            WhisperCppTranscriber(threads=4).transcribe_inference_windows(
                np.zeros(16_000, dtype=np.float32),
                [InferenceWindow(id="window-1", region_index=0, start_sec=0.0, end_sec=1.0)],
            )

    def test_default_asr_threads_uses_cpu_count(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("webinar_transcriber.asr.config.os.cpu_count", lambda: 6)

        assert default_asr_threads() == 6

    def test_default_asr_threads_caps_high_core_count(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("webinar_transcriber.asr.config.os.cpu_count", lambda: 32)

        assert default_asr_threads() == DEFAULT_MAX_ASR_THREADS

    def test_default_asr_threads_falls_back_to_positive_default(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("webinar_transcriber.asr.config.os.cpu_count", lambda: None)

        assert default_asr_threads() == 4

    def test_transcriber_properties_are_safe_before_runtime_is_prepared(self) -> None:
        transcriber = WhisperCppTranscriber(threads=4)

        assert transcriber.system_info is None

    def test_ensure_model_raises_when_prepare_model_does_not_initialize_model(self) -> None:
        class BrokenTranscriber(WhisperCppTranscriber):
            def prepare_model(self) -> None:
                return None

        with pytest.raises(AsrProcessingError, match="model was not initialized"):
            BrokenTranscriber(model_name="stub.bin", threads=4).transcribe_inference_windows(
                np.zeros(16_000, dtype=np.float32),
                [InferenceWindow(id="window-1", region_index=0, start_sec=0.0, end_sec=1.0)],
            )


class TestPromptCarryover:
    def test_build_prompt_carryover_uses_bounded_suffix(self) -> None:
        # 310 chars; the 300-char cut lands on the separator space, which is stripped
        carryover = build_prompt_carryover(
            DecodedWindow(
                window=InferenceWindow(id="window-2", region_index=0, start_sec=18.5, end_sec=35.0),
                text="y" * 10 + " " + "z" * 299,
                segments=[],
            )
        )

        assert carryover == "z" * 299

    def test_build_prompt_carryover_keeps_suffix_without_sentence_boundary(self) -> None:
        # 310 chars in one token; the cut keeps the partial-word suffix
        carryover = build_prompt_carryover(
            DecodedWindow(
                window=InferenceWindow(id="window-2", region_index=0, start_sec=18.5, end_sec=35.0),
                text="x" * 310,
                segments=[],
            )
        )

        assert carryover == "x" * 300

    def test_build_prompt_carryover_drops_empty_windows(self) -> None:
        carryover = build_prompt_carryover(
            DecodedWindow(
                window=InferenceWindow(id="window-2", region_index=0, start_sec=18.5, end_sec=35.0),
                text=" \n\t ",
                segments=[],
            )
        )

        assert carryover == ""

    @pytest.mark.parametrize(
        ("system_info", "expected"),
        [
            ("CPU = 1 | METAL = 1", "metal"),
            ("WHISPER : MTL : EMBED_LIBRARY = 1 | CPU : NEON = 1 |", "metal"),
            (
                "WHISPER : COREML = 0 | OPENVINO = 0 | CUDA : ARCHS = 860 | "
                "PEER_MAX_BATCH_SIZE = 128 | CPU : SSE3 = 1 | AVX2 = 1 | OPENMP = 1 |",
                "cuda",
            ),
            ("CPU = 1 | CUDA = 0", "cpu"),
            ("CPU = 1", "cpu"),
        ],
    )
    def test_device_name_from_system_info_prefers_enabled_backend(
        self, system_info: str, expected: str
    ) -> None:
        assert device_name_from_system_info(system_info) == expected
