import json
import tempfile
import unittest
from pathlib import Path

import AudioToTextNotes as app


class FakeArray:
    def __init__(self, values):
        self.values = list(values)

    def __len__(self):
        return len(self.values)

    def __getitem__(self, item):
        return FakeArray(self.values[item])

    def flatten(self):
        return self


class FakeNumpy:
    @staticmethod
    def concatenate(arrays, axis=0):
        if axis != 0:
            raise AssertionError("unexpected axis")
        values = []
        for array in arrays:
            values.extend(array.values)
        return FakeArray(values)


class FakeTokenizer:
    model_max_length = 66

    @staticmethod
    def encode(text, add_special_tokens=False):
        if add_special_tokens:
            raise AssertionError("special tokens should not be requested")
        return text.split()

    @staticmethod
    def decode(tokens, skip_special_tokens=True):
        if not skip_special_tokens:
            raise AssertionError("special tokens should be skipped")
        return " ".join(tokens)


class FakePipeline:
    def __init__(self):
        self.tokenizer = FakeTokenizer()
        self.input_sizes = []

    def __call__(self, text, **options):
        words = text.split()
        self.input_sizes.append(len(words))
        self.last_options = options
        return [{"summary_text": " ".join(words[: max(2, len(words) // 4)])}]


class FakeTransformers:
    def pipeline(self, task, **options):
        self.task = task
        self.options = options
        return "pipeline"


class FakeSoundFile:
    def __init__(self):
        self.writes = []

    def write(self, path, audio, sample_rate, subtype):
        written_path = Path(path)
        self.writes.append((written_path, audio, sample_rate, subtype))
        written_path.write_bytes(b"temporary wav")


class FakeRouter:
    def predict(self, audio):
        self.audio_path = Path(audio)
        self.path_existed_during_routing = self.audio_path.is_file()
        return True, 0.75


class FakeMegaASR:
    def __init__(self):
        self.router = FakeRouter()

    def infer_with_lora(self, audio, **options):
        self.audio_path = Path(audio)
        self.path_existed_during_inference = self.audio_path.is_file()
        self.options = options
        return ["The party entered", "the dungeon."]

    def infer_without_lora(self, audio, **options):
        raise AssertionError("router selected the Mega-ASR adapter")


class AudioChunkAccumulatorTests(unittest.TestCase):
    def test_returns_exact_chunks_and_keeps_remainder(self):
        accumulator = app.AudioChunkAccumulator(FakeNumpy())
        accumulator.add(FakeArray(range(4)))
        accumulator.add(FakeArray(range(4, 10)))

        chunk = accumulator.pop(7)

        self.assertEqual(chunk.values, list(range(7)))
        self.assertEqual(accumulator.frame_count, 3)
        self.assertEqual(accumulator.pop_all().values, [7, 8, 9])

    def test_rejects_unavailable_frame_count(self):
        accumulator = app.AudioChunkAccumulator(FakeNumpy())
        accumulator.add(FakeArray([1, 2]))
        with self.assertRaises(ValueError):
            accumulator.pop(3)


class ConfigurationTests(unittest.TestCase):
    def test_queue_capacity_tracks_backlog_seconds(self):
        config = app.AppConfig(sample_rate=100, max_backlog_seconds=12.5)
        self.assertEqual(config.callback_frames, 100)
        self.assertEqual(config.queue_blocks, 13)

    def test_short_text_is_not_forced_into_a_long_summary(self):
        self.assertIsNone(app.generation_lengths(10, 30, 150))

    def test_summary_limits_scale_to_input(self):
        self.assertEqual(app.generation_lengths(400, 30, 150), (30, 150))
        self.assertEqual(app.generation_lengths(40, 30, 150), (5, 20))

    def test_numeric_input_device_is_parsed_as_an_id(self):
        self.assertEqual(app.parse_input_device("3"), 3)
        self.assertEqual(app.parse_input_device("USB microphone"), "USB microphone")

    def test_missing_mega_asr_installation_has_setup_instructions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(RuntimeError, "setup_mega_asr.py"):
                app.validate_mega_asr_installation(
                    root / "source", root / "checkpoint", routing_enabled=True
                )

    def test_summary_model_revision_must_be_an_immutable_commit(self):
        with self.assertRaisesRegex(RuntimeError, "40-character"):
            app.download_summary_model(object(), "example/model", "main")

    def test_summary_model_snapshot_rejects_remote_code_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            snapshot = Path(directory)
            (snapshot / "config.json").write_text(
                json.dumps(
                    {"nested": {"_attn_implementation_internal": "attacker/repo"}}
                ),
                encoding="utf-8",
            )
            (snapshot / "model.safetensors").touch()
            with self.assertRaisesRegex(RuntimeError, "unsafe field"):
                app.validate_summary_model_snapshot(snapshot)

    def test_summary_model_snapshot_accepts_safe_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            snapshot = Path(directory)
            (snapshot / "config.json").write_text(
                json.dumps({"model_type": "bart"}), encoding="utf-8"
            )
            (snapshot / "model.safetensors").touch()
            app.validate_summary_model_snapshot(snapshot)

    def test_summary_pipeline_does_not_forward_loader_only_options(self):
        transformers = FakeTransformers()

        pipeline = app.create_summary_pipeline(
            transformers, Path("validated-model"), device=-1
        )

        self.assertEqual(pipeline, "pipeline")
        self.assertEqual(transformers.task, "summarization")
        self.assertNotIn("local_files_only", transformers.options)
        self.assertFalse(transformers.options["trust_remote_code"])


class SummarizerTests(unittest.TestCase):
    def test_long_text_is_chunked_to_the_model_context(self):
        pipeline = FakePipeline()
        summarizer = app.TextSummarizer(pipeline, minimum_tokens=5, maximum_tokens=20)
        text = " ".join(f"word-{number}" for number in range(150))

        summary = summarizer.summarize(text)

        self.assertTrue(summary)
        self.assertGreater(len(pipeline.input_sizes), 1)
        self.assertLessEqual(max(pipeline.input_sizes), 64)
        self.assertTrue(pipeline.last_options["truncation"])


class MegaASRTranscriberTests(unittest.TestCase):
    def test_uses_temporary_wav_and_preserves_routing_details(self):
        model = FakeMegaASR()
        soundfile = FakeSoundFile()
        transcriber = app.MegaASRTranscriber(
            model,
            soundfile,
            sample_rate=2,
            language="English",
            routing_enabled=True,
            router_sample_seconds=1.0,
        )

        result = transcriber.transcribe(
            FakeArray([0.0, 0.1, 0.2, 0.3, 0.4, 0.5]), context="Aldric"
        )

        self.assertEqual(result.text, "The party entered the dungeon.")
        self.assertTrue(result.used_mega_adapter)
        self.assertEqual(result.degraded_probability, 0.75)
        self.assertTrue(model.path_existed_during_inference)
        self.assertTrue(model.router.path_existed_during_routing)
        self.assertFalse(model.audio_path.exists())
        self.assertFalse(model.router.audio_path.exists())
        self.assertNotEqual(model.audio_path, model.router.audio_path)
        self.assertEqual(model.options["language"], "English")
        self.assertEqual(model.options["context"], "Aldric")
        self.assertEqual([len(write[1]) for write in soundfile.writes], [6, 2])
        self.assertTrue(all(write[2] == 2 for write in soundfile.writes))
        self.assertTrue(all(write[3] == "PCM_16" for write in soundfile.writes))


class OutputTests(unittest.TestCase):
    def test_timestamped_output_is_utf8_and_append_only(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "notes.txt"
            app.append_timestamped(path, "first")
            app.append_timestamped(path, "second")
            contents = path.read_text(encoding="utf-8")
            self.assertIn("first", contents)
            self.assertIn("second", contents)
            self.assertLess(contents.index("first"), contents.index("second"))


if __name__ == "__main__":
    unittest.main()
