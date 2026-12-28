"""Offline tests. No API keys, network, or experiment files required."""

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE / "close_models"), str(CODE / "evaluation")]
import gemini
import gpt
import metrics
import util


def example(i, subtype="Shape"):
    return dict(id=i, image=f"Gap-Completion-{subtype}-{i:05d}.jpg",
                question=f"Question {i}", answer="A")


class TestProtocol(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.folder = self.root / "closed"
        self.train = [example(i) for i in range(3)] + [example(4, "Texture")]
        self.test = [example(5), example(6)]
        for row in self.train + self.test:
            (self.root / row["image"]).write_bytes(b"mock")
        metrics.to_jsonl(self.train, self.root / "train.jsonl")
        metrics.to_jsonl(self.test, self.root / "test.jsonl")

    def infer(self, *extra):
        argv = ["gpt.py", "--shots", "0", "3", "--image-dir", str(self.root),
                "--train-file", str(self.root / "train.jsonl"),
                "--test-file", str(self.root / "test.jsonl"), "--output-dir", str(self.folder)]
        predict = Mock(side_effect=[(x, "mock", str(i)) for i, x in enumerate("AAABBB" * 2)])
        factory = Mock(return_value=predict)
        with patch.object(sys, "argv", argv + list(extra)), redirect_stdout(io.StringIO()):
            util.run_experiment("gpt", gpt.MODEL, gpt.OPTIONS, factory)
        return factory

    def evaluate(self, *extra):
        argv = ["metrics.py", "--results-root", str(self.root),
                "--test-file", str(self.root / "test.jsonl")]
        with patch.object(sys, "argv", argv + list(extra)), redirect_stdout(io.StringIO()):
            metrics.main()
        return json.loads((self.root / "eval/closed.json").read_text(encoding="utf-8"))

    def test_sampling_and_prompt(self):
        sampled = util.select_examples(self.train, self.test, 3, 42)
        self.assertEqual(sampled, util.select_examples(self.train, self.test, 3, 42))
        self.assertEqual({x["id"] for x in sampled[5]}, {0, 1, 2})
        query = {**self.test[0], "answer": "HIDDEN"}
        parts = util.prompt_parts(query, sampled[5], self.root)
        self.assertEqual(parts[0].count("visual rule matching"), 2)
        self.assertNotIn("HIDDEN", str(parts))
        self.assertEqual(sum(isinstance(p, Path) for p in parts), 4)

    def test_api_options(self):
        parts = util.prompt_parts(self.test[0], [], self.root)
        create = Mock(return_value=SimpleNamespace(
            output_text="A", model="snapshot", id="r", status="completed"))
        client = SimpleNamespace(responses=SimpleNamespace(create=create))
        with patch.dict(sys.modules, {"openai": SimpleNamespace(OpenAI=lambda: client)}):
            self.assertEqual(gpt.make_predictor(gpt.MODEL)(parts), ("A", "snapshot", "r"))
        args = create.call_args.kwargs
        self.assertEqual(args["model"], "gpt-6.2-astra")
        self.assertEqual(args["reasoning"]["effort"], "low")
        self.assertNotIn("temperature", args)
        self.assertEqual(args["input"][0]["content"][0]["text"], parts[0])
        genai = Mock()
        generate = genai.Client.return_value.models.generate_content
        generate.return_value = SimpleNamespace(text="A", model_version="snapshot")
        with patch.dict(sys.modules, {"google": SimpleNamespace(genai=genai), "google.genai": genai}):
            self.assertEqual(gemini.make_predictor(gemini.MODEL)(parts), ("A", "snapshot", None))
        self.assertEqual(generate.call_args.kwargs["model"], "gemini-3.8-flash")
        genai.types.GenerateContentConfig.assert_called_once_with(thinking_config={"thinking_level": "LOW"})

    def test_preview_and_missing_images(self):
        (self.root / self.test[0]["image"]).unlink()
        self.infer("--dry-run").assert_not_called()
        with self.assertRaises(FileNotFoundError):
            self.infer()
        self.assertFalse(self.folder.exists())

    def test_three_passes(self):
        self.assertEqual(self.infer().return_value.call_count, 12)
        self.assertEqual(len(list(self.folder.glob("*.jsonl"))), 6)
        summary = self.evaluate()
        self.assertEqual(set(summary), {"gpt_0shot", "gpt_3shot"})
        for group in summary.values():
            self.assertEqual(group["num_runs"], 3)
            self.assertEqual(group["acc"], 50)
            self.assertEqual([r["acc"] for r in group["per_run"]], [100, 50, 0])
        with self.assertRaises(FileExistsError):
            self.infer()

    def test_no_fallback_on_missing_run(self):
        self.infer()
        (self.folder / "gpt_3shot_run2.jsonl").rename(self.folder / "gpt_3shot.jsonl")
        with self.assertRaisesRegex(FileNotFoundError, "run2"):
            self.evaluate()
        self.assertFalse((self.root / "eval/closed.json").exists())

    def test_unnumbered_input_requires_explicit_single_run(self):
        self.folder.mkdir()
        metrics.to_jsonl([{**row, "pred": "A"} for row in self.test], self.folder / "example.jsonl")
        with self.assertRaises(FileNotFoundError):
            self.evaluate()
        group = self.evaluate("--runs", "1")["example"]
        self.assertEqual(group["num_runs"], 1)
        self.assertEqual(group["per_run"][0]["file"], "example.jsonl")

    def test_no_fallback_on_corrupt_run(self):
        self.infer()
        path = self.folder / "gpt_0shot_run1.jsonl"
        rows = metrics.read_jsonl(path)
        metrics.to_jsonl([rows[0], rows[0]], path)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.evaluate()
        rows[0]["demo_ids"] = [0]
        metrics.to_jsonl(rows, path)
        with self.assertRaisesRegex(ValueError, "metadata"):
            self.evaluate()


if __name__ == "__main__":
    unittest.main()
