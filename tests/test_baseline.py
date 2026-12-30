import json
import os
import sys
import tempfile
import unittest
import wave
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "bench") not in sys.path:
    sys.path.insert(0, str(ROOT / "bench"))


def _write_wav(path: Path, seconds: float, sample_rate: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = np.zeros(int(seconds * sample_rate), dtype="<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(frames.tobytes())


class ExportDatasetTests(unittest.TestCase):
    def _save_pairs(self, td: str, count: int = 6) -> Path:
        from lstt import training_store

        with mock.patch.dict(os.environ, {"LSTT_TRAINING_DIR": td}):
            for i in range(count):
                training_store.save_pair(
                    np.zeros(16000, dtype=np.float32),
                    f"target text number {i}",
                    "",
                    style="verbatim",
                    model="m.gguf",
                    source="scratchpad",
                )
        return Path(td) / "clips"

    def test_split_ids_rules(self):
        from training.export_dataset import split_ids

        self.assertEqual(split_ids(["a"], seed=0), (["a"], []))
        train, ev = split_ids(["a", "b"], seed=0)
        self.assertEqual((len(train), len(ev)), (1, 1))
        train, ev = split_ids([f"c{i}" for i in range(5)], seed=0)
        self.assertEqual((len(train), len(ev)), (4, 1))
        train, ev = split_ids([f"c{i}" for i in range(10)], seed=0)
        self.assertEqual((len(train), len(ev)), (8, 2))
        train, ev = split_ids([f"c{i}" for i in range(50)], seed=0)
        self.assertEqual((len(train), len(ev)), (40, 10))
        self.assertEqual(
            split_ids([f"c{i}" for i in range(10)], seed=7), split_ids([f"c{i}" for i in range(10)], seed=7)
        )
        self.assertTrue(set(train).isdisjoint(ev))

    def test_export_validates_splits_and_zips(self):
        from training.export_dataset import export_dataset

        with tempfile.TemporaryDirectory() as td:
            clips = self._save_pairs(td, count=6)
            (clips / "broken.json").write_text("{nope", encoding="utf-8")
            (clips / "missing-wav.json").write_text(
                json.dumps({"schema": 1, "text": "x", "model_text": ""}), encoding="utf-8"
            )
            out = Path(td) / "export"
            result = export_dataset(clips, out, seed=0, eval_fraction=0.2)
            stats = result["stats"]
            self.assertEqual(stats["clips"], 6)
            self.assertEqual(stats["train_clips"] + stats["eval_clips"], 6)
            self.assertEqual(stats["eval_clips"], 1)
            self.assertEqual(stats["skipped"], 2)
            self.assertEqual(stats["duration_s"], 6.0)
            self.assertEqual(stats["words"], sum(len(f"target text number {i}".split()) for i in range(6)))
            self.assertEqual(len(stats["dataset_hash"]), 64)
            manifest = [json.loads(line) for line in (out / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual([r["id"] for r in manifest], sorted(r["id"] for r in manifest))
            self.assertTrue(all(len(r["sha256"]) == 64 and r["wav"].startswith("audio/") for r in manifest))
            split = json.loads((out / "split.json").read_text(encoding="utf-8"))
            self.assertEqual(split["eval_ids"], sorted(split["eval_ids"]))
            self.assertTrue(set(split["train_ids"]).isdisjoint(split["eval_ids"]))
            second = export_dataset(clips, Path(td) / "export2", seed=0, eval_fraction=0.2)
            self.assertEqual(second["split"], split)
            self.assertEqual(second["stats"]["dataset_hash"], stats["dataset_hash"])
            with zipfile.ZipFile(out / "dataset.zip") as zf:
                names = set(zf.namelist())
            self.assertIn("manifest.jsonl", names)
            self.assertIn("split.json", names)
            self.assertIn("stats.json", names)
            self.assertEqual(sum(1 for n in names if n.startswith("audio/")), 6)
            self.assertEqual(len(list((out / "audio").glob("*.wav"))), 6)

    def test_export_rejects_empty_store(self):
        from training.export_dataset import export_dataset

        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                export_dataset(Path(td) / "missing", Path(td) / "out")


class FixtureAndWerTests(unittest.TestCase):
    def test_wer_counts(self):
        import model_common as mc

        self.assertEqual(
            mc.wer_counts("Hello, world!", "hello world"), {"S": 0, "D": 0, "I": 0, "N": 2, "errors": 0, "wer": 0.0}
        )
        self.assertEqual(mc.wer_counts("hello world", "hello word")["S"], 1)
        self.assertEqual(mc.wer_counts("a b", "a b c")["I"], 1)
        self.assertEqual(mc.wer_counts("a b c", "a b")["D"], 1)
        self.assertEqual(mc.wer_counts("hello_world", "hello world")["errors"], 0)
        self.assertEqual(mc.normalize("Fast API, v2.4.1!"), "fast api v2 4 1")

    def test_fixture_loader_synthetic_root(self):
        import model_common as mc

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_wav(root / "recordings/wav16k/Recording_2.wav", 1.0)
            (root / "recordings").mkdir(parents=True, exist_ok=True)
            (root / "recordings/recordingTests.txt").write_text("1. one text\n\n2. two text\n", encoding="utf-8")
            _write_wav(root / "results/heldout/monsoon_en_in/audio/m1.wav", 1.0)
            (root / "results/heldout/monsoon_en_in").mkdir(parents=True, exist_ok=True)
            (root / "results/heldout/monsoon_en_in/manifest.jsonl").write_text(
                json.dumps({"id": "m1", "file": "audio/m1.wav", "text": "held text"}) + "\n", encoding="utf-8"
            )
            _write_wav(root / "data/export/audio/p1.wav", 1.0)
            (root / "data/export").mkdir(parents=True, exist_ok=True)
            (root / "data/export/split.json").write_text(json.dumps({"eval_ids": ["p1"]}), encoding="utf-8")
            (root / "data/export/manifest.jsonl").write_text(
                json.dumps({"id": "p1", "wav": "audio/p1.wav", "text": "personal text"}) + "\n", encoding="utf-8"
            )
            manifest = root / "manifest.json"
            manifest.write_text(
                json.dumps(
                    {
                        "recordings": [
                            {
                                "id": "Recording_2",
                                "wav": "recordings/wav16k/Recording_2.wav",
                                "text_ref": "recordings/recordingTests.txt#2",
                            }
                        ],
                        "heldout_subset": {"monsoon_en_in": ["m1"]},
                        "timing_ids": ["Recording_2"],
                    }
                ),
                encoding="utf-8",
            )
            clips = mc.load_fixture_clips(manifest, root)
            self.assertEqual(
                [(c["dataset"], c["id"], c["text"]) for c in clips],
                [
                    ("recordings", "Recording_2", "two text"),
                    ("monsoon_en_in", "m1", "held text"),
                    ("personal", "p1", "personal text"),
                ],
            )
            timing = mc.load_fixture_clips(manifest, root, timing_only=True)
            self.assertEqual([(c["id"], c["kind"]) for c in timing], [("Recording_2", "timing")])
            (root / "recordings/wav16k/Recording_2.wav").unlink()
            with self.assertRaises(FileNotFoundError):
                mc.load_fixture_clips(manifest, root)


class CompareModelsTests(unittest.TestCase):
    def _report(self, model: str, errors_by_ds: dict, texts: dict | None = None) -> dict:
        datasets = {}
        clips = []
        for ds, errors in errors_by_ds.items():
            words = 10
            datasets[ds] = {
                "clips": 1,
                "ok": 1,
                "failed": 0,
                "S": errors,
                "D": 0,
                "I": 0,
                "N": words,
                "errors": errors,
                "wer": errors / words,
            }
            text = (texts or {}).get(ds, "hello world")
            clips.append(
                {
                    "dataset": ds,
                    "id": f"{ds}_1",
                    "ok": True,
                    "text": text,
                    "ref": "hello world",
                    "S": errors,
                    "D": 0,
                    "I": 0,
                    "N": words,
                    "errors": errors,
                    "wer": errors / words,
                }
            )
        return {
            "model": model,
            "model_fingerprint": model,
            "backend": "hf",
            "resolved_backend": "HFBackend",
            "device": "cuda",
            "dtype": "bf16",
            "style": "verbatim",
            "summary": {"datasets": datasets, "overall": {}},
            "clips": clips,
        }

    def test_compare_gates(self):
        import compare_models as cm

        base = self._report("base", {"recordings": 2, "personal": 4})
        cand = self._report("cand", {"recordings": 2, "personal": 1})
        result = cm.compare(base, cand)
        self.assertTrue(result["gates"]["adopt_ready"])
        self.assertEqual(result["gates"]["verdict"], "ADOPT")
        self.assertEqual(result["gates"]["personal_status"], "improved")

        regressed = self._report("cand", {"recordings": 5, "personal": 1})
        result = cm.compare(base, regressed)
        self.assertFalse(result["gates"]["adopt_ready"])
        self.assertEqual(result["gates"]["verdict"], "REJECT")

        no_personal = self._report("cand", {"recordings": 2})
        result = cm.compare(self._report("base", {"recordings": 2}), no_personal)
        self.assertFalse(result["gates"]["adopt_ready"])
        self.assertEqual(result["gates"]["verdict"], "PILOT_ONLY")

        loop = self._report("cand", {"recordings": 2, "personal": 1}, {"personal": "no " * 10 + "problem"})
        result = cm.compare(base, loop)
        self.assertEqual(result["gates"]["new_repetition_loops"], 1)
        self.assertFalse(result["gates"]["adopt_ready"])

    def test_compare_timing_comparability(self):
        import compare_models as cm

        base = self._report("base", {"recordings": 2})
        cand = self._report("cand", {"recordings": 2})
        tb = {
            "backend": "hf",
            "dtype": "bf16",
            "device": "cuda",
            "model": "base",
            "model_fingerprint": "base",
            "clips": [{"id": "Recording_2", "audio_s": 4.7, "wall_ms": {"p50": 100.0, "p95": 110.0}, "rtfx": 47.0}],
        }
        tc = {
            "backend": "hf",
            "dtype": "bf16",
            "device": "cuda",
            "model": "cand",
            "model_fingerprint": "cand",
            "clips": [{"id": "Recording_2", "audio_s": 4.7, "wall_ms": {"p50": 90.0, "p95": 100.0}, "rtfx": 52.0}],
        }
        result = cm.compare(base, cand, tb, tc)
        self.assertTrue(result["timing"]["comparable"])
        self.assertEqual(result["timing"]["clips"][0]["delta_ms"], -10.0)
        tc2 = dict(tc, device="cpu")
        result = cm.compare(base, cand, tb, tc2)
        self.assertFalse(result["timing"]["comparable"])


if __name__ == "__main__":
    unittest.main()
