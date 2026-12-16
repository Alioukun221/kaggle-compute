"""Result collection and log analysis."""

from __future__ import annotations

import helpers  # noqa: F401  (adds src/ to sys.path)

from pathlib import Path
import tempfile
import unittest

from krc.results import collect_student_artifacts, detect_gpu_name_from_logs


class ResultsTests(unittest.TestCase):
    def test_student_artifacts_collection_and_gpu_detection(self) -> None:
        log = "[KRC] GPU détecté : 0, Tesla T4, 15360 MiB\nEpoch 3/3 - loss: 0.1950\n"
        self.assertEqual(detect_gpu_name_from_logs(log), "Tesla T4")

        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp)
            out = proj / "outputs"
            out.mkdir()
            w = out / "mon_modele.pt"
            w.write_bytes(b"1234567890")
            rep = out / "eval_report.json"
            rep.write_text('{"test_acc": 0.945}', encoding="utf-8")

            arts = collect_student_artifacts(proj, [rep, w])
            self.assertEqual(len(arts), 2)
            self.assertEqual(arts[0].kind, "model")
            self.assertEqual(arts[0].name, "mon_modele.pt")
            self.assertEqual(arts[1].kind, "result")
            self.assertIn("0.945", arts[1].preview)


if __name__ == "__main__":
    unittest.main()
