"""카메라 없이 입력 안정화, 한글 기록/복구, 저장을 검증한다."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from sign_language_tflite import (
    SignSession, StableSignGate, draw_screen, find_font, resolve_model_path, main,
)


class ModelPathTests(unittest.TestCase):
    def test_relative_model_uses_script_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            script = Path(directory) / "program" / "sign_language_tflite.py"
            with patch("sign_language_tflite.__file__", str(script)):
                self.assertEqual(resolve_model_path("best.tflite"), script.parent / "best.tflite")
                absolute = Path(directory) / "other.tflite"
                self.assertEqual(resolve_model_path(absolute), absolute)

    def test_failed_startup_does_not_save_empty_success(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "result.json"
            with patch("sign_language_tflite.run_camera", side_effect=ValueError("잘못된 모델")):
                self.assertEqual(main(["--output", str(output)]), 1)
            self.assertFalse(output.exists())


class GateTests(unittest.TestCase):
    def gate(self):
        return StableSignGate(hold_seconds=0.5, release_seconds=0.3, min_frames=3)

    def emit(self, gate, cid, start=0):
        self.assertIsNone(gate.update(cid, start))
        self.assertIsNone(gate.update(cid, start + 0.25))
        self.assertEqual(gate.update(cid, start + 0.6), cid)

    def test_hold_needs_time_and_frames(self):
        gate = self.gate()
        self.assertIsNone(gate.update(0, 0))
        self.assertIsNone(gate.update(0, 2))
        self.assertEqual(gate.update(0, 2.1), 0)
        for now in (3, 4, 100):
            self.assertIsNone(gate.update(0, now))

    def test_short_wrong_class_does_not_repeat_previous(self):
        gate = self.gate()
        self.emit(gate, 1)
        gate.update(0, 0.7)
        for now in (0.8, 1.1, 1.5):
            self.assertIsNone(gate.update(1, now))

    def test_short_dropout_does_not_repeat(self):
        gate = self.gate()
        self.emit(gate, 1)
        gate.update(None, 0.7)
        gate.update(None, 0.8)
        for now in (0.9, 1.2, 1.6):
            self.assertIsNone(gate.update(1, now))

    def test_release_allows_same_class_for_double_nieun(self):
        gate = self.gate()
        self.emit(gate, 1)
        gate.update(None, 0.7)
        gate.update(None, 1.1)
        self.emit(gate, 1, 1.2)

    def test_multiple_hands_do_not_rearm(self):
        gate = self.gate()
        self.emit(gate, 1)
        gate.update(None, 1, allow_release=False)
        gate.update(None, 3, allow_release=False)
        for now in (4, 5, 6):
            self.assertIsNone(gate.update(1, now))

    def test_pause_and_edit_preserve_duplicate_lock(self):
        gate = self.gate()
        self.emit(gate, 1)
        gate.interrupt()
        for now in (1, 2, 3):
            self.assertIsNone(gate.update(1, now))
        gate.rearm()
        self.emit(gate, 1, 4)

    def test_stable_change_allows_previous_again(self):
        gate = self.gate()
        self.emit(gate, 1)
        self.emit(gate, 14, 1)
        self.emit(gate, 1, 2)

    def test_invalid_settings(self):
        for kwargs in ({"hold_seconds": 0}, {"release_seconds": -1},
                       {"hold_seconds": float("nan")}, {"min_frames": 1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                StableSignGate(**kwargs)


class SessionTests(unittest.TestCase):
    def test_order_types_text_and_json(self):
        session = SignSession()
        for cid in (7, 14, 1, 1, 20, 7):
            session.add(cid)
        result = session.refresh(final=True)
        self.assertIsNone(result.error)
        self.assertEqual(result.text, "안녕")
        self.assertEqual([x[2] for x in session.recognized], [0, 1, 0, 0, 1, 0])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.json"
            session.save(path)
            data = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(data["text"], "안녕")
        self.assertEqual(data["class_ids"], [7, 14, 1, 1, 20, 7])
        self.assertEqual(data["recognized"][0], [7, "ㅇ", 0])
        self.assertTrue(data["finalized"])

    def test_invalid_token_preserved_then_undo_recovers(self):
        session = SignSession()
        session.add(0)
        self.assertIsNotNone(session.add(1).error)
        self.assertEqual(len(session.recognized), 2)
        self.assertIsNone(session.undo().error)
        self.assertEqual(session.add(14).text, "가")
        session.clear()
        self.assertEqual(session.recognized, [])

    def test_final_incomplete_can_resume(self):
        session = SignSession()
        session.add(0)
        self.assertIsNotNone(session.refresh(final=True).error)
        self.assertIsNone(session.refresh().error)
        self.assertEqual(session.add(14).text, "가")


class ScreenTests(unittest.TestCase):
    def test_result_is_large_readable_and_separate_from_other_rows(self):
        try:
            import cv2
            import numpy as np
            from PIL import ImageDraw
            font = find_font()
        except (ImportError, FileNotFoundError) as exc:
            self.skipTest(str(exc))
        session = SignSession()
        for _ in range(25):
            session.add(0)
            session.add(14)
        session.add(1)
        session.add(14)
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        rendered_texts = []
        original_text = ImageDraw.ImageDraw.text

        def record_text(draw, xy, text, *args, **kwargs):
            rendered_texts.append(text)
            return original_text(draw, xy, text, *args, **kwargs)

        with patch.object(font, "font_variant", wraps=font.font_variant) as variant:
            with patch.object(ImageDraw.ImageDraw, "text", record_text):
                preview = draw_screen(frame, [], session, "입력 확인", False, font)
                session.refresh(final=True)
                finished = draw_screen(frame, [], session, "완료", True, font)
            variant.assert_called_once()
        for prefix in ("조합: ", "완료: "):
            line = next(text for text in rendered_texts if text.startswith(prefix))
            self.assertTrue(line.startswith(prefix + "…"))
            self.assertTrue(line.endswith("가나"))
        for canvas in (preview, finished):
            # Compare visible glyphs in the result and input rows, not merely
            # font arguments; then ensure neither row is clipped or overlaps.
            yellow_rows = np.nonzero(np.all(canvas == (110, 245, 255), axis=2))[0]
            input_rows = np.nonzero(np.all(canvas == (235, 235, 235), axis=2))[0]
            status_rows = np.nonzero(np.all(canvas == (255, 230, 160), axis=2))[0]
            yellow_height = yellow_rows.max() - yellow_rows.min() + 1
            input_height = input_rows.max() - input_rows.min() + 1
            self.assertGreaterEqual(yellow_height, input_height * 1.8)
            self.assertLess(status_rows.max(), yellow_rows.min())
            self.assertLess(yellow_rows.max(), input_rows.min())
            panel_ink = np.nonzero(np.any(canvas[600:] != 28, axis=2))
            self.assertGreater(panel_ink[1].min(), 0)
            self.assertLess(panel_ink[1].max(), canvas.shape[1] - 1)
            self.assertLess(panel_ink[0].max() + 600, canvas.shape[0] - 1)


if __name__ == "__main__":
    unittest.main()
