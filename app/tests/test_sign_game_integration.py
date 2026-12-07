"""카메라 루프의 키 전환·저장과 인식/게임 입력 분리를 검증한다."""

from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from sign_language_tflite import SignSession, build_parser, run_camera, save_game_result


class GameIntegrationTests(unittest.TestCase):
    def test_g_space_e_g_routes_to_game_then_back(self):
        frame = np.zeros((240, 320, 3), np.uint8)
        cap = Mock()
        cap.isOpened.return_value = True
        cap.read.return_value = (True, frame)
        model = Mock()
        model.describe.return_value = {}
        model.detect.return_value = []
        view = Mock()
        view.draw.return_value = frame

        class FakeGame:
            state = "lobby"
            starts = resets = 0

            def start(self, now):
                self.starts += 1
                self.state = "playing"

            def reset(self):
                self.resets += 1
                self.state = "lobby"

            def update(self, now, **kwargs):
                if self.state == "playing":
                    self.state = "results"

        game = FakeGame()
        args = build_parser().parse_args([])
        session = SignSession()
        with ExitStack() as stack:
            stack.enter_context(patch("tflite_hand_model.TFLiteHandModel", return_value=model))
            stack.enter_context(patch("sign_game.GameSession", return_value=game))
            stack.enter_context(patch("sign_game_view.SignGameView", return_value=view))
            stack.enter_context(patch("sign_language_tflite.find_font", return_value=SimpleNamespace(path="font.ttf")))
            stack.enter_context(patch("sign_language_tflite.draw_screen", return_value=frame))
            saver = stack.enter_context(patch("sign_language_tflite.save_game_result"))
            stack.enter_context(patch("cv2.VideoCapture", return_value=cap))
            for method in ("namedWindow", "imshow", "destroyAllWindows"):
                stack.enter_context(patch("cv2." + method))
            stack.enter_context(patch("cv2.getWindowProperty", return_value=1))
            stack.enter_context(patch("cv2.waitKey", side_effect=list(map(ord, "g egq"))))
            run_camera(args, session)
        self.assertEqual(game.starts, 1)
        self.assertEqual(game.resets, 1)
        self.assertEqual(saver.call_count, 1)
        self.assertEqual(session.recognized, [])
        self.assertEqual([call.kwargs.get("confidence") for call in model.detect.call_args_list],
                         [None, 0.6, None])
        cap.release.assert_called_once()

    def test_results_json_and_graph_saved_with_same_stem(self):
        game = Mock()
        game.summary.return_value = {"rounds": [], "metric": "model confidence"}
        view = Mock()
        view.results_image.return_value = Image.new("RGB", (1100, 840), "white")
        with tempfile.TemporaryDirectory() as directory:
            json_path, png_path = save_game_result(game, view, directory)
            self.assertTrue(json_path.is_file())
            self.assertTrue(png_path.is_file())
            self.assertEqual(json_path.stem, png_path.stem)
            import json
            report = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(report["class_labels"][15:17], ["ㅐ", "ㅑ"])
            with Image.open(png_path) as saved_image:
                self.assertEqual(saved_image.size, (1100, 840))


if __name__ == "__main__":
    unittest.main()
