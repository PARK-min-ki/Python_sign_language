"""Geometry and drawing checks without a camera or TFLite runtime."""

from pathlib import Path
from types import SimpleNamespace
import random
import tempfile
import unittest

import numpy as np
from PIL import Image

from sign_game import GameSession
from sign_game_view import ATLAS_INDEX, SignGameView


ROOT = Path(__file__).resolve().parents[1]
FONT = next((path for path in [Path("C:/Windows/Fonts/malgun.ttf"),
            Path("/usr/share/fonts/truetype/nanum/NanumGothic.ttf"),
            Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")]
             if path.is_file()), None)


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.game = GameSession(rng=random.Random(2))
        self.game.start(0)

    def _raw_box(self, frame_shape):
        box = SignGameView.target_box(frame_shape, self.game)
        return self._raw_coordinates(box, frame_shape)

    def _raw_coordinates(self, box, frame_shape):
        left, top, _, _, scale = SignGameView.camera_rect(frame_shape)
        return ((box[0] - left) / scale, (box[1] - top) / scale,
                (box[2] - left) / scale, (box[3] - top) / scale)

    def test_frame_coordinates_and_rendered_roi_agree_for_aspect_ratios(self):
        for shape in [(480, 640, 3), (720, 1280, 3), (1280, 720, 3)]:
            for pos in [(0, 0), (.5, .5), (1, 1)]:
                with self.subTest(shape=shape, position=pos):
                    self.game.target_position = pos
                    box = self._raw_box(shape)
                    self.assertTrue(SignGameView.hand_inside_target(box, shape, self.game))
                    self.assertGreaterEqual(box[0], 0)
                    self.assertGreaterEqual(box[1], 0)
                    self.assertLessEqual(box[2], shape[1])
                    self.assertLessEqual(box[3], shape[0])

    def test_far_away_and_giant_hands_are_rejected(self):
        shape = (480, 640, 3)
        self.assertFalse(SignGameView.hand_inside_target((0, 0, 10, 10), shape, self.game))
        self.assertFalse(SignGameView.hand_inside_target((0, 0, 640, 480), shape, self.game))
        self.assertFalse(SignGameView.hand_inside_target((1, 2, 0, 3), shape, self.game))
        self.assertFalse(SignGameView.hand_inside_target((1, 2, float("nan"), 3), shape, self.game))
        self.assertFalse(SignGameView.hand_inside_target((1, 2, float("inf"), 3), shape, self.game))

    def test_nearby_hand_outside_old_guide_is_accepted(self):
        shape = (480, 640, 3)
        self.game.target_position = (.5, .5)
        gx1, gy1, gx2, gy2 = SignGameView.target_box(shape, self.game)
        # Center slightly beyond the black guide, still comfortably in the
        # visible dashed range. This was rejected by the original center rule.
        cx, cy = gx2 + (gx2 - gx1) * .12, (gy1 + gy2) / 2
        hand = self._raw_coordinates((cx - 30, cy - 40, cx + 30, cy + 40), shape)
        self.assertTrue(SignGameView.hand_inside_target(hand, shape, self.game))

    def test_large_hand_need_not_fit_the_guide_exactly(self):
        shape = (480, 640, 3)
        self.game.target_position = (.5, .5)
        gx1, gy1, gx2, gy2 = SignGameView.target_box(shape, self.game)
        cx, cy = (gx1 + gx2) / 2, (gy1 + gy2) / 2
        hw, hh = (gx2 - gx1) * .90, (gy2 - gy1) * .90
        hand = self._raw_coordinates((cx - hw, cy - hh, cx + hw, cy + hh), shape)
        self.assertTrue(SignGameView.hand_inside_target(hand, shape, self.game))

    def test_center_at_corner_with_only_quarter_overlap_is_rejected(self):
        shape = (480, 640, 3)
        self.game.target_position = (.5, .5)
        x1, y1, _, _ = SignGameView.tolerance_box(shape, self.game)
        hand = self._raw_coordinates((x1 - 30, y1 - 30, x1 + 30, y1 + 30), shape)
        self.assertFalse(SignGameView.hand_inside_target(hand, shape, self.game))

    def test_tolerance_area_stays_within_camera_for_all_positions(self):
        for shape in [(480, 640, 3), (720, 1280, 3), (1280, 720, 3)]:
            left, top, width, height, _ = SignGameView.camera_rect(shape)
            for position in [(0, 0), (.5, .5), (1, 1)]:
                self.game.target_position = position
                x1, y1, x2, y2 = SignGameView.tolerance_box(shape, self.game)
                self.assertGreaterEqual(x1, left)
                self.assertGreaterEqual(y1, top)
                self.assertLessEqual(x2, left + width)
                self.assertLessEqual(y2, top + height)

    def test_sprite_order_is_independent_from_class_order(self):
        self.assertEqual(ATLAS_INDEX["ㅐ"], (1, 2))
        self.assertEqual(ATLAS_INDEX["ㅑ"], (2, 2))
        self.assertEqual(ATLAS_INDEX["ㅔ"], (5, 2))
        self.assertEqual(ATLAS_INDEX["ㅕ"], (6, 2))


@unittest.skipIf(FONT is None, "Korean font unavailable")
class RenderTests(unittest.TestCase):
    def setUp(self):
        self.view = SignGameView(FONT, ROOT / "assets" / "sign_hands_rgba.png")
        self.frame = np.full((480, 640, 3), (90, 100, 110), dtype=np.uint8)
        self.game = GameSession(rng=random.Random(2))

    def test_all_hands_have_transparent_background_and_half_opacity(self):
        for jamo in ATLAS_INDEX:
            with self.subTest(jamo=jamo):
                sprite = self.view._sprite(jamo, (164, 184))
                minimum, maximum = sprite.getchannel("A").getextrema()
                self.assertEqual(minimum, 0)
                self.assertGreater(maximum, 80)
                self.assertLessEqual(maximum, 141)

    def test_hand_overlay_leaves_background_visible(self):
        sprite = self.view._sprite("ㄱ", (164, 184))
        alpha = np.asarray(sprite)[:, :, 3]
        dark = Image.new("RGB", sprite.size, (10, 20, 30))
        light = Image.new("RGB", sprite.size, (210, 220, 230))
        self.view._paste_hand(dark, "ㄱ", (0, 0), sprite.size)
        self.view._paste_hand(light, "ㄱ", (0, 0), sprite.size)
        dark_array, light_array = np.asarray(dark), np.asarray(light)
        self.assertTrue(np.all(dark_array[alpha == 0] == (10, 20, 30)))
        # Even the center of the reference hand lets the live background show.
        opaque_hand = alpha > 100
        self.assertTrue(opaque_hand.any())
        self.assertTrue(np.all(light_array[opaque_hand] > dark_array[opaque_hand]))

    def test_opaque_atlas_is_rejected_with_actionable_error(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "opaque.png"
            Image.new("RGB", (70, 50), "white").save(path)
            with self.assertRaisesRegex(ValueError, "sign_hands_rgba"):
                SignGameView(FONT, path)

    def test_all_states_render_and_only_excellent_calls_star(self):
        self.assertEqual(self.view.draw(self.frame, [], self.game, 0).shape, (840, 1100, 3))
        self.game.start(0)
        self.view.draw(self.frame, [], self.game, .1)
        star_calls = []
        self.view._star = lambda *args: star_calls.append(args)
        for grade in ["Good", "Great", "Excellent"]:
            self.game.state = "feedback"
            self.game.feedback_text = grade
            self.game.feedback_confidence = .85
            self.game.feedback_started_at = .1
            star_calls.clear()
            image = self.view.draw(self.frame, [], self.game, .3)
            self.assertEqual(image.shape, (840, 1100, 3))
            self.assertEqual(bool(star_calls), grade == "Excellent")

    def test_timeout_history_graph_has_no_fake_scores(self):
        self.game.start(0)
        for _ in range(5):
            self.game.update(self.game.deadline + .01)
            self.view.draw(self.frame, [], self.game, self.game.deadline + .02)
            self.game.update(self.game.deadline + 1.5)
        self.assertEqual(self.game.state, "results")
        image = self.view.results_image(self.game)
        self.assertEqual(image.size, (1100, 840))
        self.assertTrue(all(j.confidence is None for r in self.game.history for j in r.judgments))


if __name__ == "__main__":
    unittest.main()
