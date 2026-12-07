import json
import math
import random
import struct
import unittest

from hangul_composer import LABELS
from sign_game import (
    FEEDBACK, LOBBY, PHRASES, PLAYING, RESULTS, ROUND_END,
    GameConfig, GameSession, decompose_phrase, grade_confidence,
)


class PhraseTests(unittest.TestCase):
    def test_confirmed_class_mapping_and_vowels(self):
        for phrase, jamo, expected in (("개야", "ㅐ", 15), ("개야", "ㅑ", 16),
                                        ("여세", "ㅕ", 20), ("여세", "ㅔ", 19)):
            token = next(token for token in decompose_phrase(phrase) if token.jamo == jamo)
            self.assertEqual(expected, token.class_id)

    def test_basic_decomposition(self):
        tokens = decompose_phrase("안녕")
        self.assertEqual("ㅇㅏㄴㄴㅕㅇ", "".join(token.jamo for token in tokens))
        self.assertEqual([0, 0, 0, 1, 1, 1], [token.syllable_index for token in tokens])
        self.assertEqual([0, 0, 0, 1, 1, 1], [token.char_index for token in tokens])
        self.assertTrue(all(LABELS[token.class_id] == token.jamo for token in tokens))

    def test_spaces_preserve_character_indices_without_extra_syllables(self):
        tokens = decompose_phrase("잘 자")
        self.assertEqual([0, 0, 0, 2, 2], [token.char_index for token in tokens])
        self.assertEqual(1, tokens[-1].syllable_index)

    def test_compound_vowels_split_into_learned_signs(self):
        self.assertEqual("ㄱㅗㅏㄱㅗㅐㄱㅜㅓㄱㅜㅔ",
                         "".join(token.jamo for token in decompose_phrase("과괘궈궤")))

    def test_existing_compound_vowel_classes_stay_single_sign(self):
        self.assertEqual("ㅇㅚㅇㅟㅇㅢ", "".join(token.jamo for token in decompose_phrase("외위의")))

    def test_compound_and_double_finals_split(self):
        self.assertEqual("ㅇㅏㄴㅎㅇㅏㄴㅈㄱㅏㅂㅅㅇㅕㄱㄱ",
                         "".join(token.jamo for token in decompose_phrase("않앉값엮")))

    def test_double_final_ss(self):
        self.assertEqual("ㅇㅣㅅㅅㅇㅓ", "".join(token.jamo for token in decompose_phrase("있어")))

    def test_all_builtin_phrases_are_supported(self):
        self.assertGreaterEqual(len(PHRASES), 15)
        for phrase in PHRASES:
            with self.subTest(phrase=phrase):
                tokens = decompose_phrase(phrase)
                self.assertTrue(2 <= tokens[-1].syllable_index + 1 <= 6)
                self.assertTrue(all(token.jamo == LABELS[token.class_id] for token in tokens))

    def test_invalid_phrases_fail_before_game_start(self):
        for phrase in ("", "가", "가나다라마바사", "함께 가", "123", "안녕!", "ㄱㅏ", "안\n녕"):
            with self.subTest(phrase=phrase), self.assertRaises(ValueError):
                decompose_phrase(phrase)
        with self.assertRaises(TypeError):
            decompose_phrase(None)


class ConfidenceTests(unittest.TestCase):
    def test_float32_boundaries_from_actual_model_dtype(self):
        for value, grade in ((0.6, "Good"), (0.7, "Great"), (0.8, "Excellent")):
            float32_value = struct.unpack("f", struct.pack("f", value))[0]
            self.assertEqual(grade_confidence(float32_value), grade)

    def test_exact_boundaries(self):
        cases = ((0.5999, None), (0.6, "Good"), (0.6999, "Good"), (0.7, "Great"),
                 (0.7999, "Great"), (0.8, "Excellent"), (1.0, "Excellent"), (1.001, None))
        for confidence, expected in cases:
            with self.subTest(confidence=confidence):
                self.assertEqual(expected, grade_confidence(confidence))

    def test_invalid_scores_do_not_pass(self):
        for confidence in (float("nan"), float("inf"), -float("inf"), -1, None, "0.9", True):
            with self.subTest(confidence=confidence):
                self.assertIsNone(grade_confidence(confidence))


class GameTests(unittest.TestCase):
    def session(self, phrase="안녕", config=None):
        return GameSession(rng=random.Random(123), phrases=(phrase,), config=config)

    def accept(self, game, at, score=0.85):
        class_id = game.current_token.class_id
        game.update(at, class_id, score, True)
        game.update(at + game.config.hold_seconds + 0.001, class_id, score, True)
        return at + game.config.hold_seconds + 0.001

    def complete_round(self, game, at):
        while len(game.history) < game.round_number:
            at = self.accept(game, at)
            self.assertEqual(FEEDBACK, game.state)
            at += game.config.feedback_seconds + 0.001
            game.update(at)
        self.assertTrue(game.history[-1].success)
        return at

    def test_lobby_space_starts_once_and_duration_counts_syllables(self):
        game = self.session("손을 흔들어")
        self.assertEqual(LOBBY, game.state)
        self.assertIsNone(game.current_token)
        self.assertTrue(game.start(100))
        self.assertEqual(PLAYING, game.state)
        self.assertEqual(50, game.duration)
        self.assertEqual(150, game.deadline)
        self.assertFalse(game.start(102))
        self.assertEqual(150, game.deadline)
        self.assertEqual(48, game.remaining(102))

    def test_hold_needs_time_and_two_independent_frames(self):
        game = self.session()
        game.start(0)
        correct = game.current_token.class_id
        game.update(0.1, correct, 0.9, True)
        game.update(0.1, correct, 0.9, True)
        game.update(0.2, correct, 0.9, True)
        self.assertEqual([], game.judgments)
        game.update(0.35, correct, 0.9, True)
        self.assertEqual(FEEDBACK, game.state)
        self.assertEqual(1, len(game.judgments))

    def test_wrong_class_outside_or_low_score_resets_hold(self):
        for bad_class, score, inside in ((1, 0.9, True), (7, 0.59, True),
                                          (7, 0.9, False), (None, 0.9, True),
                                          (True, 0.9, True)):
            with self.subTest(bad_class=bad_class, score=score, inside=inside):
                game = self.session()
                game.start(0)
                correct = game.current_token.class_id
                game.update(0.01, correct, 0.9, True)
                game.update(0.2, bad_class, score, inside)
                game.update(0.3, correct, 0.9, True)
                self.assertEqual(PLAYING, game.state)
                self.assertEqual([], game.judgments)
                game.update(0.56, correct, 0.9, True)
                self.assertEqual(1, len(game.judgments))

    def test_average_confidence_of_stable_frames_is_reported(self):
        game = self.session()
        game.start(0)
        class_id = game.current_token.class_id
        game.update(0, class_id, 0.6, True)
        game.update(0.3, class_id, 0.8, True)
        self.assertEqual("Great", game.feedback_text)
        self.assertAlmostEqual(0.7, game.feedback_confidence)

    def test_effect_lockout_and_random_new_target(self):
        game = self.session()
        game.start(0)
        original_position = game.target_position
        accepted_at = self.accept(game, 0.1)
        self.assertEqual(0, game.token_index)
        game.update(accepted_at + 0.01, game.current_token.class_id, 0.9, True)
        self.assertEqual(1, len(game.judgments))
        game.update(accepted_at + game.config.feedback_seconds + 0.01)
        self.assertEqual(PLAYING, game.state)
        self.assertEqual(1, game.token_index)
        self.assertNotEqual(original_position, game.target_position)
        self.assertTrue(all(0 <= value <= 1 for value in game.target_position))

    def test_consecutive_identical_classes_need_separate_holds(self):
        game = self.session("안녕")
        game.start(0)
        now = 0.01
        for _ in range(3):
            now = self.accept(game, now)
            now += game.config.feedback_seconds + 0.01
            game.update(now)
        self.assertEqual("ㄴ", game.current_token.jamo)
        self.assertEqual(3, len(game.judgments))
        game.update(now + 0.01, game.current_token.class_id, 0.9, True)
        self.assertEqual(3, len(game.judgments))
        game.update(now + 0.27, game.current_token.class_id, 0.9, True)
        self.assertEqual(4, len(game.judgments))

    def test_completed_text_only_appears_after_whole_syllable(self):
        game = self.session()
        game.start(0)
        now = 0.01
        for index in range(3):
            now = self.accept(game, now)
            self.assertEqual("안" if index == 2 else "", game.completed_text)
            now += game.config.feedback_seconds + 0.01
            game.update(now)

    def test_target_transition_discards_old_geometry_even_if_class_repeats(self):
        game = self.session("안녕")
        game.start(0)
        now = 0.01
        for _ in range(2):
            now = self.accept(game, now)
            now += game.config.feedback_seconds + 0.01
            game.update(now)
        now = self.accept(game, now)
        old_class = game.current_token.class_id
        now += game.config.feedback_seconds + 0.01
        game.update(now, old_class, 0.9, True)
        self.assertEqual(old_class, game.current_token.class_id)
        # This is the first frame whose gate belongs to the new position.
        game.update(now + 0.3, old_class, 0.9, True)
        self.assertEqual(3, len(game.judgments))
        game.update(now + 0.6, old_class, 0.9, True)
        self.assertEqual(4, len(game.judgments))

    def test_deadline_rejects_detection_even_with_preexisting_hold(self):
        for delay in (0.0, 0.3, 20.0):
            with self.subTest(delay=delay):
                game = self.session()
                game.start(10)
                class_id = game.current_token.class_id
                game.update(game.deadline - 0.3, class_id, 0.99, True)
                game.update(game.deadline + delay, class_id, 0.99, True)
                self.assertEqual(ROUND_END, game.state)
                self.assertEqual([], game.judgments)
                self.assertFalse(game.history[0].success)
                self.assertEqual(game.duration, game.history[0].elapsed)
                self.assertTrue(all(item.confidence is None for item in game.history[0].judgments))

    def test_time_spent_on_nonfinal_effect_counts_against_deadline(self):
        game = self.session()
        game.start(0)
        self.accept(game, game.deadline - 0.6)
        self.assertEqual(FEEDBACK, game.state)
        game.update(game.deadline)
        self.assertEqual(ROUND_END, game.state)
        self.assertFalse(game.history[0].success)
        self.assertEqual(1, sum(item.status == "accepted" for item in game.history[0].judgments))

    def test_final_success_survives_effect_crossing_deadline(self):
        game = self.session("가나")
        game.start(0)
        now = 0.01
        for _ in range(3):
            now = self.accept(game, now)
            now += game.config.feedback_seconds + 0.01
            game.update(now)
        accepted_at = self.accept(game, game.deadline - 0.5)
        self.assertLess(accepted_at, game.deadline)
        self.assertTrue(game.history[0].success)
        self.assertEqual("가나", game.completed_text)
        game.update(game.deadline + 0.5)
        self.assertEqual(ROUND_END, game.state)
        self.assertEqual(1, len(game.history))
        self.assertTrue(game.history[0].success)

    def test_exactly_five_timeouts_then_results_and_reset(self):
        game = self.session()
        game.start(0)
        for index in range(5):
            self.assertEqual(index + 1, game.round_number)
            now = game.deadline
            game.update(now)
            self.assertEqual(ROUND_END, game.state)
            self.assertEqual(index + 1, len(game.history))
            game.update(now + game.config.round_end_seconds + 0.01)
        self.assertEqual(RESULTS, game.state)
        game.update(1000, 7, 0.99, True)
        self.assertEqual(5, len(game.history))
        self.assertFalse(game.start(1001))
        game.reset()
        self.assertEqual(LOBBY, game.state)
        self.assertEqual([], game.history)
        self.assertEqual([], game.graph_points())
        game.start(1002)
        self.assertEqual(1, game.round_number)

    def test_five_successes_auto_advance(self):
        game = self.session("가나")
        game.start(0)
        now = 0.01
        for _ in range(5):
            now = self.complete_round(game, now)
            self.assertEqual(ROUND_END, game.state)
            now += game.config.round_end_seconds + 0.01
            game.update(now)
        self.assertEqual(RESULTS, game.state)
        self.assertTrue(all(result.success for result in game.history))
        self.assertEqual(5, len(game.history))

    def test_round_summary_reports_accepted_confidence_and_misses_separately(self):
        game = self.session("가나")
        game.start(0)
        self.accept(game, 0.01, 0.65)
        game.update(game.deadline)
        result = game.history[0]
        self.assertAlmostEqual(0.65, result.mean_confidence)
        self.assertEqual(25, result.completion_percent)
        points = game.graph_points()
        self.assertEqual([1, 2, 3, 4], [item["judgment_number"] for item in points])
        self.assertEqual([0.65, None, None, None], [item["confidence"] for item in points])
        summary = json.loads(json.dumps(game.summary(), ensure_ascii=False, allow_nan=False))
        self.assertEqual(1, summary["completed_rounds"])
        self.assertEqual(0, summary["successful_rounds"])
        self.assertEqual(25, summary["rounds"][0]["completion_percent"])
        self.assertIn("model_confidence", summary["metric"])

    def test_no_success_does_not_claim_zero_confidence(self):
        game = self.session()
        game.start(0)
        game.update(game.deadline)
        self.assertIsNone(game.history[0].mean_confidence)
        self.assertEqual(0, game.history[0].completion_percent)

    def test_builtin_random_phrases_do_not_repeat_during_five_rounds(self):
        game = GameSession(rng=random.Random(42))
        game.start(0)
        for _ in range(5):
            now = game.deadline
            game.update(now)
            game.update(now + game.config.round_end_seconds + 0.01)
        self.assertEqual(5, len({item.phrase for item in game.history}))

    def test_invalid_clock_and_configuration_are_rejected(self):
        game = self.session()
        game.start(1)
        for now in (0, float("nan"), float("inf")):
            with self.subTest(now=now), self.assertRaises(ValueError):
                game.update(now)
        for kwargs in ({"rounds": 0}, {"rounds": 2.5}, {"min_frames": 0},
                       {"seconds_per_syllable": 0}, {"hold_seconds": -0.1},
                       {"feedback_seconds": math.nan}, {"round_end_seconds": 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                GameConfig(**kwargs)
        with self.assertRaises(ValueError):
            GameSession(phrases=())


if __name__ == "__main__":
    unittest.main()
