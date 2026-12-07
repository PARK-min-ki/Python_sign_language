"""카메라/TFLite 없이 조합 규칙과 입력 오류를 검증한다."""

import unittest

from hangul_composer import (
    COMPOUND_FINALS,
    LABELS,
    class_kind,
    class_to_jamo,
    compose_jamo,
)


class ClassMappingTests(unittest.TestCase):
    def test_user_confirmed_class_order_and_types(self):
        expected = tuple("ㄱㄴㄷㄹㅁㅂㅅㅇㅈㅊㅋㅌㅍㅎㅏㅐㅑㅒㅓㅔㅕㅖㅗㅛㅜㅠㅡㅣㅚㅟㅢ")
        self.assertEqual(LABELS, expected)
        self.assertEqual(tuple(class_to_jamo(i) for i in range(31)), expected)
        self.assertEqual([class_kind(i) for i in range(31)], [0] * 14 + [1] * 17)

    def test_bad_class_ids_cannot_silently_use_python_negative_index(self):
        for value in (-1, 31, 999):
            with self.subTest(value=value), self.assertRaises(ValueError):
                class_to_jamo(value)
        for value in (True, False, 1.0, "1", None):
            with self.subTest(value=value), self.assertRaises(TypeError):
                class_kind(value)


class CompositionTests(unittest.TestCase):
    def assert_composes(self, sequence, expected):
        result = compose_jamo(sequence, final=True)
        self.assertEqual(result.text, expected)
        self.assertEqual(result.pending, "")
        self.assertIsNone(result.error)

    def test_empty_and_cv_syllables(self):
        self.assert_composes([], "")
        self.assert_composes("ㄱㅏ", "가")
        self.assert_composes("ㅇㅏ", "아")
        self.assert_composes("ㅎㅏㄴㄱㅡㄹ", "한글")
        self.assert_composes("ㅇㅏㄴㄴㅕㅇ", "안녕")

    def test_consonant_lookahead_controls_final_and_next_initial(self):
        self.assert_composes("ㄱㅏㄴㅏ", "가나")
        self.assert_composes("ㄱㅏㄱㄴㅏ", "각나")
        self.assert_composes("ㅇㅏㄴㅈㅏ", "안자")
        self.assert_composes("ㅇㅏㄴㅈㄷㅏ", "앉다")
        self.assert_composes("ㄱㅏㄹㄱㄷㅏ", "갉다")
        self.assert_composes("ㅈㅗㅎㄷㅏ", "좋다")

    def test_only_missing_vowels_are_composed(self):
        for sequence, expected in (
            ("ㄱㅗㅏ", "과"), ("ㄱㅗㅐ", "괘"),
            ("ㅇㅜㅓ", "워"), ("ㅇㅜㅔ", "웨"),
            ("ㅇㅚ", "외"), ("ㅇㅟ", "위"), ("ㅇㅢ", "의"),
            ("ㄱㅗㅏㄴㄱㅗㅐ", "관괘"),
        ):
            with self.subTest(sequence=sequence):
                self.assert_composes(sequence, expected)

    def test_all_thirteen_paired_finals_at_word_end_and_before_syllable(self):
        expected_words = {
            ("ㄱ", "ㄱ"): "갂",
            ("ㄱ", "ㅅ"): "갃", ("ㄴ", "ㅈ"): "갅", ("ㄴ", "ㅎ"): "갆",
            ("ㄹ", "ㄱ"): "갉", ("ㄹ", "ㅁ"): "갊", ("ㄹ", "ㅂ"): "갋",
            ("ㄹ", "ㅅ"): "갌", ("ㄹ", "ㅌ"): "갍", ("ㄹ", "ㅍ"): "갎",
            ("ㄹ", "ㅎ"): "갏", ("ㅂ", "ㅅ"): "값",
            ("ㅅ", "ㅅ"): "갔",
        }
        self.assertEqual(set(expected_words), set(COMPOUND_FINALS))
        for pair, expected in expected_words.items():
            with self.subTest(pair=pair):
                self.assert_composes(("ㄱ", "ㅏ") + pair, expected)
                self.assert_composes(("ㄱ", "ㅏ") + pair + ("ㄷ", "ㅏ"), expected + "다")

    def test_double_finals_and_their_lookahead_ambiguity(self):
        self.assert_composes("ㅂㅏㄱㄱ", "밖")
        self.assert_composes("ㅇㅣㅅㅅㄷㅏ", "있다")
        self.assert_composes("ㅇㅣㅅㅅㅇㅓ", "있어")
        # 다음 모음 바로 앞의 마지막 자음은 항상 다음 초성으로 해석한다.
        self.assert_composes("ㅇㅣㅅㅅㅓ", "잇서")
        self.assertIsNotNone(compose_jamo("ㄱㄱㅏ").error)
        self.assertIsNotNone(compose_jamo("ㅅㅅㅏ").error)

    def test_trailing_consonants_wait_for_next_vowel(self):
        pending = compose_jamo("ㄱㅏㄱㄴ")
        self.assertEqual((pending.text, pending.pending, pending.error), ("가", "ㄱㄴ", None))
        self.assertIsNotNone(compose_jamo("ㄱㅏㄱㄴ", final=True).error)
        self.assert_composes("ㄱㅏㄱㄴㅏ", "각나")
        pending = compose_jamo("ㄱㅏㄹㄱㄷ")
        self.assertEqual((pending.text, pending.pending, pending.error), ("갉", "ㄷ", None))
        self.assertEqual(compose_jamo("ㄱㅏㄹㄱㄷ", final=True).error_index, 4)
        self.assert_composes("ㄱㅏㄹㄱㄷㅏ", "갉다")

    def test_a_preview_final_can_be_reassigned_after_next_vowel(self):
        self.assertEqual(compose_jamo("ㄱㅏㄴ").text, "간")
        self.assert_composes("ㄱㅏㄴㅏ", "가나")
        self.assertEqual(compose_jamo("ㄱㅏㄹㄱ").text, "갉")
        self.assert_composes("ㄱㅏㄹㄱㅏ", "갈가")

    def test_single_initial_is_pending_then_error_at_finalization(self):
        self.assertEqual(compose_jamo("ㄱ").pending, "ㄱ")
        self.assertIsNone(compose_jamo("ㄱ").error)
        self.assertEqual(compose_jamo("ㄱ", final=True).error_index, 0)

    def test_every_prefix_of_valid_words_remains_acceptable_while_typing(self):
        words = ["ㅎㅏㄴㄱㅡㄹ", "ㅇㅏㄴㄴㅕㅇ", "ㄱㅏㄱㄴㅏ", "ㄱㅗㅏㄴㄱㅗㅐ"]
        words.extend("ㄱㅏ" + "".join(pair) + "ㄷㅏ" for pair in COMPOUND_FINALS)
        for word in words:
            for end in range(len(word) + 1):
                with self.subTest(prefix=word[:end], word=word):
                    self.assertIsNone(compose_jamo(word[:end]).error)

    def test_impossible_prefixes_and_precise_zero_based_error_index(self):
        for sequence, error_index in (
            ("ㄱㄴ", 1), ("ㄱㄱㅏ", 1), ("ㅏㅓ", 0), ("ㅏ", 0),
            ("ㄱㅏㅓ", 2), ("ㄱㅗㅏㅐ", 3),
            ("ㄱㅗㅣ", 2), ("ㄱㅜㅣ", 2), ("ㄱㅡㅣ", 2),
            ("ㄱㅏㄱㄴㄷ", 3), ("ㄱㅏㄱㄴㄷㅏ", 3),
            ("ㄱㅏㄹㄱㄷㄴ", 5), ("ㄱㅏㄷㄷㄷㅏ", 3),
            ("ㅎㅏㄴㄱㅡㄹㅏㅓ", 7),
        ):
            with self.subTest(sequence=sequence):
                result = compose_jamo(sequence)
                self.assertIsNotNone(result.error)
                self.assertEqual(result.error_index, error_index)

    def test_unsupported_jamo_and_non_string_tokens_are_errors(self):
        for sequence in (("ㄱ", "ㅘ"), ("ㄲ", "ㅏ"), ("ㄱ", " "), ("ㄱ", None), ("ㄱ", [])):
            with self.subTest(sequence=sequence):
                self.assertIsNotNone(compose_jamo(sequence).error)

    def test_delete_recomputes_without_state_leak(self):
        history = list("ㄱㅏㄴㅏ")
        self.assertEqual(compose_jamo(history).text, "가나")
        history.pop()
        self.assertEqual(compose_jamo(history).text, "간")
        history.pop()
        self.assertEqual(compose_jamo(history).text, "가")
        history.clear()
        self.assertEqual(compose_jamo(history).text, "")


if __name__ == "__main__":
    unittest.main()
