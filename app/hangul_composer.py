"""수어 클래스의 자모를 한글로 조합하는 순수 Python 모듈.

사진의 번호는 0~30(총 31개)이다. 모음 두 개를 합쳐 만드는 네 모음은
별도 클래스가 없으며, ㅚ/ㅟ/ㅢ에는 각각 독립 클래스가 있다.

매 입력마다 전체 이력을 다시 조합하므로 삭제/수정 후에도 상태가 꼬이지 않는다.
``final=False``는 실시간 미리보기, ``final=True``는 단어 확정 검사다.
"""

from dataclasses import dataclass
from numbers import Integral
from typing import Iterable, Optional


LABELS = (
    "ㄱ", "ㄴ", "ㄷ", "ㄹ", "ㅁ", "ㅂ", "ㅅ", "ㅇ", "ㅈ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ",
    "ㅏ", "ㅐ", "ㅑ", "ㅒ", "ㅓ", "ㅔ", "ㅕ", "ㅖ", "ㅗ", "ㅛ", "ㅜ", "ㅠ", "ㅡ", "ㅣ",
    "ㅚ", "ㅟ", "ㅢ",
)

CONSONANTS = frozenset(LABELS[:14])
VOWELS = frozenset(LABELS[14:])

COMPOUND_VOWELS = {
    ("ㅗ", "ㅏ"): "ㅘ",
    ("ㅗ", "ㅐ"): "ㅙ",
    ("ㅜ", "ㅓ"): "ㅝ",
    ("ㅜ", "ㅔ"): "ㅞ",
}

# 현대 한글의 겹받침 11개와 쌍받침 2개(ㄲ/ㅆ), 총 13개 조합이다.
# 쌍받침은 음절 끝에서만 합치며, 음절 시작의 00 오류 규칙은 그대로다.
COMPOUND_FINALS = {
    ("ㄱ", "ㄱ"): "ㄲ",
    ("ㄱ", "ㅅ"): "ㄳ",
    ("ㄴ", "ㅈ"): "ㄵ",
    ("ㄴ", "ㅎ"): "ㄶ",
    ("ㄹ", "ㄱ"): "ㄺ",
    ("ㄹ", "ㅁ"): "ㄻ",
    ("ㄹ", "ㅂ"): "ㄼ",
    ("ㄹ", "ㅅ"): "ㄽ",
    ("ㄹ", "ㅌ"): "ㄾ",
    ("ㄹ", "ㅍ"): "ㄿ",
    ("ㄹ", "ㅎ"): "ㅀ",
    ("ㅂ", "ㅅ"): "ㅄ",
    ("ㅅ", "ㅅ"): "ㅆ",
}

_INITIALS = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
_MEDIALS = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"
_FINALS = ("", "ㄱ", "ㄲ", "ㄳ", "ㄴ", "ㄵ", "ㄶ", "ㄷ", "ㄹ", "ㄺ", "ㄻ", "ㄼ", "ㄽ", "ㄾ", "ㄿ", "ㅀ", "ㅁ", "ㅂ", "ㅄ", "ㅅ", "ㅆ", "ㅇ", "ㅈ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ")


@dataclass(frozen=True)
class ComposeResult:
    """조합 미리보기와 미완성 입력.

    text의 마지막 받침은 다음 모음이 들어오면 다음 음절의 초성으로
    재해석될 수 있다. pending은 아직 음절로 표시할 수 없는 자모이며,
    화면에는 ``text + pending``을 표시하면 된다. error_index는 원본
    자모 이력의 0부터 시작하는 인덱스다. 빈 입력은 정상적인 빈 결과다.
    """

    text: str
    pending: str = ""
    error: Optional[str] = None
    error_index: Optional[int] = None


def _checked_class_id(class_id: int) -> int:
    if isinstance(class_id, bool) or not isinstance(class_id, Integral):
        raise TypeError("class_id는 0~30 범위의 정수여야 합니다.")
    class_id = int(class_id)
    if not 0 <= class_id < len(LABELS):
        raise ValueError("class_id는 0~30 범위여야 합니다(총 31개 클래스).")
    return class_id


def class_to_jamo(class_id: int) -> str:
    """모델의 0부터 시작하는 클래스 ID를 사진에 표시된 자모로 변환한다."""
    return LABELS[_checked_class_id(class_id)]


def class_kind(class_id: int) -> int:
    """자음(0~13)은 0, 모음(14~30)은 1을 반환한다."""
    return int(_checked_class_id(class_id) >= 14)


def _syllable(initial: str, medial: str, final: str = "") -> str:
    return chr(0xAC00 + (_INITIALS.index(initial) * 21 + _MEDIALS.index(medial)) * 28 + _FINALS.index(final))


def compose_jamo(jamo_seq: Iterable[str], final: bool = False) -> ComposeResult:
    """자모 이력을 요청된 0/1 규칙으로 조합한다.

    모음 뒤의 자음이 다음 모음까지 1/2/3개이면 마지막 자음은 다음
    음절의 초성이며, 앞의 0/1/2개는 현재 음절의 받침이다. 단어 끝에서는
    자음 1개는 홑받침, 합법적인 자음 2개는 겹받침/쌍받침으로 확정한다.
    끝의 자음 3개는 다음 음절의 모음이 빠졌으므로 확정할 수 없다.

    예: ㄱㅏㄱㄴ은 미완성이지 즉시 오류가 아니다. 뒤에 ㅏ가 오면 각나가
    된다. 그러나 ㄱㅏㄱㄴㄷ은 첫 두 받침 ㄱㄴ이 불가능하므로 즉시 오류다.
    """
    tokens = tuple(jamo_seq)
    parts = []

    def fail(index: int, message: str, pending_start: int) -> ComposeResult:
        pending = "".join(item if isinstance(item, str) else repr(item) for item in tokens[pending_start:])
        return ComposeResult("".join(parts), pending, "index {}: {}".format(index, message), index)

    for index, token in enumerate(tokens):
        if not isinstance(token, str) or token not in CONSONANTS | VOWELS:
            return fail(index, "지원하지 않는 자모 {!r}입니다. 클래스 0~30의 자모만 입력하세요.".format(token), 0)

    i = 0
    while i < len(tokens):
        syllable_start = i
        initial = tokens[i]
        if initial not in CONSONANTS:
            pattern = "11" if i + 1 < len(tokens) and tokens[i + 1] in VOWELS else "1"
            return fail(i, "음절이 모음({})으로 시작했습니다. 초성이 필요합니다(예: 아 = ㅇ + ㅏ).".format(pattern), i)
        i += 1
        if i == len(tokens):
            if final:
                return fail(i - 1, "초성 {!r} 뒤의 모음이 없어 음절을 완성할 수 없습니다.".format(initial), syllable_start)
            return ComposeResult("".join(parts), initial)
        if tokens[i] in CONSONANTS:
            return fail(i, "음절 시작에서 자음이 연속으로 입력되었습니다(00). 초성 다음에는 모음이 필요합니다.", syllable_start)

        vowel_start = i
        while i < len(tokens) and tokens[i] in VOWELS:
            i += 1
        vowels = tokens[vowel_start:i]
        if len(vowels) > 2:
            return fail(vowel_start + 2, "모음이 3개 이상 연속으로 입력되었습니다. 모음은 최대 2개까지 합칠 수 있습니다.", syllable_start)
        if len(vowels) == 2:
            medial = COMPOUND_VOWELS.get(vowels)
            if medial is None:
                return fail(vowel_start + 1, "모음 {}는 합칠 수 없습니다. ㅗ+ㅏ, ㅗ+ㅐ, ㅜ+ㅓ, ㅜ+ㅔ만 허용합니다. ㅚ/ㅟ/ㅢ는 전용 클래스를 사용하세요.".format("+".join(vowels)), syllable_start)
        else:
            medial = vowels[0]

        consonant_start = i
        while i < len(tokens) and tokens[i] in CONSONANTS:
            i += 1
        consonants = tokens[consonant_start:i]
        count = len(consonants)
        if count > 3:
            parts.append(_syllable(initial, medial))
            return fail(consonant_start + 3, "자음이 4개 이상 연속으로 입력되었습니다. 받침을 만드는 자음 2개와 다음 초성 1개까지만 허용합니다.", consonant_start)

        if i < len(tokens):
            # 다음 모음이 있으므로 마지막 자음은 그 모음의 초성이다.
            if count == 1:
                final_jamo = ""
            elif count == 2:
                final_jamo = consonants[0]
            else:
                final_jamo = COMPOUND_FINALS.get(consonants[:2])
                if final_jamo is None:
                    parts.append(_syllable(initial, medial))
                    return fail(consonant_start + 1, "받침 {}는 가능한 겹받침/쌍받침이 아닙니다.".format("+".join(consonants[:2])), consonant_start)
            parts.append(_syllable(initial, medial, final_jamo))
            i -= 1
            continue

        # 여기부터는 이력의 끝이다. 가능한 입력을 미리 오류로 만들지 않는다.
        if count == 0:
            parts.append(_syllable(initial, medial))
        elif count == 1:
            parts.append(_syllable(initial, medial, consonants[0]))
        elif count == 2:
            compound = COMPOUND_FINALS.get(consonants)
            if compound is not None:
                parts.append(_syllable(initial, medial, compound))
            else:
                parts.append(_syllable(initial, medial))
                if final:
                    return fail(consonant_start + 1, "받침 {}는 가능한 겹받침/쌍받침이 아닙니다. 다음 음절의 모음이 빠졌을 수 있습니다.".format("+".join(consonants)), consonant_start)
                return ComposeResult("".join(parts), "".join(consonants))
        else:
            compound = COMPOUND_FINALS.get(consonants[:2])
            if compound is None:
                parts.append(_syllable(initial, medial))
                return fail(consonant_start + 1, "받침 {}는 가능한 겹받침/쌍받침이 아닙니다.".format("+".join(consonants[:2])), consonant_start)
            parts.append(_syllable(initial, medial, compound))
            if final:
                return fail(consonant_start + 2, "다음 초성 {!r} 뒤에 모음이 필요합니다. 단어 끝에 자음 3개를 받침으로 둘 수 없습니다.".format(consonants[2]), consonant_start + 2)
            return ComposeResult("".join(parts), consonants[2])

    return ComposeResult("".join(parts))
