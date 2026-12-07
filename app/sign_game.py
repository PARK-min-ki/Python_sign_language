"""Camera-independent rules for the five-round Korean fingerspelling game.

The supplied ``now`` values must come from the same monotonic clock. A score
is a model confidence, not a measured percentage of geometric hand similarity.
"""

from dataclasses import asdict, dataclass
import math
from numbers import Integral
import random
from typing import Optional, Sequence, Tuple

from hangul_composer import COMPOUND_FINALS, COMPOUND_VOWELS, LABELS


INITIALS = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
MEDIALS = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"
FINALS = ("", "ㄱ", "ㄲ", "ㄳ", "ㄴ", "ㄵ", "ㄶ", "ㄷ", "ㄹ", "ㄺ", "ㄻ", "ㄼ", "ㄽ", "ㄾ", "ㄿ", "ㅀ", "ㅁ", "ㅂ", "ㅄ", "ㅅ", "ㅆ", "ㅇ", "ㅈ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ")
PHRASES = (
    "안녕", "고마워", "사랑해", "잘 자", "반가워", "잘 지내", "같이 가",
    "손을 흔들어", "나를 봐", "웃어 봐", "오늘도 힘내", "좋은 하루",
    "반가워요", "잘 먹어", "정말 좋아", "건강해", "안녕하세요",
    "어서 와", "환영해", "우리 친구", "괜찮아", "행복해",
)
LOBBY = "lobby"
PLAYING = "playing"
FEEDBACK = "feedback"
ROUND_END = "round_end"
RESULTS = "results"


@dataclass(frozen=True)
class TargetToken:
    jamo: str
    class_id: int
    syllable_index: int
    char_index: int


def decompose_phrase(phrase: str) -> Tuple[TargetToken, ...]:
    """Split a 2–6 syllable phrase into signs in the actual model label order.

    Spaces are displayed but take neither a sign nor additional time. Missing
    compound vowels and final pairs are split into their two learned signs.
    Tense onsets cannot be signed by this 31-class model and are rejected.
    """
    if not isinstance(phrase, str):
        raise TypeError("게임 문장은 문자열이어야 합니다.")
    labels = {jamo: index for index, jamo in enumerate(LABELS)}
    split_medial = {combined: pair for pair, combined in COMPOUND_VOWELS.items()}
    split_final = {combined: pair for pair, combined in COMPOUND_FINALS.items()}
    result = []
    syllable_index = 0
    for char_index, char in enumerate(phrase):
        if char == " ":
            continue
        offset = ord(char) - 0xAC00
        if not 0 <= offset < 11172:
            raise ValueError("문장에는 완성형 한글과 공백만 사용할 수 있습니다: {!r}".format(char))
        onset = INITIALS[offset // 588]
        medial = MEDIALS[(offset % 588) // 28]
        final = FINALS[offset % 28]
        if onset not in labels:
            raise ValueError("모델에 없는 된소리 초성 {!r}은 게임에서 사용할 수 없습니다.".format(onset))
        signs = [onset]
        signs.extend((medial,) if medial in labels else split_medial[medial])
        if final:
            signs.extend((final,) if final in labels else split_final[final])
        result.extend(TargetToken(sign, labels[sign], syllable_index, char_index) for sign in signs)
        syllable_index += 1
    if not 2 <= syllable_index <= 6:
        raise ValueError("게임 문장은 공백을 제외한 한글 2~6글자여야 합니다.")
    return tuple(result)


def grade_confidence(confidence: float) -> Optional[str]:
    """60% <= Good < 70% <= Great < 80% <= Excellent <= 100%."""
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not math.isfinite(confidence):
        return None
    if not 0.0 <= confidence <= 1.0:
        return None
    # float32 0.7은 0.699999988...로 전달된다. 표현 오차만 정리한다.
    confidence = round(confidence, 7)
    if confidence < 0.6:
        return None
    if confidence < 0.7:
        return "Good"
    if confidence < 0.8:
        return "Great"
    return "Excellent"


@dataclass(frozen=True)
class GameConfig:
    rounds: int = 5
    seconds_per_syllable: float = 10.0
    hold_seconds: float = 0.25
    min_frames: int = 2
    feedback_seconds: float = 0.55
    round_end_seconds: float = 1.4

    def __post_init__(self):
        for name in ("rounds", "min_frames"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError("{} must be a positive integer".format(name))
        for name in ("seconds_per_syllable", "feedback_seconds", "round_end_seconds"):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError("{} must be finite and positive".format(name))
        if not isinstance(self.hold_seconds, (int, float)) or not math.isfinite(self.hold_seconds) or self.hold_seconds < 0:
            raise ValueError("hold_seconds must be finite and nonnegative")


@dataclass(frozen=True)
class Judgment:
    token_index: int
    jamo: str
    class_id: int
    syllable_index: int
    confidence: Optional[float]
    grade: Optional[str]
    elapsed: float
    status: str


@dataclass(frozen=True)
class RoundResult:
    round_number: int
    phrase: str
    duration: float
    elapsed: float
    success: bool
    judgments: Tuple[Judgment, ...]

    @property
    def mean_confidence(self) -> Optional[float]:
        scores = [item.confidence for item in self.judgments if item.confidence is not None]
        return sum(scores) / len(scores) if scores else None

    @property
    def completion_percent(self) -> float:
        return 100.0 * sum(item.status == "accepted" for item in self.judgments) / len(self.judgments)


class GameSession:
    """Finite-state game; only accepts the requested class inside its guide.

    ``target_position`` is two random fractions in [0, 1]. The renderer maps
    them into the safe placement area after subtracting its guide dimensions.
    At least two qualifying frames over 0.25 seconds are needed by default;
    any wrong class, low confidence, or out-of-guide hand resets that hold.
    """

    def __init__(self, rng=None, config: Optional[GameConfig] = None,
                 phrases: Sequence[str] = PHRASES):
        self.rng = rng if rng is not None else random.Random()
        self.config = config if config is not None else GameConfig()
        self.phrases = tuple(phrases)
        if not self.phrases:
            raise ValueError("최소 한 개의 게임 문장이 필요합니다.")
        self._phrase_tokens = {phrase: decompose_phrase(phrase) for phrase in self.phrases}
        self.reset()

    def reset(self):
        self.state = LOBBY
        self.phrase = ""
        self.tokens = ()
        self.token_index = 0
        self.round_number = 0
        self.round_started_at = 0.0
        self.deadline = 0.0
        self.duration = 0.0
        self.target_position = (0.5, 0.5)
        self.feedback_text = ""
        self.feedback_confidence = None
        self.feedback_started_at = 0.0
        self.message = "Space를 눌러 수어 게임을 시작해요!"
        self.history = []
        self.judgments = []
        self._phrase_bag = []
        self._transition_at = 0.0
        self._round_finished = False
        self._last_now = None
        self._clear_hold()

    @property
    def current_token(self) -> Optional[TargetToken]:
        if 0 <= self.token_index < len(self.tokens):
            return self.tokens[self.token_index]
        return None

    @property
    def completed_text(self) -> str:
        """Show only whole syllables whose entire target sequence was accepted."""
        if not self.judgments:
            return ""
        next_index = len(self.judgments)
        end = self.tokens[next_index].char_index if next_index < len(self.tokens) else len(self.phrase)
        return self.phrase[:end].rstrip()

    def remaining(self, now: float) -> float:
        if self.state == LOBBY:
            return 0.0
        if self._round_finished and self.history:
            return max(0.0, self.duration - self.history[-1].elapsed)
        return max(0.0, self.deadline - now)

    def start(self, now: float) -> bool:
        """Space starts the lobby once; pressing it while playing cannot reset time."""
        self._validate_now(now)
        if self.state != LOBBY:
            return False
        self._start_round(now)
        return True

    def update(self, now: float, class_id=None, confidence: float = 0.0,
               inside_target: bool = False):
        """Update timers first, then process one fresh inference result, if any."""
        self._validate_now(now)
        if self.state in (LOBBY, RESULTS):
            return
        # A slow inference that finishes at/after the deadline cannot score.
        if self.state in (PLAYING, FEEDBACK) and not self._round_finished and now >= self.deadline:
            self._finish_round(False, self.deadline)
            self._show_round_end(now)
            return
        if self.state == FEEDBACK and now >= self._transition_at:
            if self._round_finished:
                self._show_round_end(now)
            else:
                self.token_index += 1
                self._move_target()
                self._clear_hold()
                self.state = PLAYING
                self.feedback_text = ""
                self.feedback_confidence = None
                # The caller's geometry flag belongs to the old card. Require
                # a fresh frame after moving to a new target, even if its class
                # is identical to the preceding sign.
                return
        if self.state == ROUND_END and now >= self._transition_at:
            if len(self.history) == self.config.rounds:
                self.state = RESULTS
                self.message = "수고했어요! 내 수어 기록을 확인해요."
            else:
                self._start_round(now)
            return
        if self.state != PLAYING:
            return
        valid_class = isinstance(class_id, Integral) and not isinstance(class_id, bool)
        grade = grade_confidence(confidence)
        if not valid_class or class_id != self.current_token.class_id or not inside_target or grade is None:
            self._clear_hold()
            return
        if self._hold_started_at is None:
            self._hold_started_at = now
        # Multiple calls with the same timestamp are not independent frames.
        if self._hold_last_at != now:
            self._hold_frames += 1
            self._hold_scores.append(float(confidence))
            self._hold_last_at = now
        if (self._hold_frames < self.config.min_frames or
                now - self._hold_started_at + 1e-9 < self.config.hold_seconds):
            return
        score = sum(self._hold_scores) / len(self._hold_scores)
        token = self.current_token
        judgment = Judgment(self.token_index, token.jamo, token.class_id,
                            token.syllable_index, score, grade_confidence(score),
                            now - self.round_started_at, "accepted")
        self.judgments.append(judgment)
        self.feedback_text = judgment.grade
        self.feedback_confidence = score
        self.feedback_started_at = now
        self.state = FEEDBACK
        self._transition_at = now + self.config.feedback_seconds
        self._clear_hold()
        if len(self.judgments) == len(self.tokens):
            # Success is recorded now, even if its cosmetic effect ends later.
            self._finish_round(True, now)

    def graph_points(self):
        points = []
        for round_result in self.history:
            for item in round_result.judgments:
                points.append({
                    "round_number": round_result.round_number,
                    "judgment_number": len(points) + 1,
                    "jamo": item.jamo,
                    "confidence": item.confidence,
                    "grade": item.grade,
                    "status": item.status,
                })
        return points

    def summary(self):
        rounds = []
        for result in self.history:
            record = asdict(result)
            record["mean_confidence"] = result.mean_confidence
            record["completion_percent"] = result.completion_percent
            rounds.append(record)
        return {
            "state": self.state,
            "planned_rounds": self.config.rounds,
            "completed_rounds": len(self.history),
            "successful_rounds": sum(result.success for result in self.history),
            "metric": "model_confidence_for_accepted_target_signs",
            "metric_note": "모델 신뢰도입니다. 실제 손 모양 유사도나 검증 정확도가 아닙니다. 미완료 자모는 null입니다.",
            "rounds": rounds,
            "graph_points": self.graph_points(),
        }

    def _validate_now(self, now):
        if not isinstance(now, (int, float)) or not math.isfinite(now):
            raise ValueError("now must be a finite monotonic time")
        if self._last_now is not None and now < self._last_now:
            raise ValueError("게임 시계는 이전 시각으로 돌아갈 수 없습니다.")
        self._last_now = now

    def _start_round(self, now):
        if not self._phrase_bag:
            self._phrase_bag = list(dict.fromkeys(self.phrases))
            self.rng.shuffle(self._phrase_bag)
        self.phrase = self._phrase_bag.pop()
        self.tokens = self._phrase_tokens[self.phrase]
        self.round_number = len(self.history) + 1
        self.token_index = 0
        self.round_started_at = now
        self.duration = (1 + self.tokens[-1].syllable_index) * self.config.seconds_per_syllable
        self.deadline = now + self.duration
        self.judgments = []
        self._round_finished = False
        self.state = PLAYING
        self.feedback_text = ""
        self.feedback_confidence = None
        self.message = "손을 검은 테두리 안에 맞춰 주세요."
        self._clear_hold()
        self._move_target()

    def _move_target(self):
        # Avoid a practically stationary target while retaining random positions.
        previous = self.target_position
        for _ in range(16):
            candidate = (self.rng.random(), self.rng.random())
            if math.hypot(candidate[0] - previous[0], candidate[1] - previous[1]) >= 0.22:
                break
        self.target_position = candidate

    def _clear_hold(self):
        self._hold_started_at = None
        self._hold_last_at = None
        self._hold_frames = 0
        self._hold_scores = []

    def _finish_round(self, success, ended_at):
        elapsed = min(self.duration, max(0.0, ended_at - self.round_started_at))
        all_judgments = list(self.judgments)
        for index in range(len(self.judgments), len(self.tokens)):
            token = self.tokens[index]
            all_judgments.append(Judgment(index, token.jamo, token.class_id,
                                          token.syllable_index, None, None,
                                          elapsed, "missed"))
        self.history.append(RoundResult(self.round_number, self.phrase, self.duration,
                                        elapsed, success, tuple(all_judgments)))
        self._round_finished = True
        self._clear_hold()

    def _show_round_end(self, now):
        self.state = ROUND_END
        self._transition_at = now + self.config.round_end_seconds
        self.message = ("문장 완성! 정말 멋져요!" if self.history[-1].success
                        else "앗, 시간이 다 됐어요! 다시 도전해 봐요!")
