"""카메라 0 → TFLite 손 탐지 → 자모 목록 → 한글 조합.

실행: python3 sign_language_tflite.py --model best.tflite
카메라 없이 조합 확인: python3 sign_language_tflite.py --demo "ㅇㅏㄴㄴㅕㅇ"
G: 게임 화면 / Space: 게임 시작 / E: 게임 초기화 / G: 인식 화면 복귀
설명: SIGN_TFLITE_README.md, SIGN_GAME_README.md
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import sys
import time

from hangul_composer import LABELS, class_kind, class_to_jamo, compose_jamo


class StableSignGate:
    """일정 시간/프레임 유지한 손 모양을 한 번만 입력한다.

    다른 클래스가 실제로 확정되거나 손을 충분히 내렸을 때 재입력 가능.
    잠깐의 오인식, 여러 손, 일시정지는 동일 문자 재입력을 허용하지 않는다.
    """

    def __init__(self, hold_seconds=0.6, release_seconds=0.4, min_frames=3):
        if (not math.isfinite(hold_seconds) or hold_seconds <= 0
                or not math.isfinite(release_seconds) or release_seconds <= 0
                or not isinstance(min_frames, int) or min_frames < 2):
            raise ValueError("유지/해제 시간은 양수, 최소 프레임 수는 2 이상이어야 합니다.")
        self.hold_seconds = hold_seconds
        self.release_seconds = release_seconds
        self.min_frames = min_frames
        self.last_emitted = None
        self.candidate = None
        self.started_at = None
        self.frames = 0
        self.absent_since = None

    def interrupt(self):
        """진행 중인 안정화만 취소. 중복 입력 방지는 유지한다."""
        self.candidate = self.started_at = self.absent_since = None
        self.frames = 0

    def rearm(self):
        """R 키로 같은 글자를 의도적으로 한 번 더 입력할 수 있게 한다."""
        self.interrupt()
        self.last_emitted = None

    def update(self, class_id, now, allow_release=True):
        if class_id is None:
            self.candidate = self.started_at = None
            self.frames = 0
            if not allow_release:
                self.absent_since = None
            elif self.absent_since is None:
                self.absent_since = now
            elif now - self.absent_since >= self.release_seconds:
                self.last_emitted = None
            return None
        class_to_jamo(class_id)  # 범위를 벗어난 모델 출력은 즉시 오류
        self.absent_since = None
        if class_id != self.candidate:
            self.candidate, self.started_at, self.frames = class_id, now, 1
        else:
            self.frames += 1
        if (class_id != self.last_emitted and self.frames >= self.min_frames
                and now - self.started_at >= self.hold_seconds):
            self.last_emitted = class_id
            return class_id
        return None


class SignSession:
    """인식 순서 보존: [(class_id, 자모, 자음0/모음1), ...]."""

    def __init__(self):
        self.recognized: list[tuple[int, str, int]] = []
        self.finalized = False
        self.result = compose_jamo([])

    def refresh(self, final=False):
        self.result = compose_jamo([item[1] for item in self.recognized], final=final)
        self.finalized = final and self.result.error is None
        return self.result

    def add(self, class_id):
        self.recognized.append((class_id, class_to_jamo(class_id), class_kind(class_id)))
        return self.refresh()

    def undo(self):
        if self.recognized:
            self.recognized.pop()
        return self.refresh()

    def clear(self):
        self.recognized.clear()
        return self.refresh()

    def save(self, path):
        payload = {
            "saved_at": datetime.now().astimezone().isoformat(),
            "class_labels": list(LABELS),
            "recognized": self.recognized,
            "class_ids": [item[0] for item in self.recognized],
            "jamo_list": [item[1] for item in self.recognized],
            "kind_list": [item[2] for item in self.recognized],
            "text": self.result.text,
            "pending": self.result.pending,
            "error": self.result.error,
            "finalized": self.finalized,
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def print_result(session):
    print("인식 목록:", session.recognized)
    print("자음/모음:", [item[2] for item in session.recognized])
    print("완료:" if session.finalized else "조합 미리보기:", session.result.text or "(없음)")
    if session.result.pending:
        print("다음 입력 대기:", session.result.pending)
    if session.result.error:
        print("오류:", session.result.error)


def find_font(custom_path=None):
    from PIL import ImageFont

    candidates = [Path(custom_path)] if custom_path else [
        Path("/usr/share/fonts/truetype/nanum/NanumGothic.ttf"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path("C:/Windows/Fonts/malgun.ttf"),
        Path("/System/Library/Fonts/AppleSDGothicNeo.ttc"),
    ]
    for path in candidates:
        if path.is_file():
            return ImageFont.truetype(str(path), 21)
    raise FileNotFoundError(
        "한글 글꼴이 없습니다. sudo apt install fonts-nanum 또는 --font 한글글꼴.ttf를 사용하세요."
    )


def draw_screen(frame, detections, session, status, paused, font):
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw

    width = 800
    scale = width / frame.shape[1]
    view = cv2.resize(frame, (width, round(frame.shape[0] * scale)))
    labels = []
    for item in detections:
        x1, y1, x2, y2 = [round(x * scale) for x in item.box]
        cv2.rectangle(view, (x1, y1), (x2, y2), (80, 220, 80), 2)
        labels.append((max(0, x1), max(0, y1 - 26),
                       f"{class_to_jamo(item.class_id)} [{item.class_id}] {item.score:.0%}"))
    # The composed word gets its own double-size row. Cache the variant on
    # the reusable font object so Raspberry Pi does not load it every frame.
    result_font = getattr(font, "_sign_result_font", None)
    if result_font is None:
        result_font = font.font_variant(size=font.size * 2)
        font._sign_result_font = result_font
    normal_row = max(33, font.size + 12)
    result_row = max(60, result_font.size + 18)
    panel_height = 20 + normal_row * 6 + result_row
    panel = np.full((panel_height, width, 3), 28, dtype=np.uint8)
    canvas = Image.fromarray(cv2.cvtColor(np.vstack([view, panel]), cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(canvas)
    for x, y, label in labels:
        draw.text((x, y), label, font=font, fill=(100, 255, 110),
                  stroke_width=1, stroke_fill=(0, 0, 0))

    def fit_tail(text, max_width=770, text_font=font):
        if draw.textlength(text, font=text_font) <= max_width:
            return text
        while text and draw.textlength("…" + text, font=text_font) > max_width:
            text = text[1:]
        return "…" + text

    result = session.result
    result_prefix = "완료: " if session.finalized else "조합: "
    result_text = result_prefix + fit_tail(
        result.text, 770 - draw.textlength(result_prefix, font=result_font), result_font)
    lines = [
        (f"{'일시정지' if paused else '인식 중'} | {status}", (160, 230, 255)),
        (result_text, (255, 245, 110)),
        ("입력: " + " ".join(item[1] for item in session.recognized), (235, 235, 235)),
        ("구분: " + " ".join(str(item[2]) for item in session.recognized), (210, 210, 210)),
        (("오류: " + result.error) if result.error else "대기: " + (result.pending or "없음"),
         (255, 120, 120) if result.error else (200, 220, 200)),
        ("Enter: 완료  |  Space: 정지/재개  |  B/Backspace: 한 개 삭제", (210, 210, 210)),
        ("G: 게임  |  C: 초기화  |  R: 재입력  |  S: 저장  |  Q/Esc: 종료", (210, 210, 210)),
    ]
    y = view.shape[0] + 10
    for index, (text, color) in enumerate(lines):
        if index == 1:
            draw.text((12, y), text, font=result_font, fill=color)
            y += result_row
        else:
            draw.text((12, y), fit_tail(text), font=font, fill=color)
            y += normal_row
    return cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)


def run_camera(args, session):
    import cv2
    import tflite_hand_model
    from tflite_hand_model import TFLiteHandModel

    args.model = resolve_model_path(args.model)
    print("실행 코드:", Path(__file__).resolve(), flush=True)
    print("추론 모듈:", Path(tflite_hand_model.__file__).resolve(), flush=True)
    print("선택한 모델:", args.model, flush=True)
    model = TFLiteHandModel(args.model, confidence=args.confidence, iou=args.iou,
                           box_units=args.box_units, num_threads=args.threads,
                           normalization=args.normalization, inspect_only=args.inspect_model)
    print("모델 정보:", json.dumps(model.describe(), ensure_ascii=False, indent=2), flush=True)
    if args.inspect_model:
        return
    font = find_font(args.font)
    gate = StableSignGate(args.hold_seconds, args.release_seconds, args.min_frames)
    cap = cv2.VideoCapture(args.camera)  # 첨부 예제와 같은 카메라 0
    paused = False
    game = None
    game_view = None
    game_active = False
    game_saved = False

    def open_game():
        from sign_game import GameSession
        from sign_game_view import SignGameView
        import random
        new_game = GameSession(rng=random.Random(args.game_seed))
        view = SignGameView(font.path, Path(__file__).resolve().parent / "assets" / "sign_hands_rgba.png")
        return new_game, view

    window = "Korean fingerspelling - TFLite"
    try:
        if not cap.isOpened():
            raise RuntimeError(f"카메라 {args.camera}을 열 수 없습니다. 연결/권한을 확인하세요.")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        print("같은 자모를 반복하려면 손을 내렸다가 다시 들거나 R 키를 누르세요. G: 게임 화면")
        if args.game:
            game, game_view = open_game()
            game_active = True
        while True:
            ret, frame = cap.read()
            if not ret or frame is None or frame.size == 0:
                raise RuntimeError("카메라 프레임을 읽지 못했습니다.")
            if args.mirror:
                frame = cv2.flip(frame, 1)
            if game_active:
                # 안내 그림을 그리기 전의 원본 카메라 영상만 모델에 전달한다.
                detections = model.detect(frame, confidence=0.6) if game.state == "playing" else []
                now = time.monotonic()
                if len(detections) == 1:
                    hand = detections[0]
                    game.update(now, class_id=hand.class_id, confidence=hand.score,
                                inside_target=game_view.hand_inside_target(hand.box, frame.shape, game))
                else:
                    game.update(now)
                if game.state == "results" and not game_saved:
                    try:
                        save_game_result(game, game_view, args.game_output)
                    except OSError as exc:
                        print(f"게임 결과 저장 오류: {exc}. S 키로 다시 저장할 수 있습니다.")
                    # 파일 오류를 매 프레임 반복하지 않는다.
                    game_saved = True
                cv2.imshow(window, game_view.draw(frame, detections, game, now))
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                try:
                    if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                        break
                except cv2.error:
                    pass
                if key in (ord("g"), ord("G")):
                    game_active = False
                    gate.interrupt()
                elif key == ord(" ") and game.state == "lobby":
                    game.start(time.monotonic())
                elif key in (ord("e"), ord("E")):
                    game.reset()
                    game_saved = False
                elif key in (ord("s"), ord("S")) and game.state == "results":
                    try:
                        save_game_result(game, game_view, args.game_output)
                    except OSError as exc:
                        print(f"게임 결과 저장 오류: {exc}")
                continue
            detections = [] if paused else model.detect(frame)
            now = time.monotonic()
            if paused:
                gate.interrupt()
                status = "재개하려면 Space"
            elif len(detections) == 1:
                status = f"{class_to_jamo(detections[0].class_id)} 모양을 유지하세요"
                emitted = gate.update(detections[0].class_id, now)
                if emitted is not None:
                    result = session.add(emitted)
                    print_result(session)
                    if result.error:
                        paused = True
                        print("오류 입력도 목록에 보존했습니다. B로 수정 후 Space로 재개하세요.")
            elif not detections:
                gate.update(None, now)
                status = "손 없음 / 신뢰도 미달"
            else:
                # 여러 손을 임의 순서로 문자열에 추가하지 않는다.
                gate.update(None, now, allow_release=False)
                status = f"오류: 손이 {len(detections)}개 탐지됨. 한 사람의 손 하나만 보여주세요"
            cv2.imshow(window, draw_screen(frame, detections, session, status, paused, font))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            try:
                if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                pass  # 일부 Wayland 환경은 창 속성 조회를 지원하지 않는다.
            if key in (ord("g"), ord("G")):
                game, game_view = open_game()
                game_active, game_saved = True, False
                gate.interrupt()
            elif key == ord(" "):
                # 완료 검사에서만 생긴 '아직 미완성' 오류라면 이어서 입력 가능.
                if paused:
                    session.refresh()
                if paused and session.result.error:
                    print("오류를 B 또는 C로 수정한 후 재개하세요.")
                else:
                    paused = not paused
                    gate.interrupt()
            elif key in (10, 13):
                session.refresh(final=True)
                paused = True
                print_result(session)
            elif key in (ord("b"), ord("B"), 8, 127):
                session.undo()
                gate.interrupt()
                print_result(session)
            elif key in (ord("c"), ord("C")):
                session.clear()
                gate.interrupt()
                print_result(session)
            elif key in (ord("r"), ord("R")):
                gate.rearm()
            elif key in (ord("s"), ord("S")):
                session.save(args.output)
                print("저장:", args.output)
    except cv2.error as exc:
        raise RuntimeError(f"OpenCV 카메라/화면 처리 실패: {exc}") from exc
    finally:
        cap.release()
        cv2.destroyAllWindows()


def save_game_result(game, view, directory):
    """5판의 전체 판정 이력(JSON)과 그래프(PNG)를 같은 이름으로 저장한다."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    stem = "game_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    report = game.summary()
    report["saved_at"] = datetime.now().astimezone().isoformat()
    report["class_labels"] = list(LABELS)
    json_path = directory / (stem + ".json")
    png_path = directory / (stem + ".png")
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    view.results_image(game).save(png_path)
    print("게임 결과 저장:", json_path.resolve(), png_path.resolve())
    return json_path, png_path


def resolve_model_path(model_path):
    """상대 모델 경로는 터미널 위치가 아닌 이 실행 파일의 폴더 기준이다."""
    path = Path(model_path).expanduser()
    if not path.is_absolute():
        path = Path(__file__).resolve().parent / path
    return path.resolve()


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, default=Path("best.tflite"),
                        help="모델 절대 경로 또는 실행 파일 폴더 기준 상대 경로")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--confidence", type=float, default=0.6)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--hold-seconds", type=float, default=0.6)
    parser.add_argument("--release-seconds", type=float, default=0.4)
    parser.add_argument("--min-frames", type=int, default=3)
    parser.add_argument("--box-units", choices=("normalized", "pixels"), default="normalized")
    parser.add_argument("--normalization", choices=("zero-one", "minus-one-one", "raw"), default="zero-one")
    parser.add_argument("--mirror", action="store_true", help="추론과 화면을 모두 좌우 반전 (학습 조건과 일치시킬 것)")
    parser.add_argument("--font", type=Path)
    parser.add_argument("--inspect-model", action="store_true", help="모델 입출력 확인 후 종료")
    parser.add_argument("--list-classes", action="store_true")
    parser.add_argument("--game", action="store_true", help="게임 초기화면에서 시작 (Space로 1판 시작)")
    parser.add_argument("--game-seed", type=int, help="재현 가능한 문장/위치 선택용 난수 시드")
    parser.add_argument("--game-output", type=Path, default=Path("game_results"), help="게임 결과 JSON/PNG 저장 폴더")
    parser.add_argument("--demo", help="카메라/모델 없이 자모 문자열의 최종 조합 검사")
    parser.add_argument("--output", type=Path,
                        default=Path("sign_result_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".json"))
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.list_classes:
        for class_id, label in enumerate(LABELS):
            print(f"{class_id:2}: {label}  구분={class_kind(class_id)}")
        return 0
    session = SignSession()
    exit_code = 0
    try:
        if args.demo is not None:
            # 공백은 데모 입력 가독성을 위한 구분자이며 단어 경계가 아니다.
            for char in args.demo:
                if char.isspace():
                    continue
                if char not in LABELS:
                    raise ValueError(f"클래스가 없는 자모: {char!r}. ㅘ/ㅙ/ㅝ/ㅞ는 두 모음으로 입력하세요.")
                session.add(LABELS.index(char))
        else:
            run_camera(args, session)
    except KeyboardInterrupt:
        print("사용자가 종료했습니다.")
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        print(f"실행 오류: {exc}", file=sys.stderr)
        exit_code = 1
    finally:
        if not args.inspect_model and (exit_code == 0 or session.recognized):
            session.refresh(final=True)
            print_result(session)
            try:
                session.save(args.output)
                print("결과 저장:", args.output.resolve())
            except OSError as exc:
                print(f"저장 오류: {exc}", file=sys.stderr)
                exit_code = 1
            if session.result.error:
                exit_code = 1
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
