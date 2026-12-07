"""라즈베리파이 지문자 이미지 수집: 클래스 번호 → R/Space → 간격 촬영."""

from __future__ import annotations

import argparse
import json
import math
import time
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from camera_sources import open_camera


# 첨부 그림을 왼쪽에서 오른쪽, 위에서 아래 순서로 읽은 35개 클래스.
LABELS = (
    "ㄱ", "ㄴ", "ㄷ", "ㄹ", "ㅁ", "ㅂ", "ㅅ",
    "ㅇ", "ㅈ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ",
    "ㅏ", "ㅐ", "ㅑ", "ㅒ", "ㅓ", "ㅔ", "ㅕ",
    "ㅖ", "ㅗ", "ㅛ", "ㅜ", "ㅠ", "ㅡ", "ㅣ",
    "ㅘ", "ㅙ", "ㅚ", "ㅝ", "ㅞ", "ㅟ", "ㅢ",
)
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "dataset"
WINDOW_NAME = "Sign image collector"


def class_folder(class_id: int) -> str:
    return f"{class_id:02d}_{LABELS[class_id]}"


def prepare_dataset(output: Path) -> None:
    """클래스별 폴더와 매핑 파일을 만들고 기존 매핑의 변경을 막는다."""
    mapping = {"classes": [
        {"id": i, "label": label, "folder": class_folder(i)}
        for i, label in enumerate(LABELS)
    ]}
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "classes.json"
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != mapping:
            raise ValueError("기존 클래스 목록과 다릅니다. --output으로 새 폴더를 지정하세요.")
    else:
        with manifest.open("x", encoding="utf-8") as stream:
            json.dump(mapping, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    for class_id in range(len(LABELS)):
        (output / class_folder(class_id)).mkdir(exist_ok=True)


@dataclass
class CaptureState:
    interval: float = 0.5
    delay: float = 3.0
    max_images: int = 0
    selected: int | None = None
    pending: str = ""
    recording: bool = False
    next_due: float = 0.0
    burst_count: int = 0
    total_count: int = 0
    status: str = "Type class number (0-34), then press R or Space."

    def stop(self, reason: str = "Stopped. R / Space to start again.") -> None:
        self.recording = False
        self.status = reason

    def commit_class(self) -> bool:
        if self.pending:
            number = int(self.pending)
            if number >= len(LABELS):
                self.status = "Invalid class. Use 0-34; Backspace edits the number."
                return False
            self.selected = number
            self.pending = ""
        if self.selected is None:
            self.status = "Select a class number first (0-34)."
            return False
        self.status = f"Class {self.selected:02d} selected. R / Space to start."
        return True

    def handle_key(self, key: int, now: float) -> bool:
        """종료 키면 True, 그 외에는 클래스 입력과 촬영 상태를 갱신한다."""
        if key in (27, ord("q"), ord("Q")):
            self.stop()
            return True
        if ord("0") <= key <= ord("9"):
            self.stop("Editing class: R / Space to start, Enter to select.")
            if len(self.pending) < 2:
                self.pending += chr(key)
            else:
                self.status = "At most two digits. Use Backspace to edit."
        elif key in (8, 127):
            self.pending = self.pending[:-1]
        elif key in (10, 13):
            self.stop()
            self.commit_class()
        elif key in (ord("r"), ord("R"), 32):
            if self.recording:
                self.stop()
            elif self.commit_class():
                self.recording = True
                self.burst_count = 0
                self.next_due = now + self.delay
                self.status = "Recording. R / Space to stop."
        return False

    def is_due(self, now: float) -> bool:
        return self.recording and now >= self.next_due

    def mark_saved(self, now: float) -> None:
        self.burst_count += 1
        self.total_count += 1
        # 지연된 촬영을 한꺼번에 만회하지 않고 다음 간격부터 계속한다.
        self.next_due = now + self.interval
        if self.max_images and self.burst_count >= self.max_images:
            self.stop("Image limit reached. R / Space to start a new batch.")


def save_frame(frame, output: Path, class_id: int) -> Path:
    import cv2

    # imencode + Python 파일 쓰기로 Windows의 한글 경로도 지원한다.
    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise RuntimeError("JPEG 변환에 실패했습니다.")
    name = f"{datetime.now():%Y%m%d_%H%M%S_%f}_{uuid.uuid4().hex}.jpg"
    path = output / class_folder(class_id) / name
    created = False
    try:
        with path.open("xb") as stream:
            created = True
            stream.write(encoded.tobytes())
    except OSError:
        # 실패한 부분 파일이 학습 데이터에 포함되지 않도록 한다.
        # 배타적 생성에 실패한 기존 파일은 지우지 않는다.
        if created:
            path.unlink()
        raise
    return path


def positive_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("0보다 큰 유한한 숫자를 입력하세요.")
    return number


def nonnegative_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("0 이상의 유한한 숫자를 입력하세요.")
    return number


def nonnegative_int(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("0 이상의 정수를 입력하세요.")
    return number


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("1 이상의 정수를 입력하세요.")
    return number


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("picamera2", "opencv"), default="picamera2",
                        help="CSI 카메라: picamera2, USB 웹캠: opencv")
    parser.add_argument("--camera", type=nonnegative_int, default=0, help="카메라 번호")
    parser.add_argument("--interval", type=positive_float, default=0.5, help="촬영 간격(초)")
    parser.add_argument("--delay", type=nonnegative_float, default=3.0, help="촬영 시작 전 준비 시간(초)")
    parser.add_argument("--max-images", type=nonnegative_int, default=0,
                        help="시작 한 번당 최대 촬영 장수, 0이면 계속 촬영")
    parser.add_argument("--width", type=positive_int, default=640)
    parser.add_argument("--height", type=positive_int, default=480)
    parser.add_argument("--mirror", action="store_true", help="미리보기와 저장 사진을 모두 좌우 반전")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--list-classes", action="store_true", help="클래스 번호만 출력하고 종료")
    return parser.parse_args()


def draw_preview(frame, state: CaptureState, now: float):
    import cv2

    preview = frame.copy()  # 이 화면의 안내 문구는 저장 사진에 들어가지 않는다.
    selected = "none" if state.selected is None else f"{state.selected:02d}"
    mode = "RECORDING" if state.recording else "STOPPED"
    lines = [
        f"Class: {selected} | Input: {state.pending or '-'} | {mode}",
        f"Batch: {state.burst_count} | Session: {state.total_count}",
        state.status,
        "0-34: class | R/Space: start/stop | Q/Esc: quit",
    ]
    if state.recording:
        lines.insert(2, f"Next photo in {max(0, state.next_due - now):.1f}s")
    # 작은 미리보기에도 설명이 들어가도록 글자 크기를 조정한다.
    scale = min(0.52, frame.shape[1] / 1300)
    cv2.rectangle(preview, (0, 0), (frame.shape[1], 26 * len(lines) + 8), (25, 25, 25), -1)
    for index, line in enumerate(lines):
        color = (80, 230, 80) if state.recording else (230, 230, 230)
        cv2.putText(preview, line, (8, 24 + index * 26),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
    return preview


def preview_closed(cv2) -> bool:
    """지원하는 GUI에서만 닫기 상태를 읽는다. Wayland에서는 Q/Esc로 종료한다."""
    framework = getattr(cv2, "currentUIFramework", None)
    if framework is not None and "WAYLAND" in framework().upper():
        return False
    try:
        # 미지원(-1)은 창이 닫힌 것으로 간주하지 않는다.
        return cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) == 0
    except cv2.error:
        return False


def main() -> int:
    args = parse_args()
    print("클래스 번호: " + " / ".join(f"{i}={label}" for i, label in enumerate(LABELS)))
    if args.list_classes:
        return 0
    camera = None
    cv2 = None
    try:
        import cv2

        prepare_dataset(args.output)
        camera = open_camera(args.backend, args.camera, args.width, args.height)
        state = CaptureState(args.interval, args.delay, args.max_images)
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        print(f"저장 위치: {args.output.resolve()}\n번호 → R/Space: 시작 · R/Space: 정지 · Q: 종료")
        while True:
            frame = camera.read()
            if args.mirror:
                frame = cv2.flip(frame, 1)
            cv2.imshow(WINDOW_NAME, draw_preview(frame, state, time.monotonic()))
            key = cv2.waitKey(1)
            old_class = state.selected
            if state.handle_key(key & 0xFF if key >= 0 else -1, time.monotonic()):
                break
            if preview_closed(cv2):
                break
            if old_class != state.selected:
                print(f"선택: {state.selected} = {LABELS[state.selected]}", flush=True)
            if state.is_due(time.monotonic()):
                try:
                    path = save_frame(frame, args.output, state.selected)
                    state.mark_saved(time.monotonic())
                    print(f"저장 [{state.burst_count}]: {path}", flush=True)
                except (OSError, RuntimeError, cv2.error) as error:
                    state.stop("Save failed. Check disk/permissions, then R to retry.")
                    print(f"저장 실패: {error}", flush=True)
        return 0
    except Exception as error:
        print(f"실행 오류: {error}", flush=True)
        return 1
    except KeyboardInterrupt:
        return 0
    finally:
        if camera is not None:
            camera.close()
        if cv2 is not None:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())
