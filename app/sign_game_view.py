"""Pillow/OpenCV rendering for the five-round finger-spelling game.

The hand-only RGBA atlas is selected by jamo, never by the model class order.
Its transparent background and 55% hand opacity keep the live camera visible.
Confidence bars show model confidence, not calibrated signing accuracy.
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


# 그림에 인쇄된 자모 순서다. 모델 클래스 배열(LABELS)과는 별개다.
ATLAS_ROWS = ("ㄱㄴㄷㄹㅁㅂㅅ", "ㅇㅈㅊㅋㅌㅍㅎ", "ㅏㅐㅑㅒㅓㅔㅕ",
              "ㅖㅗㅛㅜㅠㅡㅣ", "ㅘㅚㅙㅝㅟㅞㅢ")
ATLAS_INDEX = {jamo: (column, row) for row, values in enumerate(ATLAS_ROWS)
               for column, jamo in enumerate(values)}


class SignGameView:
    WIDTH = 1100
    HEIGHT = 840
    ARENA = (24, 142, 1076, 582)
    INK = "#243B45"
    MUTED = "#6B8084"
    TEAL = "#168F86"
    CORAL = "#E66F72"
    BG = "#F6F3EA"
    HAND_OPACITY = 0.55
    TARGET_MARGIN = 0.20
    MIN_HAND_OVERLAP = 0.30

    def __init__(self, font_path, atlas_path):
        self.font_path = str(font_path)
        self._fonts = {}
        atlas_path = Path(atlas_path)
        if not atlas_path.is_file():
            raise FileNotFoundError(f"게임 손 모양 이미지가 없습니다: {atlas_path}")
        with Image.open(atlas_path) as source:
            self.atlas = source.convert("RGBA")
        alpha_min, alpha_max = self.atlas.getchannel("A").getextrema()
        if alpha_min == 255 or alpha_max == 0:
            raise ValueError("손 그림에 투명 배경이 없습니다. assets/sign_hands_rgba.png를 사용하세요.")
        self._sprites = {}
        self.font(31)  # 23 pt at a 96 dpi display, rounded to 31 physical pixels.

    def font(self, size):
        size = int(size)
        if size not in self._fonts:
            self._fonts[size] = ImageFont.truetype(self.font_path, size)
        return self._fonts[size]

    def _text(self, draw, xy, value, size=20, color=None, anchor=None, **kwargs):
        draw.text(xy, str(value), font=self.font(size), fill=color or self.INK,
                  anchor=anchor, **kwargs)

    def _center(self, draw, box, value, size=20, color=None):
        self._text(draw, ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2),
                   value, size, color, anchor="mm")

    def _base(self):
        canvas = Image.new("RGB", (self.WIDTH, self.HEIGHT), self.BG)
        draw = ImageDraw.Draw(canvas)
        draw.ellipse((931, -143, 1231, 170), fill="#E4EEE6")
        draw.ellipse((-104, 734, 134, 973), fill="#F0DCD5")
        return canvas, draw

    @classmethod
    def camera_rect(cls, frame_shape):
        """Return the contain-fit camera rectangle and raw-frame scale."""
        raw_h, raw_w = frame_shape[:2]
        if raw_w <= 0 or raw_h <= 0:
            raise ValueError("카메라 영상의 크기가 올바르지 않습니다.")
        x1, y1, x2, y2 = cls.ARENA
        scale = min((x2 - x1) / raw_w, (y2 - y1) / raw_h)
        width, height = round(raw_w * scale), round(raw_h * scale)
        left, top = x1 + (x2 - x1 - width) // 2, y1 + (y2 - y1 - height) // 2
        return left, top, width, height, scale

    @classmethod
    def target_box(cls, frame_shape, game):
        """Hand reference rectangle in output pixels.

        Core positions are fractions of the safe placement range. Both drawing
        and hand gating call this function, so letterboxing cannot shift the ROI.
        """
        left, top, width, height, _ = cls.camera_rect(frame_shape)
        guide_width = max(24, min(164, width - 24, int((height - 80) / 1.12)))
        guide_height = round(guide_width * 1.12)
        px, py = game.target_position
        px, py = min(1.0, max(0.0, px)), min(1.0, max(0.0, py))
        x1 = left + 12 + round(px * max(0, width - guide_width - 24))
        y1 = top + 62 + round(py * max(0, height - guide_height - 74))
        return x1, y1, x1 + guide_width, y1 + guide_height

    @classmethod
    def display_box(cls, box, frame_shape):
        left, top, _, _, scale = cls.camera_rect(frame_shape)
        x1, y1, x2, y2 = box
        return (left + x1 * scale, top + y1 * scale,
                left + x2 * scale, top + y2 * scale)

    @classmethod
    def tolerance_box(cls, frame_shape, game):
        """Visible, forgiving hit area: expand the guide 20% on each side."""
        x1, y1, x2, y2 = cls.target_box(frame_shape, game)
        dx, dy = (x2 - x1) * cls.TARGET_MARGIN, (y2 - y1) * cls.TARGET_MARGIN
        left, top, width, height, _ = cls.camera_rect(frame_shape)
        return (max(left, x1 - dx), max(top, y1 - dy),
                min(left + width, x2 + dx), min(top + height, y2 + dy))

    @classmethod
    def hand_inside_target(cls, box, frame_shape, game):
        """Center in the expanded area and 30% hand overlap; no exact fit."""
        if game.current_token is None:
            return False
        x1, y1, x2, y2 = cls.display_box(box, frame_shape)
        if not all(math.isfinite(x) for x in (x1, y1, x2, y2)) or x2 <= x1 or y2 <= y1:
            return False
        _, _, width, height, _ = cls.camera_rect(frame_shape)
        hand_area = (x2 - x1) * (y2 - y1)
        # A nearly full-frame detector box must not pass the relaxed location
        # rule just because it overlaps the guide by accident.
        if hand_area >= width * height * 0.65:
            return False
        gx1, gy1, gx2, gy2 = cls.tolerance_box(frame_shape, game)
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        if not (gx1 <= cx <= gx2 and gy1 <= cy <= gy2):
            return False
        intersection = max(0, min(x2, gx2) - max(x1, gx1)) * max(0, min(y2, gy2) - max(y1, gy1))
        return intersection / hand_area >= cls.MIN_HAND_OVERLAP

    def _sprite(self, jamo, size):
        key = (jamo, tuple(size))
        if key not in self._sprites:
            column, row = ATLAS_INDEX[jamo]
            aw, ah = self.atlas.size
            rect = (round(column * aw / 7), round(row * ah / 5),
                    round((column + 1) * aw / 7), round((row + 1) * ah / 5))
            hand = self.atlas.crop(rect)
            # Nearly transparent export noise must not determine sprite size.
            # This only measures visible bounds; the asset and edge alpha stay
            # untouched, so fine antialiased outlines are preserved.
            bounds = hand.getchannel("A").point(lambda alpha: 255 if alpha >= 8 else 0).getbbox()
            if bounds is None:
                raise ValueError(f"손 그림이 비어 있습니다: {jamo}")
            hand = hand.crop(bounds)
            scale = min(size[0] / hand.width, size[1] / hand.height)
            hand = hand.resize((max(1, round(hand.width * scale)),
                                max(1, round(hand.height * scale))), Image.Resampling.LANCZOS)
            sprite = Image.new("RGBA", size, (0, 0, 0, 0))
            hand.putalpha(hand.getchannel("A").point(lambda alpha: round(alpha * self.HAND_OPACITY)))
            sprite.paste(hand, ((size[0] - hand.width) // 2, (size[1] - hand.height) // 2))
            self._sprites[key] = sprite
        return self._sprites[key]

    def _paste_hand(self, canvas, jamo, xy, size):
        sprite = self._sprite(jamo, size)
        canvas.paste(sprite, xy, sprite)

    @staticmethod
    def _dashed_rect(draw, box, color="#C6E8DE", dash=9, gap=7, width=2):
        x1, y1, x2, y2 = (round(value) for value in box)
        for x in range(x1, x2, dash + gap):
            draw.line((x, y1, min(x + dash, x2), y1), fill=color, width=width)
            draw.line((x, y2, min(x + dash, x2), y2), fill=color, width=width)
        for y in range(y1, y2, dash + gap):
            draw.line((x1, y, x1, min(y + dash, y2)), fill=color, width=width)
            draw.line((x2, y, x2, min(y + dash, y2)), fill=color, width=width)

    def _camera(self, canvas, draw, frame):
        draw.rounded_rectangle(self.ARENA, radius=20, fill="#263D46")
        left, top, width, height, _ = self.camera_rect(frame.shape)
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        canvas.paste(image.resize((width, height), Image.Resampling.BILINEAR), (left, top))

    def _header(self, draw, game, now):
        self._text(draw, (30, 19), f"손끝 문장 놀이  /  ROUND {game.round_number:02d} · 05", 17, self.TEAL)
        # User-requested 23 pt phrase: 23 * 96 / 72 -> 31 px.
        self._text(draw, (28, 53), game.phrase, 31)
        self._text(draw, (30, 103), "점선 안에 손을 편하게 두고, 같은 손 모양을 잠시 유지해요", 16, self.MUTED)
        remaining = max(0, game.remaining(now))
        timer_color = self.CORAL if remaining <= 5 else self.TEAL
        draw.rounded_rectangle((883, 23, 1074, 117), radius=21, fill="white")
        self._text(draw, (979, 41), "남은 시간", 15, self.MUTED, anchor="mt")
        self._text(draw, (979, 82), f"{remaining:04.1f} 초", 30, timer_color, anchor="mm")

    def _target(self, canvas, draw, frame, detections, game):
        token = game.current_token
        if token is None:
            return
        x1, y1, x2, y2 = self.target_box(frame.shape, game)
        self._dashed_rect(draw, self.tolerance_box(frame.shape, game))
        draw.rounded_rectangle((x1 - 4, y1 - 55, x2 + 4, y1 - 6), radius=15, fill="#FFF9E8")
        self._center(draw, (x1, y1 - 55, x2, y1 - 6), token.jamo, 39, "#000000")
        self._paste_hand(canvas, token.jamo, (x1 + 5, y1 + 5), (x2 - x1 - 10, y2 - y1 - 10))
        draw.rectangle((x1 - 2, y1 - 2, x2 + 2, y2 + 2), outline="black", width=2)
        for detection in detections:
            bx = self.display_box(detection.box, frame.shape)
            inside = self.hand_inside_target(detection.box, frame.shape, game)
            match = inside and detection.class_id == token.class_id and detection.score >= .60
            color = "#58E3B5" if match else "#FFD578"
            draw.rectangle(tuple(round(v) for v in bx), outline=color, width=3)

    def _footer(self, canvas, draw, frame, detections, game):
        draw.rounded_rectangle((24, 599, 1076, 810), radius=22, fill="white")
        # A second live view helps participants see the full hand at a glance.
        mini = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        mini.thumbnail((239, 151), Image.Resampling.BILINEAR)
        mx, my = 38 + (239 - mini.width) // 2, 642 + (151 - mini.height) // 2
        canvas.paste(mini, (mx, my))
        self._text(draw, (40, 611), "내 손 · 실시간", 17, self.TEAL)
        raw_h, raw_w = frame.shape[:2]
        sx, sy = mini.width / raw_w, mini.height / raw_h
        target = self.tolerance_box(frame.shape, game)
        left, top, _, _, scale = self.camera_rect(frame.shape)
        guide = (mx + (target[0] - left) / scale * sx, my + (target[1] - top) / scale * sy,
                 mx + (target[2] - left) / scale * sx, my + (target[3] - top) / scale * sy)
        draw.rectangle(guide, outline="#FFD578", width=2)
        for detection in detections:
            x1, y1, x2, y2 = detection.box
            draw.rectangle((mx + x1 * sx, my + y1 * sy, mx + x2 * sx, my + y2 * sy),
                           outline="#58E3B5", width=2)
        accepted_count = len(game.judgments)
        self._text(draw, (301, 613), f"자모 진행  {accepted_count} / {len(game.tokens)}", 20)
        for index, token in enumerate(game.tokens):
            column, row = index % 20, index // 20
            x, y = 302 + column * 37, 654 + row * 42
            completed = index < accepted_count
            current = index == game.token_index and not completed and game.state == "playing"
            color = "#D9F2E9" if completed else ("#FFE2CC" if current else "#F0F2EF")
            draw.rounded_rectangle((x, y, x + 30, y + 33), radius=8, fill=color)
            self._center(draw, (x, y, x + 30, y + 33), token.jamo, 23,
                         self.TEAL if completed else self.INK)
        self._text(draw, (302, 756), "정답 자모 · 넉넉한 점선 범위 · 모델 신뢰도 60% 이상", 16, self.MUTED)
        self._text(draw, (302, 781), "E 처음으로  ·  G 인식 화면으로  ·  Q 종료", 15, self.MUTED)

    @staticmethod
    def _star(draw, cx, cy, radius, color):
        points = []
        for index in range(10):
            angle = -math.pi / 2 + index * math.pi / 5
            r = radius if index % 2 == 0 else radius * .43
            points.append((cx + math.cos(angle) * r, cy + math.sin(angle) * r))
        draw.polygon(points, fill=color)

    def _feedback(self, draw, game, now):
        age = max(0, now - game.feedback_started_at)
        bob = math.sin(min(age * 10, math.pi)) * 7
        center_y = 346 - bob
        grade = game.feedback_text
        excellent = grade == "Excellent"
        fill = "#FFF2B3" if excellent else "#DCF5EB" if grade == "Great" else "#FFE3DA"
        draw.rounded_rectangle((335, center_y - 62, 765, center_y + 64), radius=36,
                               fill=fill, outline="white", width=5)
        self._text(draw, (550, center_y - 13), grade + "!", 43, self.TEAL, anchor="mm")
        self._text(draw, (550, center_y + 36), f"모델 신뢰도 {game.feedback_confidence:.0%} · 잘했어요!", 20,
                   self.INK, anchor="mm")
        # Only Excellent ever emits star particles. Other grades bounce softly.
        if excellent:
            expansion = min(age / .6, 1)
            for index in range(12):
                angle = index * math.tau / 12 + .1
                cx = 550 + math.cos(angle) * (110 + 130 * expansion)
                cy = center_y + math.sin(angle) * (53 + 58 * expansion)
                self._star(draw, cx, cy, 8 + 5 * (1 - expansion),
                           "#FFD15A" if index % 2 else "#F49E82")
        else:
            for dx, dy, radius in [(-239, -25, 8), (240, 22, 11), (-217, 53, 5)]:
                draw.ellipse((550 + dx - radius, center_y + dy - radius,
                              550 + dx + radius, center_y + dy + radius), fill=fill)

    def _round_end(self, draw, game):
        success = bool(game.history and game.history[-1].success)
        draw.rounded_rectangle((189, 247, 911, 483), radius=32, fill="#FFF9EC", outline="white", width=5)
        self._text(draw, (550, 300), "문장 완성!" if success else "아깝다! 다시 도전해 봐요", 33,
                   self.TEAL if success else self.CORAL, anchor="mm")
        self._text(draw, (550, 354), game.message, 22, anchor="mm")
        self._text(draw, (550, 418), "잠시 후 다음 판으로 넘어가요" if game.round_number < 5 else "다섯 판의 기록을 모으고 있어요", 18,
                   self.MUTED, anchor="mm")

    def _lobby_icon(self, canvas, draw, name, x, y):
        """Small vector-style icons drawn with Pillow, without emoji fonts."""
        outline = "#4F6F78"
        if name == "cards":
            draw.polygon([(x + 1, y + 9), (x + 24, y + 1), (x + 38, y + 41), (x + 15, y + 49)],
                         fill="#91C1BE", outline=outline, width=2)
            draw.polygon([(x + 17, y + 2), (x + 44, y + 6), (x + 38, y + 48), (x + 11, y + 44)],
                         fill="#E7A39D", outline="white", width=3)
            draw.polygon([(x + 31, y + 7), (x + 56, y + 17), (x + 41, y + 56), (x + 16, y + 46)],
                         fill="#669CAA", outline="white", width=3)
            self._text(draw, (x + 36, y + 32), "ㄱ", 23, "white", anchor="mm")
        elif name == "camera":
            draw.rounded_rectangle((x + 2, y, x + 47, y + 50), radius=9, fill="#E7EFEC")
            self._paste_hand(canvas, "ㄱ", (x + 7, y + 3), (33, 36))
            draw.rounded_rectangle((x + 31, y + 31, x + 59, y + 53), radius=4,
                                   fill="#4B646D", outline="#253D45", width=2)
            draw.rectangle((x + 35, y + 27, x + 45, y + 32), fill="#4B646D")
            draw.ellipse((x + 39, y + 35, x + 53, y + 49), fill="#BBD3D2", outline="#273C45", width=3)
        elif name == "clock":
            draw.rounded_rectangle((x + 23, y - 1, x + 37, y + 6), radius=2, fill=outline)
            draw.line((x + 30, y + 5, x + 30, y + 10), fill=outline, width=4)
            draw.line((x + 47, y + 8, x + 51, y + 13), fill=outline, width=5)
            draw.ellipse((x + 7, y + 8, x + 54, y + 55), fill="#F5F9F6", outline=outline, width=4)
            draw.arc((x + 12, y + 13, x + 49, y + 50), 278, 48, fill="#8CC6BE", width=5)
            draw.line((x + 30, y + 19, x + 30, y + 32, x + 40, y + 38), fill=outline, width=3)
            draw.ellipse((x + 27, y + 29, x + 33, y + 35), fill=outline)
        elif name == "medal":
            draw.polygon([(x + 16, y + 33), (x + 8, y + 60), (x + 21, y + 55),
                          (x + 30, y + 62), (x + 36, y + 35)], fill="#669DA9")
            draw.polygon([(x + 32, y + 34), (x + 40, y + 59), (x + 47, y + 53),
                          (x + 58, y + 57), (x + 46, y + 30)], fill="#457D90")
            draw.regular_polygon((x + 32, y + 25, 26), 12, rotation=15,
                                 fill="#EFC96B", outline="#CAA34D", width=2)
            draw.ellipse((x + 14, y + 7, x + 50, y + 43), fill="#F8D983", outline="#C6A249", width=2)
            draw.line((x + 22, y + 24, x + 29, y + 31, x + 41, y + 17),
                      fill="#B99139", width=3)

    def _lobby(self, canvas, draw, frame):
        self._text(draw, (30, 44), "FINGER SPELLING / CAMERA PLAY", 17, "#629791")
        self._text(draw, (29, 92), "수어 매칭 챌린지", 47, "#3A8E8B")
        self._text(draw, (31, 159), "수어 게임 시작 가이드", 28, "#707771")

        draw.rounded_rectangle((28, 230, 614, 670), radius=31, fill="#FFFFFF")
        self._text(draw, (60, 257), "게임 설명", 25, "#55615C")
        rows = [("cards", "무작위 문장 생성", 317),
                ("camera", "손 모양 인식", 398),
                ("clock", "제한 시간 내 따라 하기", 480),
                ("medal", "정확도 점수 획득", 562)]
        for icon, title, y in rows:
            draw.ellipse((44, y + 8, 49, y + 13), fill="#354743")
            self._lobby_icon(canvas, draw, icon, 60, y - 1)
            self._text(draw, (132, y - 1), title, 24, "#55615C")
        draw.rounded_rectangle((132, 356, 368, 371), radius=7, fill="#D4D8D4")
        draw.rounded_rectangle((132, 356, 284, 371), radius=7, fill="#459F98")
        self._text(draw, (383, 351), "5 문장", 18, "#8B928C")
        self._text(draw, (133, 437), "손 그림을 따라 편하게 맞춰요", 16, self.MUTED)
        self._text(draw, (133, 519), "한 글자당 10초", 16, self.MUTED)
        draw.rounded_rectangle((132, 601, 368, 616), radius=7, fill="#D4D8D4")
        draw.rounded_rectangle((132, 601, 276, 616), radius=7, fill="#459F98")
        self._text(draw, (133, 637), "점수는 모델 신뢰도를 기준으로 표시해요", 14, self.MUTED)

        draw.rounded_rectangle((650, 230, 1072, 670), radius=31, fill="#DEEBE2")
        self._text(draw, (672, 258), "문장 구성", 25, "#55615C")
        for jamo, x in [("ㄱ", 700), ("ㅏ", 906)]:
            self._paste_hand(canvas, jamo, (x, 320), (125, 124))
            self._text(draw, (x + 62, 483), jamo, 41, "#000000", anchor="mm")
        self._text(draw, (861, 545), "가", 36, "#000000", anchor="mm")
        self._text(draw, (861, 630), "준비됐다면 시작해요", 23, "#637E76", anchor="mm")

        # Decorative four-point sparkle mirrors the supplied start-screen guide.
        draw.polygon([(986, 710), (994, 728), (1012, 736), (994, 744),
                      (986, 762), (978, 744), (960, 736), (978, 728)], fill="#FFFCF6")
        draw.rounded_rectangle((252, 718, 856, 797), radius=25, fill="#3A9996")
        self._center(draw, (252, 718, 856, 797), "SPACE  게임 시작", 31, "#EDFAF5")
        self._text(draw, (550, 827), "G 인식 화면으로  ·  Q 종료", 16, self.MUTED, anchor="mm")

    def results_image(self, game):
        """Return an RGB graph image suitable for saving directly as PNG."""
        canvas, draw = self._base()
        self._text(draw, (33, 24), "다섯 판의 손끝 기록", 33)
        accepted = sum(j.status == "accepted" for r in game.history for j in r.judgments)
        success = sum(r.success for r in game.history)
        self._text(draw, (35, 76), f"문장 완성 {success} / 5  ·  통과한 자모 {accepted}개", 20, self.TEAL)
        self._text(draw, (35, 108), "막대 = 각 자모 판정 시 모델 신뢰도 (%)   |   회색 칸 = 미완료 (점수 없음)", 16, self.MUTED)
        colors = {"Good": "#77BFC0", "Great": "#52AC94", "Excellent": "#E7AD4F"}
        for index, result in enumerate(game.history):
            top = 148 + index * 119
            draw.rounded_rectangle((25, top, 1075, top + 109), radius=17, fill="white")
            self._text(draw, (40, top + 11), f"{result.round_number:02d}  {result.phrase}", 22)
            self._text(draw, (42, top + 48), "완성!" if result.success else "시간 종료", 16,
                       self.TEAL if result.success else self.CORAL)
            mean = "평균 —" if result.mean_confidence is None else f"평균 {result.mean_confidence:.0%}"
            self._text(draw, (42, top + 76), f"{mean} · 진행 {result.completion_percent:.0f}%", 14, self.MUTED)
            chart_left, chart_right = 337, 1053
            count = len(result.judgments)
            if not count:
                continue
            step = (chart_right - chart_left) / count
            bar_width = min(27, max(6, step - 5))
            ybase, scale_height = top + 76, 55
            for value in (60, 100):
                yy = ybase - scale_height * value / 100
                draw.line((chart_left, yy, chart_right, yy), fill="#E8EDE9", width=1)
                self._text(draw, (chart_left - 9, yy), str(value), 11, self.MUTED, anchor="rm")
            for j, judgment in enumerate(result.judgments):
                cx = chart_left + (j + .5) * step
                x1, x2 = cx - bar_width / 2, cx + bar_width / 2
                confidence = judgment.confidence
                if judgment.status == "accepted" and confidence is not None:
                    yy = ybase - max(0, min(1, confidence)) * scale_height
                    draw.rounded_rectangle((x1, yy, x2, ybase), radius=3,
                                           fill=colors.get(judgment.grade, self.TEAL))
                    if count <= 22:
                        self._text(draw, (cx, yy - 8), f"{confidence * 100:.0f}", 10, self.MUTED, anchor="mm")
                else:
                    draw.rounded_rectangle((x1, ybase - 12, x2, ybase), radius=3, fill="#E8EBE6")
                    self._text(draw, (cx, ybase - 21), "—", 10, self.MUTED, anchor="mm")
                self._text(draw, (cx, top + 92), judgment.jamo, 16 if count <= 25 else 13,
                           self.INK if confidence is not None else self.MUTED, anchor="mm")
        self._text(draw, (34, 757), "신뢰도 평균은 통과한 자모만 계산합니다. 미완료 자모는 0점으로 바꾸지 않습니다.", 16, self.MUTED)
        draw.rounded_rectangle((277, 789, 823, 832), radius=16, fill=self.TEAL)
        self._center(draw, (277, 789, 823, 832), "E  처음으로    ·    G  인식 화면", 21, "white")
        return canvas

    def draw(self, frame, detections, game, now):
        if game.state == "results":
            canvas = self.results_image(game)
        else:
            canvas, draw = self._base()
            if game.state == "lobby":
                self._lobby(canvas, draw, frame)
            else:
                self._header(draw, game, now)
                self._camera(canvas, draw, frame)
                self._target(canvas, draw, frame, detections, game)
                self._footer(canvas, draw, frame, detections, game)
                if game.state == "feedback":
                    self._feedback(draw, game, now)
                elif game.state == "round_end":
                    self._round_end(draw, game)
        return cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)
