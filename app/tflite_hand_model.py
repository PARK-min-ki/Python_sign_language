"""31개 지문자 클래스를 위한 YOLO TFLite 추론.

지원 계약: RGB, batch=1, 고정 NCHW/NHWC 입력, 단일 출력
(1, 35, N) 또는 (1, N, 35). 각 행은 [cx, cy, w, h, 31개 확률]이다.
SSD, 분류 전용, objectness 포함, 내장 NMS 모델에는 별도 어댑터가 필요하다.
모델 파일 확장자만으로 전처리/출력 의미를 알 수 없으므로 학습 담당자에게
이 계약과 클래스 순서를 반드시 확인해야 한다.
"""

from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
import hashlib
import json

import cv2
import numpy as np


NUM_CLASSES = 31
CHANNELS = 4 + NUM_CLASSES


@dataclass(frozen=True)
class Detection:
    class_id: int
    score: float
    box: tuple[int, int, int, int]  # 원본 영상의 x1, y1, x2, y2


@dataclass(frozen=True)
class LetterboxTransform:
    scale_x: float
    scale_y: float
    pad_x: int
    pad_y: int
    source_width: int
    source_height: int
    input_width: int
    input_height: int


def letterbox(frame, input_height, input_width):
    """비율을 유지해 resize/pad하고 실제 반올림된 크기의 역변환을 반환한다."""
    if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8
            or frame.ndim != 3 or frame.shape[2] != 3
            or min(frame.shape[:2]) <= 0):
        raise ValueError("카메라 프레임은 비어 있지 않은 uint8 BGR(H, W, 3) 영상이어야 합니다.")
    if min(input_height, input_width) <= 0:
        raise ValueError("모델 입력 너비와 높이는 양수여야 합니다.")
    height, width = frame.shape[:2]
    ratio = min(input_width / width, input_height / height)
    resized_width = min(input_width, max(1, round(width * ratio)))
    resized_height = min(input_height, max(1, round(height * ratio)))
    resized = cv2.resize(frame, (resized_width, resized_height))
    total_x, total_y = input_width - resized_width, input_height - resized_height
    pad_x, pad_y = total_x // 2, total_y // 2
    padded = cv2.copyMakeBorder(
        resized, pad_y, total_y - pad_y, pad_x, total_x - pad_x,
        cv2.BORDER_CONSTANT, value=(114, 114, 114),
    )
    transform = LetterboxTransform(
        resized_width / width, resized_height / height, pad_x, pad_y,
        width, height, input_width, input_height,
    )
    return padded, transform


class TensorCodec:
    """실수 전처리와 양자화를 구분한다: q=round(real/scale+zero_point)."""

    def __init__(self, detail, label):
        self.dtype = np.dtype(detail["dtype"])
        self.scale = None
        self.zero_point = None
        if self.dtype == np.dtype(np.float32):
            return
        if self.dtype not in (np.dtype(np.int8), np.dtype(np.uint8)):
            raise ValueError(f"{label} dtype {self.dtype}: float32/int8/uint8만 지원합니다.")
        params = detail.get("quantization_parameters", {})
        scales = np.asarray(params.get("scales", []), dtype=np.float64).reshape(-1)
        zeros = np.asarray(params.get("zero_points", []), dtype=np.float64).reshape(-1)
        if scales.size == 0 and zeros.size == 0:
            scale, zero = detail.get("quantization", (0, 0))
            scales, zeros = np.asarray([scale]), np.asarray([zero])
        if scales.size != 1 or zeros.size != 1:
            raise ValueError(f"{label}: 입출력 텐서별 단일 scale/zero_point 양자화만 지원합니다.")
        scale, zero = float(scales[0]), float(zeros[0])
        limits = np.iinfo(self.dtype)
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(f"{label}: 양자화 scale은 유한한 양수여야 합니다.")
        if (not np.isfinite(zero) or zero != round(zero)
                or not limits.min <= zero <= limits.max):
            raise ValueError(f"{label}: 잘못된 양자화 zero_point입니다.")
        self.scale, self.zero_point = scale, int(zero)

    def encode(self, values):
        values = np.asarray(values, dtype=np.float32)
        if not np.isfinite(values).all():
            raise ValueError("모델 입력에 NaN/무한대가 있습니다.")
        if self.scale is None:
            return np.ascontiguousarray(values)
        limits = np.iinfo(self.dtype)
        encoded = np.rint(values / self.scale + self.zero_point)
        return np.ascontiguousarray(np.clip(encoded, limits.min, limits.max).astype(self.dtype))

    def decode(self, values):
        values = np.asarray(values)
        if values.dtype != self.dtype:
            raise ValueError(f"출력 dtype이 모델 정보와 다릅니다: {values.dtype} != {self.dtype}")
        result = values.astype(np.float32)
        if self.scale is not None:
            result = (result - self.zero_point) * self.scale
        if not np.isfinite(result).all():
            raise ValueError("모델 출력에 NaN/무한대가 있습니다. 모델 파일/변환 설정을 확인하세요.")
        return result

    def describe(self):
        return {"dtype": str(self.dtype), "scale": self.scale, "zero_point": self.zero_point}


def _output_layout(shape):
    shape = tuple(int(v) for v in shape)
    if len(shape) != 3 or shape[0] != 1 or min(shape) <= 0:
        raise ValueError(f"출력 {shape}: (1, 35, N) 또는 (1, N, 35) YOLO 출력이 필요합니다.")
    if shape[1] == CHANNELS and shape[2] == CHANNELS:
        raise ValueError("출력 (1, 35, 35)는 클래스 축을 구별할 수 없습니다. export 설정을 확인하세요.")
    if shape[1] == CHANNELS:
        return "channels-first"
    if shape[2] == CHANNELS:
        return "channels-last"
    if (shape[1] == 7 and shape[2] > 35) or (shape[2] == 7 and shape[1] > 35):
        raise ValueError(
            f"출력 {shape}: 첨부 예제의 raw YOLO 구조라면 좌표 4개 + 클래스 3개입니다. "
            "현재 프로그램에는 좌표 4개 + 자모 31개 = 35채널 모델이 필요합니다. "
            "실제로 읽은 모델 경로와 SHA256을 확인하세요. 35를 7로 바꾸거나 "
            "클래스 점수를 덧붙여도 학습되지 않은 자모를 인식할 수 없습니다."
        )
    raise ValueError(
        f"출력 {shape}: 4개 XYWH + 31개 클래스 확률 = 35채널이 필요합니다. "
        "클래스 수, objectness, SSD/분류/내장 NMS export 여부를 확인하세요."
    )


def decode_yolo_output(output, transform, confidence=0.6, iou=0.45,
                       box_units="normalized", score_tolerance=1e-4):
    """실수로 역양자화된 YOLO 출력을 원본 영상 좌표로 복원한다."""
    if not 0 <= confidence < 1 or not 0 < iou <= 1:
        raise ValueError("confidence는 0 이상 1 미만, iou는 0 초과 1 이하여야 합니다.")
    if box_units not in ("normalized", "pixels"):
        raise ValueError("box_units는 normalized 또는 pixels여야 합니다.")
    output = np.asarray(output, dtype=np.float32)
    layout = _output_layout(output.shape)
    if not np.isfinite(output).all():
        raise ValueError("모델 출력에 NaN/무한대가 있습니다.")
    rows = output[0].T if layout == "channels-first" else output[0]
    probabilities = rows[:, 4:]
    if (probabilities.min() < -score_tolerance
            or probabilities.max() > 1 + score_tolerance):
        raise ValueError("클래스 출력은 0~1 확률이어야 합니다. logits/objectness 모델은 지원하지 않습니다.")
    probabilities = np.clip(probabilities, 0, 1)
    scores = probabilities.max(axis=1)
    classes = probabilities.argmax(axis=1)
    mask = (scores >= confidence) & (rows[:, 2] > 0) & (rows[:, 3] > 0)
    if not mask.any():
        return []
    xywh = rows[mask, :4].copy()
    scores, classes = scores[mask], classes[mask]
    if box_units == "normalized":
        xywh *= np.asarray([transform.input_width, transform.input_height,
                            transform.input_width, transform.input_height], dtype=np.float32)
    xywh[:, :2] -= xywh[:, 2:] / 2
    # 클래스에 관계없이 같은 손의 겹친 박스를 제거한다.
    # OpenCV NMS는 내부에서 strict >로 비교하므로 60% 경계를 포함시킨다.
    nms_threshold = max(0.0, float(np.nextafter(np.float32(confidence), np.float32(-np.inf))))
    selected = cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), nms_threshold, iou)
    detections = []
    for index in np.asarray(selected, dtype=np.int64).reshape(-1):
        x, y, width, height = xywh[index]
        x1 = round(float(np.clip((x - transform.pad_x) / transform.scale_x,
                                 0, transform.source_width - 1)))
        y1 = round(float(np.clip((y - transform.pad_y) / transform.scale_y,
                                 0, transform.source_height - 1)))
        x2 = round(float(np.clip((x + width - transform.pad_x) / transform.scale_x,
                                 0, transform.source_width - 1)))
        y2 = round(float(np.clip((y + height - transform.pad_y) / transform.scale_y,
                                 0, transform.source_height - 1)))
        if x2 > x1 and y2 > y1:
            detections.append(Detection(int(classes[index]), float(scores[index]), (x1, y1, x2, y2)))
    return sorted(detections, key=lambda detection: detection.score, reverse=True)


def _get_interpreter_class():
    failures = []
    for module_name in ("ai_edge_litert.interpreter", "tflite_runtime.interpreter"):
        try:
            return import_module(module_name).Interpreter, module_name
        except (ImportError, OSError) as exc:
            failures.append(f"{module_name}: {exc}")
    try:
        return import_module("tensorflow").lite.Interpreter, "tensorflow.lite"
    except (ImportError, OSError) as exc:
        failures.append(f"tensorflow: {exc}")
    raise RuntimeError(
        "TFLite 실행기가 없습니다. Raspberry Pi의 OS/Python/CPU에 맞는 ai-edge-litert "
        "또는 tflite-runtime을 설치하세요. 자세한 원인: " + " | ".join(failures)
    )


class TFLiteHandModel:
    def __init__(self, model_path, confidence=0.6, iou=0.45,
                 box_units="normalized", num_threads=2, normalization="zero-one",
                 inspect_only=False):
        self.validated = False
        self.path = Path(model_path).expanduser().resolve()
        if not self.path.is_file():
            raise FileNotFoundError(f"TFLite 모델 파일이 없습니다: {self.path}")
        if self.path.suffix.lower() != ".tflite" or self.path.stat().st_size == 0:
            raise ValueError("비어 있지 않은 .tflite 모델 파일을 지정하세요.")
        if not 0 <= confidence < 1 or not 0 < iou <= 1:
            raise ValueError("confidence는 0 이상 1 미만, iou는 0 초과 1 이하여야 합니다.")
        if box_units not in ("normalized", "pixels"):
            raise ValueError("box_units는 normalized 또는 pixels여야 합니다.")
        if normalization not in ("zero-one", "minus-one-one", "raw"):
            raise ValueError("normalization은 zero-one, minus-one-one, raw 중 하나여야 합니다.")
        if not isinstance(num_threads, int) or isinstance(num_threads, bool) or num_threads < 1:
            raise ValueError("num_threads는 1 이상의 정수여야 합니다.")
        self.confidence, self.iou = confidence, iou
        self.box_units, self.normalization = box_units, normalization
        # 해시를 계산한 바로 그 바이트를 실행기에 전달한다.
        model_bytes = self.path.read_bytes()
        self.sha256 = hashlib.sha256(model_bytes).hexdigest()
        self.file_size = len(model_bytes)
        interpreter_class, self.backend = _get_interpreter_class()
        try:
            self.interpreter = interpreter_class(model_content=model_bytes, num_threads=num_threads)
            self.interpreter.allocate_tensors()
        except Exception as exc:
            raise RuntimeError(f"TFLite 모델을 불러올 수 없습니다: {self.path}\n{exc}") from exc
        inputs, outputs = self.interpreter.get_input_details(), self.interpreter.get_output_details()
        def tensor_summary(detail):
            return {"shape": [int(v) for v in detail["shape"]],
                    "dtype": str(np.dtype(detail["dtype"])),
                    "name": str(detail.get("name", ""))}
        self.raw_info = {
            "model": str(self.path), "sha256": self.sha256,
            "file_size": self.file_size, "backend": self.backend,
            "inputs": [tensor_summary(item) for item in inputs],
            "outputs": [tensor_summary(item) for item in outputs],
        }
        if inspect_only:
            # 진단은 미지원 모델도 출력해야 한다. 카메라/추론은 실행하지 않는다.
            return
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError("단일 RGB 입력/단일 raw YOLO 출력만 지원합니다. SSD/내장 NMS export를 확인하세요.")
        self.input_info, self.output_info = inputs[0], outputs[0]
        for label, detail in (("입력", self.input_info), ("출력", self.output_info)):
            if any(int(v) <= 0 for v in detail.get("shape_signature", detail["shape"])):
                raise ValueError(f"{label}이 동적 크기입니다. 고정 batch=1, 고정 입력 크기로 export하세요.")
        shape = tuple(int(v) for v in self.input_info["shape"])
        if len(shape) != 4 or shape[0] != 1 or min(shape) <= 0:
            raise ValueError(f"입력 {shape}: batch=1인 4차원 RGB 입력이 필요합니다.")
        if shape[1] == 3 and shape[-1] != 3:
            self.layout, self.height, self.width = "NCHW", shape[2], shape[3]
        elif shape[-1] == 3 and shape[1] != 3:
            self.layout, self.height, self.width = "NHWC", shape[1], shape[2]
        else:
            raise ValueError(f"입력 {shape}: RGB 채널 축을 구별할 수 없습니다. NCHW/NHWC 입력을 확인하세요.")
        self.output_shape = tuple(int(v) for v in self.output_info["shape"])
        try:
            _output_layout(self.output_shape)
        except ValueError as exc:
            raise ValueError(
                f"{exc}\n실제로 읽은 모델 정보:\n"
                + json.dumps(self.raw_info, ensure_ascii=False, indent=2)
            ) from exc
        self.input_codec = TensorCodec(self.input_info, "입력")
        self.output_codec = TensorCodec(self.output_info, "출력")
        self.validated = True

    def detect(self, frame, confidence=None):
        if not self.validated:
            raise RuntimeError("검사 전용 모델에서는 추론할 수 없습니다.")
        padded, transform = letterbox(frame, self.height, self.width)
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32)
        if self.normalization == "zero-one":
            rgb /= 255.0
        elif self.normalization == "minus-one-one":
            rgb = rgb / 127.5 - 1.0
        image = rgb.transpose(2, 0, 1)[None] if self.layout == "NCHW" else rgb[None]
        self.interpreter.set_tensor(self.input_info["index"], self.input_codec.encode(image))
        self.interpreter.invoke()
        output = self.interpreter.get_tensor(self.output_info["index"])
        if tuple(output.shape) != self.output_shape:
            raise ValueError("실행 중 출력 크기가 변경되었습니다. 고정 크기로 모델을 export하세요.")
        real_output = self.output_codec.decode(output)
        return decode_yolo_output(
            real_output, transform, self.confidence if confidence is None else confidence,
            self.iou, self.box_units,
            score_tolerance=max(1e-4, self.output_codec.scale or 0),
        )

    def describe(self):
        if not self.validated:
            return {**self.raw_info, "inspection_only": True,
                    "note": "입출력 정보 조회만 수행했습니다. 인식 호환성 검사는 별도입니다."}
        return {
            **self.raw_info,
            "model": str(self.path), "backend": self.backend,
            "input_shape": [int(v) for v in self.input_info["shape"]],
            "input_layout": self.layout, "input": self.input_codec.describe(),
            "output_shape": list(self.output_shape), "output": self.output_codec.describe(),
            "classes": NUM_CLASSES, "normalization": self.normalization,
            "box_units": self.box_units, "confidence": self.confidence, "iou": self.iou,
        }
