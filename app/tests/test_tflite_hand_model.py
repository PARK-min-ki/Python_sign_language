"""실제 카메라/모델 없이 전처리, YOLO 복원, 양자화 계약을 검증한다."""

import tempfile
import hashlib
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from tflite_hand_model import (
    TensorCodec, TFLiteHandModel, decode_yolo_output, letterbox,
)


def tensor_info(shape, dtype=np.float32, index=0, scale=0, zero=0):
    return {
        "shape": np.array(shape), "shape_signature": np.array(shape),
        "dtype": dtype, "index": index,
        "quantization_parameters": {
            "scales": np.array([scale]) if scale else np.array([]),
            "zero_points": np.array([zero]) if scale else np.array([]),
        },
    }


def prediction(class_id=0, score=0.9, box=(0.5, 0.5, 0.5, 0.5)):
    row = np.zeros(35, dtype=np.float32)
    row[:4] = box
    row[4 + class_id] = score
    return row


class FakeInterpreter:
    input_info = tensor_info((1, 3, 320, 320))
    output = np.stack([prediction()])[None]
    output_info = tensor_info(output.shape, index=1)

    def __init__(self, **kwargs):
        self.input = None

    def allocate_tensors(self):
        pass

    def get_input_details(self):
        return [self.input_info]

    def get_output_details(self):
        return [self.output_info]

    def set_tensor(self, index, value):
        self.input = value

    def invoke(self):
        pass

    def get_tensor(self, index):
        return self.output


class DecodeTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((240, 640, 3), dtype=np.uint8)
        _, self.transform = letterbox(self.frame, 320, 320)

    def test_axes_and_inverse_letterbox(self):
        # 원본 영상 (160, 40)-(480, 200) -> 입력 (80, 120)-(240, 200).
        rows = np.stack([prediction(30, box=(0.5, 0.5, 0.5, 0.25))])[None]
        for output in (rows, rows.transpose(0, 2, 1)):
            result = decode_yolo_output(output, self.transform)
            self.assertEqual(len(result), 1)
            self.assertEqual(result[0].class_id, 30)
            self.assertEqual(result[0].box, (160, 40, 480, 200))

    def test_class_agnostic_nms_and_score_filter(self):
        rows = np.stack([
            prediction(0, 0.9), prediction(14, 0.8),
            prediction(30, 0.2, (0.1, 0.5, 0.1, 0.1)),
        ])[None]
        result = decode_yolo_output(rows, self.transform)
        self.assertEqual([item.class_id for item in result], [0])

    def test_exact_sixty_percent_qualifies_for_game(self):
        rows = prediction(15, score=0.6)[None, None]
        result = decode_yolo_output(rows, self.transform, confidence=0.6)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].class_id, 15)

    def test_pixel_coordinates(self):
        rows = np.stack([prediction(3, box=(160, 160, 160, 80))])[None]
        result = decode_yolo_output(rows, self.transform, box_units="pixels")
        self.assertEqual(result[0].box, (160, 40, 480, 200))

    def test_padding_only_and_degenerate_boxes_discarded(self):
        rows = np.stack([
            prediction(box=(0.5, 0.05, 0.2, 0.02)),
            prediction(box=(0.5, 0.5, -0.2, 0.2)),
            prediction(box=(0.5, 0.5, 0, 0)),
        ])[None]
        self.assertEqual(decode_yolo_output(rows, self.transform), [])

    def test_out_of_frame_box_clipped(self):
        output = prediction(box=(0.5, 0.5, 2, 2))[None, None]
        self.assertEqual(decode_yolo_output(output, self.transform)[0].box, (0, 0, 639, 239))

    def test_invalid_output_rejected(self):
        for shape in ((1, 36, 20), (1, 7, 20), (1, 20, 6), (1, 31), (1, 35, 35)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                decode_yolo_output(np.zeros(shape), self.transform)
        for bad_score in (float("nan"), float("inf"), 2.0, -1.0):
            with self.subTest(score=bad_score), self.assertRaises(ValueError):
                decode_yolo_output(prediction(score=bad_score)[None, None], self.transform)

    def test_odd_padding_and_small_frame(self):
        padded, transform = letterbox(np.zeros((101, 200, 3), np.uint8), 320, 320)
        self.assertEqual(padded.shape, (320, 320, 3))
        self.assertEqual(transform.pad_y, 79)
        self.assertAlmostEqual(transform.scale_y, 162 / 101)
        self.assertEqual(letterbox(np.zeros((1, 1, 3), np.uint8), 320, 320)[0].shape, (320, 320, 3))

    def test_bad_frames(self):
        for frame in (None, np.zeros((0, 4, 3), np.uint8), np.zeros((4, 4)),
                      np.zeros((4, 4, 4), np.uint8), np.zeros((4, 4, 3), np.float32)):
            with self.assertRaises(ValueError):
                letterbox(frame, 320, 320)


class QuantizationTests(unittest.TestCase):
    def test_int8_affine_roundtrip(self):
        codec = TensorCodec(tensor_info((1,), np.int8, scale=1 / 255, zero=-128), "입력")
        encoded = codec.encode(np.array([0, 0.5, 1]))
        np.testing.assert_array_equal(encoded, np.array([-128, -1, 127], dtype=np.int8))
        np.testing.assert_allclose(codec.decode(encoded), [0, 0.5, 1], atol=1 / 255)

    def test_uint8_clips_before_conversion(self):
        codec = TensorCodec(tensor_info((1,), np.uint8, scale=0.5, zero=20), "입력")
        np.testing.assert_array_equal(codec.encode([-50, 0, 1, 500]), [0, 20, 22, 255])

    def test_output_dequantization(self):
        codec = TensorCodec(tensor_info((1,), np.uint8, scale=1 / 255, zero=0), "출력")
        output = codec.decode(codec.encode(prediction(29)[None, None]))
        _, transform = letterbox(np.zeros((320, 320, 3), np.uint8), 320, 320)
        result = decode_yolo_output(output, transform)
        self.assertEqual(result[0].class_id, 29)
        self.assertAlmostEqual(result[0].score, 0.9, delta=1 / 255)

    def test_invalid_quantization(self):
        for scale, zero in ((0, 0), (-1, 0), (float("nan"), 0), (1, 256), (1, 0.5)):
            with self.subTest(scale=scale, zero=zero), self.assertRaises(ValueError):
                TensorCodec(tensor_info((1,), np.uint8, scale=scale, zero=zero), "입력")
        detail = tensor_info((1,), np.int8, scale=1)
        detail["quantization_parameters"] = {"scales": [1, 1], "zero_points": [0, 0]}
        with self.assertRaises(ValueError):
            TensorCodec(detail, "입력")
        with self.assertRaises(ValueError):
            TensorCodec(tensor_info((1,), np.float16), "입력")


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.model_path = Path(self.temp.name) / "fake.tflite"
        self.model_path.write_bytes(b"synthetic model; interpreter mocked")

    def load_fake(self, fake=FakeInterpreter, **kwargs):
        with patch("tflite_hand_model._get_interpreter_class", return_value=(fake, "fake")):
            return TFLiteHandModel(self.model_path, **kwargs)

    def test_nchw_rgb_and_normalization(self):
        model = self.load_fake()
        frame = np.full((320, 320, 3), (0, 128, 255), np.uint8)
        result = model.detect(frame)
        self.assertEqual(result[0].class_id, 0)
        self.assertEqual(model.interpreter.input.shape, (1, 3, 320, 320))
        np.testing.assert_allclose(model.interpreter.input[0, :, 0, 0], [1, 128 / 255, 0])
        self.assertEqual(model.describe()["classes"], 31)

    def test_nhwc_quantized_input(self):
        class Uint8Interpreter(FakeInterpreter):
            input_info = tensor_info((1, 320, 320, 3), np.uint8, scale=1 / 255)
        model = self.load_fake(Uint8Interpreter)
        model.detect(np.full((320, 320, 3), (0, 128, 255), np.uint8))
        self.assertEqual(model.interpreter.input.shape, (1, 320, 320, 3))
        np.testing.assert_array_equal(model.interpreter.input[0, 0, 0], [255, 128, 0])

    def test_explicit_normalization(self):
        for normalization, expected in (("raw", [255, 128, 0]),
                                         ("minus-one-one", [1, 128 / 127.5 - 1, -1])):
            model = self.load_fake(normalization=normalization)
            model.detect(np.full((320, 320, 3), (0, 128, 255), np.uint8))
            np.testing.assert_allclose(model.interpreter.input[0, :, 0, 0], expected, atol=1e-7)

    def test_missing_model_precedes_runtime_import(self):
        with self.assertRaises(FileNotFoundError):
            TFLiteHandModel(Path(self.temp.name) / "missing.tflite")
        self.model_path.write_bytes(b"")
        with self.assertRaises(ValueError):
            self.load_fake()

    def test_incompatible_model_metadata(self):
        for shape in ((1, 4, 320, 320), (2, 3, 320, 320), (1, 3, 320, 3)):
            class BadInput(FakeInterpreter):
                input_info = tensor_info(shape)
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                self.load_fake(BadInput)
        class ObjectnessModel(FakeInterpreter):
            output_info = tensor_info((1, 36, 2100), index=1)
        with self.assertRaises(ValueError):
            self.load_fake(ObjectnessModel)
        class DynamicModel(FakeInterpreter):
            input_info = tensor_info((1, 3, 320, 320))
            input_info["shape_signature"] = np.array([1, 3, -1, -1])
        with self.assertRaises(ValueError):
            self.load_fake(DynamicModel)
        class MultiOutput(FakeInterpreter):
            def get_output_details(self):
                return [self.output_info, self.output_info]
        with self.assertRaises(ValueError):
            self.load_fake(MultiOutput)

    def test_three_class_error_identifies_actual_file(self):
        class ThreeClass(FakeInterpreter):
            output_info = tensor_info((1, 7, 2100), index=1)
        with self.assertRaises(ValueError) as caught:
            self.load_fake(ThreeClass)
        message = str(caught.exception)
        self.assertIn("클래스 3개", message)
        self.assertIn(self.model_path.name, message)
        self.assertIn(hashlib.sha256(self.model_path.read_bytes()).hexdigest(), message)

    def test_inspection_reports_unsupported_output_without_inference(self):
        class ThreeClass(FakeInterpreter):
            output_info = tensor_info((1, 7, 2100), index=1)
        model = self.load_fake(ThreeClass, inspect_only=True)
        self.assertEqual(model.describe()["outputs"][0]["shape"], [1, 7, 2100])
        self.assertTrue(model.describe()["inspection_only"])
        with self.assertRaisesRegex(RuntimeError, "검사 전용"):
            model.detect(np.zeros((320, 320, 3), np.uint8))

    def test_hash_matches_bytes_passed_to_interpreter(self):
        class Capture(FakeInterpreter):
            def __init__(self, **kwargs):
                super().__init__(**kwargs)
                self.loaded_bytes = kwargs["model_content"]
        model = self.load_fake(Capture)
        self.assertEqual(model.interpreter.loaded_bytes, self.model_path.read_bytes())
        self.assertEqual(model.describe()["sha256"],
                         hashlib.sha256(model.interpreter.loaded_bytes).hexdigest())

    def test_game_threshold_override_does_not_change_recognition_setting(self):
        class SixtyPercent(FakeInterpreter):
            output = prediction(15, score=0.6)[None, None]
            output_info = tensor_info(output.shape, index=1)
        model = self.load_fake(SixtyPercent, confidence=0.9)
        frame = np.zeros((320, 320, 3), np.uint8)
        self.assertEqual(model.detect(frame), [])
        self.assertEqual(model.detect(frame, confidence=0.6)[0].class_id, 15)
        self.assertEqual(model.confidence, 0.9)


if __name__ == "__main__":
    unittest.main()
