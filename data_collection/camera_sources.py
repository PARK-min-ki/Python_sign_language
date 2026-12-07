"""Raspberry Pi CSI 카메라와 USB 웹캠에서 OpenCV용 BGR 프레임을 읽는다."""

from __future__ import annotations

from contextlib import suppress
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray


class CameraSource(Protocol):
    def read(self) -> NDArray[np.uint8]:
        """카메라의 최신 BGR 프레임을 반환한다."""
        ...

    def close(self) -> None:
        """카메라 자원을 해제한다. 여러 번 호출해도 안전하다."""
        ...


class Picamera2Camera:
    """Raspberry Pi OS의 Picamera2/libcamera를 사용하는 CSI 카메라."""

    def __init__(self, camera_index: int, width: int, height: int) -> None:
        try:
            from picamera2 import Picamera2
        except ImportError as exc:
            raise RuntimeError(
                "Picamera2를 불러올 수 없습니다. Raspberry Pi OS에서 "
                "sudo apt install python3-picamera2 를 실행하고, 가상환경은 "
                "--system-site-packages 옵션으로 만드세요. "
                "USB 웹캠은 --backend opencv 를 사용하세요."
            ) from exc

        self._camera = None
        try:
            self._camera = Picamera2(camera_num=camera_index)
            # libcamera의 RGB888은 Python에서 [B, G, R]로 반환된다.
            # OpenCV에 바로 전달해야 하며 RGB/BGR 채널을 다시 뒤집지 않는다.
            # https://datasheets.raspberrypi.com/camera/picamera2-manual.pdf
            configuration = self._camera.create_video_configuration(
                main={"size": (width, height), "format": "RGB888"},
                buffer_count=4,
            )
            self._camera.configure(configuration)
            self._camera.start()
        except Exception as exc:
            with suppress(Exception):
                self.close()
            raise RuntimeError(
                f"CSI 카메라 {camera_index}를 시작할 수 없습니다: {exc}. "
                "케이블 연결과 카메라 번호를 확인하고, 다른 카메라 프로그램을 "
                "종료하세요. rpicam-hello --list-cameras 로 장치를 확인할 수 있습니다."
            ) from exc

    def read(self) -> NDArray[np.uint8]:
        if self._camera is None:
            raise RuntimeError("이미 닫힌 CSI 카메라에서 프레임을 읽을 수 없습니다.")
        try:
            frame = self._camera.capture_array("main")
        except Exception as exc:
            raise RuntimeError(f"CSI 카메라에서 프레임을 읽지 못했습니다: {exc}") from exc
        if frame is None or frame.size == 0 or frame.ndim != 3 or frame.shape[2] != 3:
            raise RuntimeError("CSI 카메라가 올바른 BGR 영상을 반환하지 않았습니다.")
        return frame

    def close(self) -> None:
        camera, self._camera = self._camera, None
        if camera is not None:
            # Picamera2.close()는 실행 중인 카메라를 정지하고 자원도 해제한다.
            camera.close()


class OpenCVCamera:
    """OpenCV VideoCapture를 사용하는 USB 웹캠."""

    def __init__(self, camera_index: int, width: int, height: int) -> None:
        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError(
                "OpenCV를 불러올 수 없습니다. Raspberry Pi OS에서는 "
                "sudo apt install python3-opencv 를 실행하세요."
            ) from exc

        self._capture = None
        try:
            self._capture = cv2.VideoCapture(camera_index)
            if not self._capture.isOpened():
                raise RuntimeError("장치를 열 수 없습니다")
            # 지원하지 않는 크기는 웹캠이 가까운 해상도로 조정할 수 있다.
            self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            self._capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception as exc:
            with suppress(Exception):
                self.close()
            raise RuntimeError(
                f"USB 카메라 {camera_index}를 시작할 수 없습니다: {exc}. "
                "연결 상태와 --camera 값을 확인하고, 다른 카메라 "
                "프로그램을 종료하세요. CSI 카메라는 --backend picamera2 를 사용하세요."
            ) from exc

    def read(self) -> NDArray[np.uint8]:
        if self._capture is None:
            raise RuntimeError("이미 닫힌 USB 카메라에서 프레임을 읽을 수 없습니다.")
        try:
            success, frame = self._capture.read()
        except Exception as exc:
            raise RuntimeError(f"USB 카메라에서 프레임을 읽지 못했습니다: {exc}") from exc
        if not success or frame is None or frame.size == 0:
            raise RuntimeError("USB 카메라에서 프레임을 읽지 못했습니다. 연결을 확인하세요.")
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise RuntimeError("USB 카메라가 올바른 BGR 영상을 반환하지 않았습니다.")
        return frame

    def close(self) -> None:
        capture, self._capture = self._capture, None
        if capture is not None:
            capture.release()


def open_camera(
    backend: str, camera_index: int, width: int, height: int
) -> CameraSource:
    """선택한 카메라를 연다. 모듈 import만으로는 하드웨어를 사용하지 않는다."""
    if camera_index < 0:
        raise ValueError("카메라 번호는 0 이상이어야 합니다.")
    if width <= 0 or height <= 0:
        raise ValueError("영상 너비와 높이는 0보다 커야 합니다.")
    if backend == "picamera2":
        return Picamera2Camera(camera_index, width, height)
    if backend == "opencv":
        return OpenCVCamera(camera_index, width, height)
    raise ValueError(f"지원하지 않는 카메라 backend: {backend!r}")
