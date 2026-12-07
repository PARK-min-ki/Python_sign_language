import json
from pathlib import Path

import numpy as np
from PIL import Image

FEATURE_DIM = 147
CONSONANTS = list('ㄱㄴㄷㄹㅁㅂㅅㅇㅈㅊㅋㅌㅍㅎ')
VOWELS = list('ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅛㅜㅠㅡㅣ')
TOKENS = set(CONSONANTS + VOWELS + list('ㄲㄸㅃㅆㅉㅘㅙㅚㅝㅞㅟㅢ'))
OTHER = '__other__'


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')


def parse_label(path):
    lines = [x.split() for x in Path(path).read_text(encoding='utf-8-sig').splitlines() if x.strip()]
    if len(lines) != 1 or len(lines[0]) != 5:
        raise ValueError(f'{path}: 한 이미지에 손 한 개의 YOLO 라벨 5개 값이 필요합니다.')
    values = np.asarray([float(x) for x in lines[0]], dtype=float)
    if not np.isfinite(values).all() or values[0] < 0 or values[0] != int(values[0]):
        raise ValueError(f'{path}: 잘못된 클래스 ID 또는 NaN/Inf')
    cid = int(values[0])
    xc, yc, w, h = values[1:]
    if not (0 < w <= 1 and 0 < h <= 1 and 0 <= xc <= 1 and 0 <= yc <= 1):
        raise ValueError(f'{path}: 정규화 좌표는 0~1 범위여야 합니다.')
    if min(xc-w/2, yc-h/2) < -1e-5 or max(xc+w/2, yc+h/2) > 1+1e-5:
        raise ValueError(f'{path}: 박스가 영상 경계를 벗어납니다.')
    return cid, values[1:].tolist()


def xyxy(box, width, height):
    x, y, w, h = box
    return [(x-w/2)*width, (y-h/2)*height, (x+w/2)*width, (y+h/2)*height]


def normalized_box(box, width, height):
    x1, y1, x2, y2 = box
    return [(x1+x2)/2/width, (y1+y2)/2/height, (x2-x1)/width, (y2-y1)/height]


def crop_rgb(image, box, size=160, margin=0.10):
    """Same RGB, padding and resize implementation at training and inference.

    box is pixel xyxy. Keep camera orientation and aspect ratio; never rotate.
    """
    im = image if isinstance(image, Image.Image) else Image.fromarray(np.asarray(image, dtype=np.uint8))
    im = im.convert('RGB')
    x1, y1, x2, y2 = map(float, box)
    if x2 <= x1 or y2 <= y1 or not np.isfinite(box).all():
        raise ValueError('Empty or nonfinite ROI')
    side = max(x2-x1, y2-y1)*(1+2*margin)
    cx, cy = (x1+x2)/2, (y1+y2)/2
    # PIL supplies black pixels outside the frame. Training and runtime agree.
    region = im.crop((int(np.floor(cx-side/2)), int(np.floor(cy-side/2)),
                      int(np.ceil(cx+side/2)), int(np.ceil(cy+side/2))))
    return np.asarray(region.resize((size, size), Image.Resampling.BILINEAR), dtype=np.uint8)


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2-x1)*max(0, y2-y1)
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1])-inter
    return inter/max(union, 1e-8)


def landmark_features(image_points, world_points, handedness, width, height):
    p = np.asarray(image_points, dtype=np.float32).reshape(21, 3).copy()
    p *= np.array([width, height, width], dtype=np.float32)
    p -= p[0].copy()
    scale = max(float(np.linalg.norm(p[9])), 1e-6)
    p /= scale
    q = np.asarray(world_points, dtype=np.float32).reshape(21, 3).copy()
    q -= q[0].copy()
    q /= max(float(np.linalg.norm(q[9])), 1e-6)
    angles = []
    for finger in ([0,1,2,3,4], [0,5,6,7,8], [0,9,10,11,12], [0,13,14,15,16], [0,17,18,19,20]):
        for a,b,c in zip(finger, finger[1:], finger[2:]):
            u, v = q[a]-q[b], q[c]-q[b]
            angles.append(float(np.dot(u,v)/max(np.linalg.norm(u)*np.linalg.norm(v), 1e-6)))
    normal = np.cross(q[5], q[17])
    normal /= max(float(np.linalg.norm(normal)), 1e-6)
    # Do NOT rotate to a canonical palm frame: direction distinguishes letters.
    result = np.concatenate([p.ravel(), q.ravel(), angles, normal,
                             [float(handedness == 'Left'), float(handedness == 'Right'), 1.0]])
    if not np.isfinite(result).all() or result.size != FEATURE_DIM:
        raise ValueError('Invalid hand features')
    return result.astype(np.float32)
