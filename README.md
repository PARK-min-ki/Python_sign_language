# 🤟 STT (SignToTalk) — 라즈베리파이 기반 한글 지문자 인식 시스템

> 카메라로 한글 지문자(손가락 자모)를 인식해 **텍스트로 변환**하고, **게임으로 연습**할 수 있는 온디바이스 AI 시스템

| 항목 | 내용 |
|---|---|
| 과정 | 대한상공회의소 AI 시스템반도체 설계 2기 · 5조 프로젝트 |
| 기간 | 2026.09 (발표 2026.09.29) |
| 인원 | 4명 |
| 플랫폼 | Raspberry Pi 5 + USB 카메라 |
| 기술 | Python · YOLO11n · TFLite(LiteRT) · OpenCV · MediaPipe · Pillow · Google Colab |
| 결과 | 31개 자모 인식, 테스트 사진 3,100장 기준 정답률 **95.00% → 99.94%** |

<p align="center">
  <img src="docs/images/game_lobby.png" width="48%" alt="게임 시작 화면">
  <img src="docs/images/game_play.png" width="48%" alt="게임 진행 화면">
</p>

> 🎬 **시연 영상:** [YouTube 링크를 여기에 넣으세요](https://youtube.com/)
> 📄 **발표 자료:** [docs/presentation.pdf](docs/presentation.pdf)

---

## 1. 프로젝트 개요

청각장애인과 소통하는 데 필요한 **한글 지문자**를 혼자서도 배울 수 있도록 만들었습니다.
카메라에 손 모양을 보여주면 자모를 인식하고, 인식한 자모를 한글 문법에 맞게 조합해 글자로 보여줍니다.

| 기능 | 설명 |
|---|---|
| **지문자 인식** | 손 탐지 후 31개 자모 클래스(자음 14개 + 모음 17개) 판정 |
| **텍스트 변환** | 인식한 자모를 순서대로 저장하고 초성·중성·종성 규칙으로 한글 조합, 조합 오류 안내 |
| **학습 게임** | 무작위 문장 5판, 글자당 10초 제한, Good / Great / Excellent 판정과 결과 그래프 |

### 시스템 흐름

```text
[카메라] → [YOLO11n TFLite: 손 검출 + 31개 자모 분류]
        → [StableSignGate: 0.6초·3프레임 유지 시 1회 입력]
        → [hangul_composer: 자모 → 한글 조합 + 오류 검사]
        → [화면 표시 / 게임 판정 / JSON 저장]
```

---

## 2. 나의 역할

4인 팀 프로젝트에서 제가 맡은 부분입니다.

| 역할 | 내용 | 관련 파일 |
|---|---|---|
| **Text 변환 알고리즘 개발** (AI 활용) | 인식한 자모 목록을 초성·중성·종성 규칙에 따라 한글로 조합하고, 잘못된 조합을 검출해 안내하는 모듈 | [`app/hangul_composer.py`](app/hangul_composer.py) |
| **지문자 학습 게임 개발** (AI 활용) | 문장 → 자모 분해, 손 위치·신뢰도·유지 시간 판정, 5판 진행, 결과 그래프 | [`app/sign_game.py`](app/sign_game.py), [`app/sign_game_view.py`](app/sign_game_view.py) |
| **AI 생성 코드의 라벨 오류 발견·수정** | 실제 오인식 이미지를 근거로 원인을 추적해 클래스↔자모 대응 오류를 찾아 수정 | [아래 4-1 참고](#4-1-ai-생성-코드의-라벨-정의-오류-발견-및-수정-) |
| **데이터 수집** | MediaPipe 기반 자동 라벨링 도구로 지문자 이미지와 YOLO 라벨 수집 | [`data_collection/`](data_collection/) |
| **발표 자료 제작** | 결과 보고서 PPT 작성 | [`docs/presentation.pdf`](docs/presentation.pdf) |

> 팀 공동 작업: 모델 학습(Colab), 평가 파이프라인, TFLite 추론 모듈, 라즈베리파이 실기기 테스트

---

## 3. 핵심 기술

### 3-1. 자모 → 한글 Text 변환 알고리즘 ⭐ (담당)

지문자는 자모를 하나씩 입력하기 때문에 **어디까지가 받침이고 어디서부터 다음 글자의 초성인지** 판단해야 합니다.
모음 뒤에 오는 **자음 개수**와 **다음 모음이 있는지**를 보고 음절 경계를 정합니다.

| 입력 자모 | 판단 | 결과 |
|---|---|---|
| `ㄱㅏㄴㅏ` | 사이 자음 1개 → 다음 초성 | **가나** |
| `ㅇㅏㄴㄴㅕㅇ` | 사이 자음 2개 → 앞은 받침, 뒤는 초성 | **안녕** |
| `ㄷㅏㄹㄱㅇㅏ` | 사이 자음 3개 → 앞 2개는 겹받침(ㄺ) | **닭아** |
| `ㄱㅗㅏ` | 모음 ㅗ+ㅏ → 복합 모음 ㅘ | **과** |
| `ㅏㄴ` | 모음으로 시작 | ❌ 오류 안내 |

```python
# app/hangul_composer.py — 유니코드 완성형 음절 생성
def _syllable(initial, medial, final=""):
    return chr(0xAC00 + (_INITIALS.index(initial) * 21 + _MEDIALS.index(medial)) * 28
               + _FINALS.index(final))

# 모음 뒤 자음 개수로 받침/다음 초성을 결정
if i < len(tokens):                 # 뒤에 모음이 더 있으면 마지막 자음은 다음 음절의 초성
    if count == 1:   final_jamo = ""
    elif count == 2: final_jamo = consonants[0]
    else:            final_jamo = COMPOUND_FINALS.get(consonants[:2])   # 겹받침(ㄺ, ㄵ …)
        if final_jamo is None:
            return fail(..., "받침 {}는 가능한 겹받침/쌍받침이 아닙니다.")
```

- 입력할 때마다 **전체 이력을 다시 조합**하므로 삭제(Backspace)나 수정 후에도 상태가 꼬이지 않습니다.
- `final=False`(실시간 미리보기)와 `final=True`(단어 확정)를 구분했습니다. 예를 들어 `ㄱㅏㄱㄴ`은 입력 중에는 오류가 아니고, 뒤에 `ㅏ`가 오면 `각나`가 됩니다.
- 검출하는 오류: 모음으로 시작, 음절 시작의 자음 연속, 합칠 수 없는 모음, 불가능한 겹받침, 자음 4개 이상 연속, 미완성 음절

### 3-2. 지문자 학습 게임 — 정답 판정 알고리즘 ⭐ (담당)

<img src="docs/images/game_play.png" width="520" alt="게임 화면">

문장을 자모 단위로 분해해 **한 번에 자모 하나**를 화면의 임의 위치에 제시합니다. 아래 네 조건을 **모두** 일정 시간 유지해야 정답으로 인정합니다.

| 조건 | 기준 |
|---|---|
| 목표 자모 일치 | 모델이 인식한 클래스 = 목표 자모 |
| 모델 신뢰도 | 60% 이상 (60~70 Good, 70~80 Great, 80 이상 Excellent) |
| 손 위치 | 손 박스 중심이 허용 영역 안에 있고, 박스 면적의 30% 이상이 겹침 |
| 유지 시간 | 0.25초 이상, 최소 2프레임 |

```python
# app/sign_game.py — 조건이 하나라도 어긋나면 유지 기록 초기화
if not valid_class or class_id != self.current_token.class_id or not inside_target or grade is None:
    self._clear_hold()
    return
...
if self._hold_frames < self.config.min_frames or now - self._hold_started_at < self.config.hold_seconds:
    return
score = sum(self._hold_scores) / len(self._hold_scores)   # 유지 구간의 평균 신뢰도로 등급 판정
```

```python
# app/sign_game.py — 완성형 한글을 모델이 학습한 자모 순서로 분해
offset = ord(char) - 0xAC00
onset  = INITIALS[offset // 588]
medial = MEDIALS[(offset % 588) // 28]
final  = FINALS[offset % 28]
# ㅘ=ㅗ+ㅏ, ㄺ=ㄹ+ㄱ처럼 모델에 없는 자모는 학습된 자모 2개로 나눠 제시
```

- 마감 시간 이후에 끝난 추론 결과는 점수로 인정하지 않고, Space를 연타해도 타이머가 초기화되지 않게 막았습니다.
- 5판이 끝나면 자모별 신뢰도 그래프와 완성도를 보여주고 JSON과 PNG로 저장합니다.

### 3-3. StableSignGate — 순간 오인식 방지

실시간 영상에서는 한두 프레임씩 다른 자모로 튀는 일이 많습니다. 같은 클래스가 **0.6초 이상, 3프레임 이상** 유지될 때만 한 번 입력합니다.

```python
# app/sign_language_tflite.py
if class_id != self.candidate:
    self.candidate, self.started_at, self.frames = class_id, now, 1
else:
    self.frames += 1
if (class_id != self.last_emitted and self.frames >= self.min_frames
        and now - self.started_at >= self.hold_seconds):
    self.last_emitted = class_id
    return class_id
```

`안녕`의 `ㄴㄴ`처럼 같은 자모를 연속으로 입력하려면 손을 0.4초 이상 내리거나 R 키를 누르면 됩니다.

### 3-4. MediaPipe 기반 자동 라벨링 (데이터 수집)

MediaPipe Hands의 21개 랜드마크에서 최솟값과 최댓값을 구해 YOLO 형식 박스를 자동으로 만듭니다. 저장 한 번에 `.jpg`와 `.txt`가 함께 생성됩니다.

```python
# data_collection/hand_labeling_cap.py
x_min = max(0.0, min(x_coords) - pad);  x_max = min(1.0, max(x_coords) + pad)
y_min = max(0.0, min(y_coords) - pad);  y_max = min(1.0, max(y_coords) + pad)
box_w, box_h = x_max - x_min, y_max - y_min
yolo_bbox = (x_min + box_w / 2, y_min + box_h / 2, box_w, box_h)   # (cx, cy, w, h)
```

### 3-5. TFLite 온디바이스 추론

- letterbox 전처리, int8/uint8 양자화 텐서의 scale/zero_point 변환, raw YOLO 출력 `(1, 35, 2100)` 디코딩, NMS
- 모델 파일의 입출력 구조와 SHA256을 확인하는 `--inspect-model` 진단 기능 → [`app/tflite_hand_model.py`](app/tflite_hand_model.py)

---

## 4. Trouble Shooting

### 4-1. AI 생성 코드의 라벨 정의 오류 발견 및 수정 ⭐ (담당)

**문제:** 일부 모음이 다른 모음으로 표시되는 오인식이 있었습니다.

**원인 분석:** 모델 정확도만 보지 않고 **실제 오인식 이미지**를 확인해 원인을 추적했습니다.
그 결과, 모델이 아니라 **AI가 작성한 코드의 클래스 번호↔자모 대응표가 잘못 정의**되어 있었습니다.
데이터셋 폴더는 두벌식 키보드 키(`15_o`=ㅐ, `16_i`=ㅑ, `19_p`=ㅔ, `20_u`=ㅕ) 순서로 라벨링되어 있었는데, 코드는 다른 순서를 가정하고 있었습니다.

```diff
# app/hangul_composer.py — LABELS (클래스 14~21)
- "ㅏ", "ㅑ", "ㅐ", "ㅒ", "ㅓ", "ㅕ", "ㅔ", "ㅖ", ...   # 수정 전: 15=ㅑ, 16=ㅐ, 19=ㅕ, 20=ㅔ
+ "ㅏ", "ㅐ", "ㅑ", "ㅒ", "ㅓ", "ㅔ", "ㅕ", "ㅖ", ...   # 수정 후: 15=ㅐ, 16=ㅑ, 19=ㅔ, 20=ㅕ
```

**해결:** 학습 데이터의 실제 클래스 순서에 맞게 대응표를 고쳤습니다. 게임의 손 그림도 클래스 번호가 아니라 **자모 문자**로 찾도록 바꿔서, 번호 순서가 달라도 그림이 바뀌지 않게 했습니다.

**배운 점:** AI가 만든 코드도 **실제 데이터로 검증**해야 합니다. 정확도 숫자만으로는 이런 매핑 오류를 찾을 수 없었습니다.

### 4-2. 모음 오인식 → 데이터 보완으로 정답률 향상

| 단계 | 내용 |
|---|---|
| **문제** | 31개 클래스 × 1,000장(31,000장), 25 에폭으로 학습. mAP 같은 전체 수치만으로는 오인식 원인을 알 수 없음 |
| **분석** | 클래스마다 100장씩 떼어 둔 test 사진 3,100장을 사진 단위로 평가. 오답이 **대부분 모음**에 몰려 있음 (손 모양이 비슷한 수어끼리 혼동) |
| **해결** | 배경이 깔끔하고 손 모양이 정확한 사진을 클래스마다 500장씩 추가 (31,000장 → **46,500장**) |
| **결과** | 정답률 **95.00% (2,945/3,100) → 99.94% (3,098/3,100)** |

<p align="center">
  <img src="docs/images/per_class_accuracy_before.png" width="40%" alt="보완 전 클래스별 정답 수">
  <img src="docs/images/confusion_pairs_before.png" width="55%" alt="보완 전 혼동 조합">
</p>
<p align="center"><sub>보완 전: 클래스별 정답 수(왼쪽, 모음 구간의 빨간 막대가 오답) · 많이 혼동한 정답→예측 조합(오른쪽)</sub></p>

평가 코드는 사진마다 가장 점수가 높은 검출 박스를 고르고, **정답 자모 일치**와 **박스 위치(IoU)**를 함께 확인합니다. → [`evaluation/evaluate_yolo.py`](evaluation/evaluate_yolo.py)

```python
# evaluation/evaluate.py — 1위 점수와 1·2위 점수 차이를 함께 확인
order = np.argsort(scores)[::-1]
score = float(scores[order[0]])
difference = score - float(scores[order[1]])
accepted = score >= threshold and difference >= margin     # threshold=0.80, margin=0.20
```

---

## 5. 성능

최종 배포 모델: YOLO11n, 입력 320×320, 40 에폭, batch 32 ([`training/results_final/args.yaml`](training/results_final/args.yaml))

| 지표 (검증 데이터, 마지막 에폭) | 값 |
|---|---|
| Precision | 0.998 |
| Recall | 0.999 |
| mAP50 | 0.995 |
| mAP50-95 | 0.973 |
| 테스트 사진별 정답률 (데이터 보완 후) | 99.94% (3,098 / 3,100) |

<p align="center">
  <img src="training/results_final/results.png" width="70%" alt="학습 곡선">
</p>

자동 테스트 **93개 통과** (한글 조합·오류, 입력 안정화, 게임 판정 경계, 시간 제한, 양자화·박스 디코딩·NMS, 화면 렌더링)

```bash
cd app
python -m unittest discover -s tests -v
```

---

## 6. 한계와 개선 방향

| 현재 한계 | 개선 방향 |
|---|---|
| 오인식된 자모가 그대로 단어 조합에 반영됨 | 여러 프레임 결과를 종합하고 문맥 기반 수정 후보 제공 |
| 유효 프레임 사이의 간격을 제한하지 않음 | 프레임 간 최대 허용 간격 설정, 장치 성능에 맞춘 확정 조건 |
| 모델 신뢰도 위주의 피드백 | 손 관절 위치·각도를 분석해 손가락별 자세 교정 안내 |
| 데이터 보완 전후 평가 조건이 완전히 같은지 확인되지 않음 | 고정된 test 세트로 재평가, 다른 사람·조명·배경에서 추가 검증 |

---

## 7. AI 도구 사용 내역

이 프로젝트는 **생성형 AI 도구를 적극 활용**해 개발했습니다. AI가 만든 결과물은 직접 실행하고 검증한 뒤 사용했습니다.

| 사용 영역 | AI 활용 방식 | 직접 수행한 부분 |
|---|---|---|
| 한글 조합 알고리즘 | 규칙을 설명하고 코드 초안 생성 | 받침·초성 판단 규칙 정의, 오류 케이스 설계, 테스트로 동작 확인 |
| 학습 게임 | 화면·판정 로직 코드 생성 | 판정 기준(신뢰도 60/70/80%, 위치 30%, 글자당 10초) 결정, 실제 플레이 후 기준 조정 |
| 추론·평가 코드 | TFLite 추론 모듈, 평가 노트북 생성 | 실제 모델·데이터로 실행, **라벨 대응 오류 발견 및 수정** |
| 게임 손 그림 | 이미지 생성 도구로 원본 그림의 배경 제거 | 원본 그림 준비, 결과 검수 ([기록](app/assets/IMAGE_EDIT_NOTES.md)) |

> **느낀 점:** AI가 생성한 코드는 빠르게 동작하는 결과물을 만들어 주지만, 데이터와 맞지 않는 가정이 들어갈 수 있습니다.
> 라벨 순서 오류처럼 **코드를 분석하고 실제 데이터로 검증하는 과정**이 꼭 필요하다는 것을 배웠습니다.

---

## 8. 실행 방법 (Raspberry Pi)

```bash
sudo apt install -y python3-opencv python3-numpy python3-pil python3-venv fonts-nanum
python3 -m venv --system-site-packages .venv && source .venv/bin/activate
pip install ai-edge-litert

cd app
python3 sign_language_tflite.py --model best.tflite --camera 0          # 인식 화면
python3 sign_language_tflite.py --model best.tflite --camera 0 --game   # 게임 바로 시작
python3 sign_language_tflite.py --demo "ㅇㅏㄴㄴㅕㅇ"                     # 카메라 없이 조합만 확인 → 안녕
```

| 화면 | 키 | 동작 |
|---|---|---|
| 인식 | Enter / Space / B / C / R / S | 확정 / 일시정지 / 한 자모 삭제 / 초기화 / 같은 자모 재입력 / 저장 |
| 인식 | G | 게임 화면으로 이동 |
| 게임 | Space / E / G | 5판 시작 / 처음으로 / 인식 화면으로 |
| 공통 | Q / Esc | 종료 |

자세한 사용법: [인식 가이드](docs/RECOGNITION_GUIDE.md) · [게임 가이드](docs/GAME_GUIDE.md)

---

## 9. 폴더 구조

```text
SignToTalk/
├── app/                        # 라즈베리파이 실행 코드 (최종 버전)
│   ├── sign_language_tflite.py #   실행·카메라·StableSignGate·화면·저장
│   ├── hangul_composer.py      #   ⭐ 자모 → 한글 조합 알고리즘
│   ├── sign_game.py            #   ⭐ 게임 진행·판정 로직
│   ├── sign_game_view.py       #   ⭐ 게임 화면·손 위치 판정
│   ├── tflite_hand_model.py    #   TFLite 추론·양자화·YOLO 디코딩·NMS
│   ├── best.tflite             #   학습된 YOLO11n 모델 (31 클래스)
│   ├── assets/                 #   게임용 손 그림
│   └── tests/                  #   단위·통합 테스트 93개
├── data_collection/            # MediaPipe 자동 라벨링, 클래스별 이미지 수집
├── training/                   # YOLO11n 파인튜닝 노트북(Colab), 최종 학습 결과
├── evaluation/                 # 사진별 평가·오답 저장·혼동 행렬 (evaluate_yolo.py)
└── docs/                       # 발표 자료, 사용 가이드, README 이미지
```

> `data_collection/collect_sign_images.py`는 초기 35클래스 구성(ㅘ·ㅙ·ㅝ·ㅞ 포함) 때 쓴 수집 도구입니다. 최종 모델은 31클래스입니다.
> 학습 데이터셋(46,500장)은 용량과 촬영자 개인정보 때문에 올리지 않았습니다.
