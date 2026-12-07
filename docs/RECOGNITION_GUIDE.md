# 라즈베리파이 지문자 인식 → 한글 텍스트

2026-09-28 개선판: 조합/완료 글자 2배 확대, 게임 위치 판정 완화,
투명 배경 손 안내, 글자당 10초, 새 시작 화면을 적용했습니다.
[변경 내용과 게임 사용법](SIGN_GAME_README.md)을 참고하세요.

**게임 추가:** G → 게임 초기화면, Space → 5판 시작, E → 게임 초기화면.
게임 파일·그림을 포함한 폴더 전체를 옮기세요. [게임 사용법](SIGN_GAME_README.md)을 참고하세요.

## 2026-09-23 모델 선택 오류 수정

- `--model best.tflite`는 이제 터미널의 현재 위치가 아닌 `sign_language_tflite.py`가
  있는 폴더의 파일을 읽습니다. 다른 폴더의 모델은 절대 경로로 지정하세요.
- 실행 코드/추론 모듈/모델의 절대 경로와 모델 SHA256을 표시합니다.
  SHA256이 같으면 파일 내용이 같습니다. 같은 이름만으로는 같은 파일인지 알 수 없습니다.
- `--inspect-model`은 3클래스 등 미지원 출력 모델도 입출력 정보를 표시합니다.
  이 명령의 성공은 인식 호환성이나 정확도 검증을 뜻하지 않습니다.
- `(1, 7, 2100)`은 예제의 raw YOLO 구조에서 3클래스 출력입니다.
  31개 자모용 모델이 필요하며, 코드의 35를 7로 변경해서 해결할 수 없습니다.
- 모델 로딩 단계에서 실패한 경우 빈 결과를 성공처럼 저장하지 않습니다.

라즈베리파이에 수정된 `sign_language_tflite.py`와 `tflite_hand_model.py`를
함께 복사한 뒤 먼저 아래 명령으로 확인하세요.

```bash
python3 sign_language_tflite.py --model best.tflite --inspect-model
```

카메라 `cv2.VideoCapture(0)`에서 손을 탐지하고, 안정적으로 유지한 자모를
`[(class_id, 자모, 자음/모음 구분), ...]` 목록에 저장한 뒤 한글로 조합합니다.
여기서 인식하는 것은 사진에 나온 **한글 지문자**입니다. 일반 수어의 문장이나
움직임 전체를 번역하는 모델은 아닙니다.

## 필요한 파일과 모델 조건

다음 세 파일과 실제 학습한 `best.tflite`를 같은 폴더에 복사하세요.

- `sign_language_tflite.py`: 실행, 카메라, 중복 방지, 한글 화면, JSON 저장
- `hangul_composer.py`: 클래스 순서와 한글 조합 규칙
- `tflite_hand_model.py`: 모델 입출력, 전처리, 손 탐지

첨부된 `best.tflite`는 `(1,3,320,320)` 입력과 `(1,35,2100)` 출력을 확인했습니다.
원래 첨부된 예제의 YOLO 구조를 기준으로 작성했습니다. 확장자가 같아도 분류 모델,
SSD 모델, NMS를 포함한 모델은 출력 구조가 다릅니다. 아래 조건을 학습/변환
담당자에게 확인해야 합니다. 기존 가위바위보용 3클래스 모델을 그대로 사용할 수 없습니다.

| 항목 | 이 코드가 지원하는 조건 |
|---|---|
| 클래스 | 아래 순서 그대로 31개, ID 0~30 |
| 입력 | RGB, batch=1, 고정 크기 NCHW `(1,3,H,W)` 또는 NHWC `(1,H,W,3)` |
| 출력 | 단일 raw YOLO 텐서 `(1,35,N)` 또는 `(1,N,35)` |
| 35채널 | `cx, cy, w, h` + 클래스 확률 31개. 별도 objectness 없음 |
| 자료형 | float32 / int8 / uint8. 정수 입출력은 텐서별 scale/zero_point 적용 |
| 기본 전처리 | 비율 유지 letterbox, 회색 여백 114, BGR→RGB, `/255` |
| 기본 박스 단위 | 모델 입력 크기로 정규화된 XYWH |

픽셀 좌표 모델에는 `--box-units pixels`를 사용하세요. 학습 전처리가 다르면
`--normalization minus-one-one` 또는 `--normalization raw`를 명시합니다.
정수 양자화와 픽셀 정규화는 별개입니다. 코드가 dtype만 보고 정규화를 추측하지 않습니다.
미지원 출력 크기, 클래스 수, 동적 크기, 축별 입출력 양자화 등은 오류로 알립니다.
형태가 같아도 클래스 순서나 전처리가 맞는지는 자동으로 알아낼 수 없습니다.

## 라즈베리파이 설치·실행

Python 3.10 이상, OpenCV 창을 표시할 Raspberry Pi OS 데스크톱/모니터 또는
VNC 환경을 기준으로 합니다. 카메라 접근은 첨부 코드와 같은 OpenCV 방식입니다.

```bash
sudo apt update
sudo apt install -y python3-opencv python3-numpy python3-pil python3-venv fonts-nanum
python3 -m venv --system-site-packages .venv-sign
source .venv-sign/bin/activate
python -m pip install ai-edge-litert
python sign_language_tflite.py --model best.tflite --camera 0
```

기존 예제가 실행되는 환경에 `ai_edge_litert`가 이미 있다면 그대로 사용할 수 있습니다.
OS/CPU/Python 조합에 맞는 LiteRT 패키지가 없고 호환되는 `tflite-runtime`이 있다면
그 실행기도 사용할 수 있습니다. 검색 순서는 `ai_edge_litert` → `tflite_runtime` →
설치된 TensorFlow입니다. 지원 휠과 모델 연산자 호환성은 실제 환경에서 확인해야 합니다.

```bash
# 대체 실행기가 필요한 환경에서 사용
python -m pip install tflite-runtime

# 카메라를 열기 전에 모델 입출력 확인
python sign_language_tflite.py --model best.tflite --inspect-model

# 설치 없이 순수 Python으로 클래스 순서와 조합 확인 가능
python3 sign_language_tflite.py --list-classes
python3 sign_language_tflite.py --demo "ㅇㅏㄴㄴㅕㅇ"
```

모델을 로드할 수 없으면 파일/실행기/출력 구조 오류를 출력합니다. 한글이 표시되는
글꼴을 자동 탐색하며, 다른 위치에 있으면 `--font /경로/한글글꼴.ttf`로 지정합니다.

## 클래스 번호

사진의 붉은 번호는 **1~30이 아니라 0~30, 총 31개**입니다.
15=ㅐ, 16=ㅑ는 사용자가 확인한 학습 클래스 순서로 수정했습니다.
19=ㅔ, 20=ㅕ도 사용자가 확인한 학습 클래스 순서로 수정했습니다.
기존 프로젝트의 35클래스 수집 도구 순서와도 다릅니다. 이 코드에 맞춘 데이터셋/모델을
사용해야 하며, 기존 수집 파일은 변경하지 않았습니다.

```text
 0 ㄱ   1 ㄴ   2 ㄷ   3 ㄹ   4 ㅁ   5 ㅂ   6 ㅅ
 7 ㅇ   8 ㅈ   9 ㅊ  10 ㅋ  11 ㅌ  12 ㅍ  13 ㅎ
14 ㅏ  15 ㅐ  16 ㅑ  17 ㅒ  18 ㅓ  19 ㅔ  20 ㅕ
21 ㅖ  22 ㅗ  23 ㅛ  24 ㅜ  25 ㅠ  26 ㅡ  27 ㅣ
28 ㅚ  29 ㅟ  30 ㅢ
```

`class_kind(id)`는 0~13에 대해 `0`, 14~30에 대해 `1`을 반환합니다.
`ㅘ, ㅙ, ㅝ, ㅞ`의 클래스는 없습니다.

## 입력 방법과 조작키

한 사람의 손 하나가 탐지되었을 때만 입력합니다. 같은 자모를 **0.6초 이상,
최소 3프레임** 유지하면 한 번 저장합니다. 낮은 신뢰도나 여러 손은 저장하지 않습니다.
다른 자모가 안정적으로 확인되면 다음 입력으로 저장합니다.

`안녕`의 `ㄴㄴ`처럼 같은 자모가 두 번 필요하면 손을 **0.4초 이상** 화면에서
내린 뒤 다시 들거나 **R**로 다시 입력하도록 설정하세요. 짧은 오인식이나 여러 손
탐지는 동일 자모의 중복 잠금을 풀지 않습니다. 손 없음과 낮은 신뢰도는 모델 출력만으로
완전히 구분되지 않으므로 조명/신뢰도/유지 시간을 실제 환경에 맞게 조정해야 합니다.

| 키 | 동작 |
|---|---|
| Enter | 현재 입력을 끝으로 보고 받침/미완성 오류 검사, 인식 일시정지 |
| Space | 정지/재개. 미완성이라면 이어서 입력 가능, 잘못된 조합은 먼저 수정 |
| B 또는 Backspace | 마지막 자모 한 개 삭제, 전체 다시 조합 |
| C | 현재 목록 초기화 |
| R | 동일한 자모를 한 번 더 입력할 수 있도록 중복 잠금 해제 |
| S | 현재 상태를 JSON으로 저장 |
| Q 또는 Esc | 완료 검사 후 저장하고 종료 |

창을 클릭하고 영문 키보드 상태로 조작하세요. 오류가 생기면 해당 입력까지 보존하고
일시정지합니다. B/C로 수정하고 Space로 재개합니다. B/C만으로 손이 다시 기록되지는
않습니다. 같은 자모를 다시 넣으려면 R 또는 손 내리기를 사용하세요.

자동 인식이 빠르거나 잘못 기록되면 다음처럼 조정합니다.

```bash
python sign_language_tflite.py --model best.tflite --confidence 0.75 --hold-seconds 0.9
```

## 한글 조합 규칙

초성+중성으로 음절을 만든 뒤, **다음 모음까지 사이에 있는 자음 개수**로 받침을
판단합니다. 마지막 자음은 다음 음절의 초성입니다.

| 입력 | 처리 | 결과 |
|---|---|---|
| `ㄱㅏㄴㅏ` | 중간 자음 1개 → 다음 초성 | 가나 |
| `ㅇㅏㄴㄴㅕㅇ` | 중간 `00` → 앞 ㄴ은 받침, 뒤 ㄴ은 초성 | 안녕 |
| `ㄷㅏㄹㄱㅇㅏ` | 중간 `000` → ㄹㄱ은 겹받침, ㅇ은 초성 | 닭아 |
| `ㅇㅏㄴㅈㄷㅏ` | ㄴㅈ은 ㄵ, ㄷ은 초성 | 앉다 |
| `ㅇㅏㄴㅎㄷㅏ` | ㄴㅎ은 ㄶ, ㄷ은 초성 | 않다 |
| `ㄱㅗㅏ` | ㅗ+ㅏ → ㅘ | 과 |
| `ㅇㅗㅐ` | ㅗ+ㅐ → ㅙ | 왜 |
| `ㅇㅜㅓ` | ㅜ+ㅓ → ㅝ | 워 |
| `ㅇㅜㅔ` | ㅜ+ㅔ → ㅞ | 웨 |

합칠 수 있는 겹받침은 `ㄳ ㄵ ㄶ ㄺ ㄻ ㄼ ㄽ ㄾ ㄿ ㅀ ㅄ` 11개입니다.
추가로 받침 위치의 `ㄱ+ㄱ=ㄲ`, `ㅅ+ㅅ=ㅆ`도 허용하여 `밖`, `있다`를 처리합니다.
초성 위치에서 `ㄱㄱ`을 `ㄲ`로 바꾸는 기능은 요청한 시작 `00` 오류 규칙과
충돌하므로 적용하지 않습니다. 현재 31개 클래스에는 쌍자음 초성도 없습니다.

모든 `11`을 무조건 합치는 것은 아닙니다. `ㅗ+ㅏ`, `ㅗ+ㅐ`, `ㅜ+ㅓ`, `ㅜ+ㅔ`만
합치며 다른 연속 모음은 오류입니다. `ㅚ/ㅟ/ㅢ`는 전용 클래스로 입력합니다.

끝의 받침은 다음 입력으로 바뀔 수 있습니다. `ㄱㅏㄴ`은 미리보기에서 `간`이지만
뒤에 `ㅏ`가 오면 `가나`입니다. `ㄱㅏㄱㄴ`은 `가`와 대기 중인 `ㄱㄴ`을 표시하고,
`ㅏ`가 오면 `각나`가 됩니다. 따라서 이 단계의 `ㄱㄴ`을 즉시 불가능한 겹받침으로
판정하면 정상 입력을 막게 됩니다.

Enter/종료 시에는 끝의 자음 1개를 받침, 가능한 자음 2개를 겹받침/쌍받침으로
확정합니다. 자음 3개가 남거나 초성만 남으면 다음 모음이 빠진 오류입니다.
이 프로그램은 한 번의 연속 자모열을 조합합니다. 새 단어를 따로 입력하려면 저장 후
C로 비우세요. 단어 사이의 띄어쓰기나 국어사전 기반 맞춤법 검사는 포함하지 않습니다.

## 검사하는 오류

- 시작 `00`/`11`, 모음부터 시작하는 경우 (`아`도 `ㅇ+ㅏ` 필요)
- 합칠 수 없는 모음 조합, 연속 모음 3개 이상
- 불가능한 겹받침, 연속 자음 4개 이상
- 완료 시 초성만 남음, 다음 모음 누락, 불가능한 끝 받침
- 클래스 ID 범위/자료형 오류, 모델 없음/입출력 불일치, NaN/무한대 출력
- 카메라 열기/읽기 실패, 여러 손, 신뢰도 미달, 결과 파일 쓰기 실패

오류 메시지의 `index`는 인식 자모 목록에서 **0부터 시작하는 위치**입니다.
이는 한글 조합 규칙 검사이며, 글자 조합이 가능한 낱말의 의미가 올바른지까지
판단하지 않습니다.

## 목록·결과 저장과 코드에서 사용하기

`session.recognized`는 아래와 같은 **튜플의 리스트**입니다.

```python
[(7, 'ㅇ', 0), (14, 'ㅏ', 1), (1, 'ㄴ', 0),
 (1, 'ㄴ', 0), (20, 'ㅕ', 1), (7, 'ㅇ', 0)]
```

종료/S 키에서 `sign_result_날짜_시간.json`으로 저장합니다. JSON에는 튜플이 배열로
표현되며, `class_ids`, `jamo_list`, `kind_list`, `text`, `pending`, `error`,
`finalized`가 함께 저장됩니다. 저장 경로는 `--output 결과.json`으로 변경할 수 있습니다.
오류가 있으면 `text`에 완성된 앞부분만 있을 수 있으므로 `error`/`pending`도 확인하세요.

```python
from hangul_composer import class_to_jamo, class_kind, compose_jamo

class_ids = [7, 14, 1, 1, 20, 7]
jamo_list = [class_to_jamo(cid) for cid in class_ids]
kind_list = [class_kind(cid) for cid in class_ids]
result = compose_jamo(jamo_list, final=True)
if result.error:
    print('오류:', result.error)
else:
    print(result.text)  # 안녕
```

## 검증 범위와 참고

자동 테스트는 한글 조합/오류, 중복 방지/재입력, JSON 저장, 합성 모델 출력을 이용한
양자화·박스 좌표·NMS를 검사합니다. 실제 모델의 정확도, Raspberry Pi 속도,
실제 카메라 동작은 모델과 장치에서 별도로 검증해야 합니다.

```bash
python -m unittest discover -s tests -p 'test_hangul_composer.py' -v
python -m unittest discover -s tests -p 'test_sign_language_tflite.py' -v
python -m unittest discover -s tests -p 'test_tflite_hand_model.py' -v
```

실행기 설치/API는 [LiteRT Python 마이그레이션](https://ai.google.dev/edge/litert/migration)과
[Linux·Raspberry Pi 실행 안내](https://developers.google.com/edge/litert/microcontrollers/python)를
참고했습니다. 완성형 한글 코드포인트 계산은
[Unicode 한글 조합 알고리즘](https://www.unicode.org/versions/Unicode16.0.0/core-spec/chapter-3/)을
사용합니다. 자모열의 음절 경계 선택은 위에서 설명한 사용자 지정 규칙입니다.
