# 라벨 정제·teat/train/check 분할 → TFLite 하나로 평가

사용자가 확인한 자모 31개 순서를 사용합니다. 외부 metadata.json을 요구하거나 검색하지 않습니다. 모델 출력과 데이터 TXT의 ID 순서는 아래와 같습니다.

| ID | 자모 | 폴더 키 | ID | 자모 | 폴더 키 |
|---:|:---:|:---:|---:|:---:|:---:|
| 0 | ㄱ | r | 16 | ㅑ | i |
| 1 | ㄴ | s | 17 | ㅒ | oo / O |
| 2 | ㄷ | e | 18 | ㅓ | j |
| 3 | ㄹ | f | 19 | ㅔ | p |
| 4 | ㅁ | a | 20 | ㅕ | u |
| 5 | ㅂ | q | 21 | ㅖ | pp / P |
| 6 | ㅅ | t | 22 | ㅗ | h |
| 7 | ㅇ | d | 23 | ㅛ | y |
| 8 | ㅈ | w | 24 | ㅜ | n |
| 9 | ㅊ | c | 25 | ㅠ | b |
| 10 | ㅋ | z | 26 | ㅡ | m |
| 11 | ㅌ | x | 27 | ㅣ | l |
| 12 | ㅍ | v | 28 | ㅚ | hl |
| 13 | ㅎ | g | 29 | ㅟ | nl |
| 14 | ㅏ | k | 30 | ㅢ | ml |
| 15 | ㅐ | o | | | |

## 사용할 파일

1. **KSL_BUILD_TESTSET_COLAB.ipynb**: 라벨 검사 → 오류 제외 → 자모별 teat 100장 → 나머지 train/check 9:1 → Drive 저장.
2. **KSL_EVALUATE_ONLY_COLAB.ipynb**: `.tflite` 하나와 고정 teat로 분류기 또는 raw YOLO를 평가합니다. NHWC/NCHW 입력을 지원합니다.
3. **build_ksl_testset.py**: 데이터 정제·분할을 PC/명령줄에서 실행하는 단일 소스. Pillow만 필요합니다.
4. **KSL_EVALUATE_ONLY_SOURCE.zip**: 두 노트북·설명서·전체 소스. 변환 노트북에 실행 코드가 내장되어 있어 별도로 설치할 필요는 없습니다.

## 1. 오류 제외와 데이터 분할

변환 노트북에서 Drive를 연결하고 다음 설정을 확인한 뒤 마지막 **5번 저장 셀**까지 실행하세요.

```python
INPUT_PATHS = [Path('/content/drive/MyDrive/KSL/archives')]
FIXED_TEST_DIR = Path('/content/drive/MyDrive/KSL/teat')
PER_CLASS = 100
CLASS_IDS = list(range(31))
CHECK_RATIO = 0.10
ERROR_POLICY = 'exclude'
ALLOW_SHORTAGE = False
EXCLUDE_CSV = None
```

입력은 여러 ZIP/TAR, 압축들이 모인 폴더, 촬영자별 이미지·TXT 폴더를 지원합니다. `test/` 안에 사진과 TXT가 함께 있거나 `images/`와 `labels/`가 나뉜 구조도 지원합니다. 이름이 같은 사진은 출처와 고유 ID를 포함한 새 이름을 사용합니다. `17_oo=ㅒ`, `21_pp=ㅖ` 등 기존 폴더 해석을 유지합니다. 원본 파일을 이동·삭제·수정하지 않습니다.

### 라벨 오류를 지적하고 제외

이전 버전은 오류가 하나라도 있으면 전체 생성을 중단했습니다. 이번 기본 설정은 오류를 `input_errors.csv`에 기록하고 해당 자료를 제외한 뒤 정상 자료로 계속합니다.

| 자동 검사 항목 | 처리 |
|---|---|
| TXT 누락·대응 TXT 두 개·빈 TXT·여러 줄·잘못된 숫자 | 제외 |
| 클래스 ID가 정수가 아니거나 0~30 범위 밖 | 제외 |
| YOLO 정규화 좌표가 범위 밖, 폭·높이가 0 이하 | 제외 |
| 폴더 번호·영문 키 충돌 또는 TXT 클래스와 폴더 클래스 불일치 | 제외; 어느 쪽도 임의 수정하지 않음 |
| 손상되어 읽을 수 없는 사진 | 제외 |
| 동일 RGB 픽셀인데 클래스·박스 좌표가 다르거나 사본 중 검증 오류가 있음 | 관련 사본 모두 제외 |
| 동일 RGB 픽셀과 동일 라벨의 정상 사본 | 한 장만 사용하고 나머지는 duplicates.csv에 기록 |
| 사용자가 검토 후 제외 목록에 표시한 사진 | 해당 사진 및 같은 픽셀 사본 제외 |

첨부 오류의 `1_n`은 번호 1의 **ㄴ**과 영문 키 n의 **ㅜ**가 충돌합니다. 이 코드가 어느 쪽을 정답으로 가정해 고치지는 않습니다. 따로 분리한 원본을 보고 사용자가 정정해야 합니다.

**자동으로 판단하지 않는 것:** 손모양이 실제로 ㄱ/ㅎ/ㅏ 중 무엇인지, 박스가 진짜 손을 정확히 감싸는지. 이것은 위 형식 검사만으로 알 수 없습니다. 모델이 틀렸다는 이유만으로 정답 라벨을 오류로 처리하지 않습니다.

`ERROR_POLICY='stop'`을 명시하면 이전처럼 오류가 있을 때 중단할 수도 있습니다. 압축파일 자체의 손상·위험한 내부 경로·용량 제한 오류는 부분 자료로 계속하지 않고 중단합니다.

### 정확한 분할 순서

1. 모든 실제 자료를 검사합니다. 출처별 사진이 249/253/261장처럼 달라도 250장으로 자르지 않습니다.
2. 오류 자료와 완전히 같은 픽셀의 중복 사본을 제외합니다.
3. 클래스별 정상 고유 사진에서 시험용 100장을 먼저 선정합니다. 4개 출처가 충분하면 각 25장씩, 부족한 출처가 있으면 다른 출처로 재분배합니다. 각 출처 파일 순서를 여러 구간으로 나눠 선정하지만 손 방향을 자동으로 알아보고 균형을 맞추는 것은 아닙니다.
4. 시험용에 들지 않은 **나머지 정상 고유 사진 전량**을 클래스별로 나눕니다. 남은 수를 R이라 하면 `check=floor(R×0.10+0.5)`, `train=R-check`입니다. 클래스 안에서는 출처의 남은 장수에 비례해 check 수를 배분합니다.
5. teat/train/check 사이의 동일 RGB 픽셀 중복이 0인지 검사합니다.

| 클래스의 정상 고유 사진 | teat | train | check |
|---:|---:|---:|---:|
| 1,021 | 100 | 829 | 92 |
| 1,000 | 100 | 810 | 90 |
| 1,003 | 100 | 813 | 90 |
| 103 | 100 | 3 | 0 |

정수 단위 때문에 정확한 9:1이 불가능하면 위처럼 반올림합니다. 남은 자료가 아주 적으면 해당 클래스의 check가 0일 수 있으며 숨기지 않고 수량표에 표시합니다. `CLASS_IDS`에 지정한 클래스만 세 세트에 포함합니다.

오류를 제외한 뒤 100장이 안 되면 부족표를 저장하고 중단합니다. 수집하지 않은 클래스를 CLASS_IDS에서 빼거나, 부족한 수량으로 진행하기로 정한 경우에만 ALLOW_SHORTAGE=True를 사용하세요. 없는 사진을 복제해 100장으로 맞추지 않습니다.

### 고정 teat를 유지하며 다시 실행

기본 고정 경로:

```text
/content/drive/MyDrive/KSL/teat/
```

이미지·TXT와 `frozen_testset.json`을 저장합니다. 이 기록에는 각 파일과 전체 자료의 SHA256, 수량, 추출 설정이 있습니다. 이미 teat가 있으면 해시를 검사하고 동일한 사진을 유지한 채 나머지를 train/check로 분할합니다. 원본 압축이 추가되면 train/check 구성은 달라질 수 있으므로 실행별 분할 기록을 사용하세요.

기존 teat 사진이 현재 정상 후보에 없거나 라벨이 달라졌거나 수동 제외 목록에 들어가면 중단합니다. 고정 시험 자료를 조용히 바꾸지 않습니다. 기존 시험 자료를 정정하려면 `FIXED_TEST_DIR=Path('/content/drive/MyDrive/KSL/teat_clean_v2')` 등 새 폴더로 지정하고 비교할 모든 모델을 새 세트로 다시 평가하세요.

### 결과 위치와 압축 구조

다음 위치에 CSV·설정·ZIP을 저장합니다.

```text
/content/drive/MyDrive/KSL/testset_builds/<실행ID>/dataset/
```

| 파일 | 내용 |
|---|---|
| `train_check.zip` | train/과 check/ 각각에 이미지+동일 이름 TXT; 분할 기록 포함 |
| `testset.zip` | 시험용 test/ 폴더와 선정 기록의 백업; 고정 평가에는 KSL/teat 사용 |
| `label_review.zip` | label_review.html, 박스 미리보기, 오류 CSV, rejected/의 제외 원본·TXT·사유 |
| `availability.csv` | 클래스별 정상 후보·제외·중복·부족·teat/train/check 수량 |
| `input_errors.csv` | 제외한 원본 경로, ID, 오류 사유 |
| `duplicates.csv` | 정상 중복 사본과 대표 사진의 연결 |
| `source_counts.csv` | 출처·클래스별 후보 수와 각 세트 수량 |
| `split_manifest.csv` | teat/train/check의 각 사진에 대한 원본 → 새 이름·클래스·픽셀 해시 |
| `selection_manifest.csv` | teat에 선정된 사진만의 기록 |
| `all_candidates.csv` | 제외·중복·미선택 클래스를 포함한 모든 검사 기록 |
| `manual_exclusions_template.csv` | 검토 후 의미 오류를 직접 지정할 때 쓰는 양식 |
| `sampling_report.json` | 설정·총수량·반올림 규칙·분할 간 중복 검사·한계 |

`train_check.zip`을 풀면 train/과 check/ 폴더 안에 이미지와 동일 이름 TXT가 있습니다. 원본 크기의 사진을 Drive에 두 번 복사하지 않도록 train/check는 ZIP으로 저장합니다. 별도의 압축 없는 폴더가 필요하면 ZIP을 원하는 위치에 풀어 사용하세요. TXT 클래스와 좌표는 자동 수정하지 않습니다.

생성 실패 시 가능한 진단 CSV와 label_review.zip은 `<실행ID>/diagnostics/`에도 저장합니다. 코랩 화면에는 검사·이미지 복사·ZIP 생성의 단계와 진행 장수가 표시됩니다.

### 라벨을 직접 확인하고 추가로 제외

노트북 **4번 검토 셀**에서 상태·자모를 선택하고 사진 슬라이더를 움직이면 원본, 빨간 바운딩박스, TXT, 제외 사유를 볼 수 있습니다. 오프라인에서는 label_review.zip을 풀고 label_review.html을 여세요. HTML 파일만 따로 열면 미리보기 폴더가 없어 사진이 표시되지 않습니다.

시각적으로 잘못된 라벨을 발견하면 `manual_exclusions_template.csv`의 해당 행에서 exclude를 1, reason을 사유로 바꿔 새 CSV로 저장합니다. Drive에 올린 뒤 EXCLUDE_CSV에 경로를 지정하고 노트북 1번부터 다시 실행하세요. id와 sha256_pixels 열은 변경하지 마세요. 기본값 exclude=0은 유지입니다. 검토 CSV는 라벨을 새 값으로 고치는 용도가 아니라 제외용입니다.

### 학습에 사용할 때

- train: 가중치 학습.
- check: 학습 중 검증·모델 선택.
- teat: 모델을 비교하는 고정 시험 자료.

세 폴더를 합쳐서 다시 랜덤 분할하면 고정 시험 분리의 의미가 없어집니다. 기존 학습 코드가 입력 전체를 자동 분할한다면 지정된 train/check를 사용하도록 학습 입력을 맞춰야 합니다. 이번 파일은 데이터 준비 도구이며 학습 코드를 실행하거나 수정하지 않습니다.

이번 분할은 동일한 RGB 픽셀 중복을 제거합니다. 연속 프레임의 유사 사진, 같은 촬영자·촬영 세션까지 서로 다른 세트로부터 배제하는 것은 아닙니다. 따라서 새로운 사람·환경에 대한 성능은 별도 촬영 자료로 확인해야 합니다. 이미 학습에 사용한 사진이 teat에 들어갔다면 기존 모델의 독립 시험 정확도로 해석할 수 없습니다.

### PC에서 소스만 실행

```bash
python -m pip install Pillow
python build_ksl_testset.py --input "D:/datasets" --out "D:/ksl_clean_run1" --per-class 100 --check-ratio 0.1
```

기본은 오류 제외 후 계속입니다. 일부 클래스만 사용할 때는 `--class-ids 0 1 13 14`, 부족분 허용은 `--allow-shortage`, 기존 고정 시험 폴더 재사용은 `--frozen-test "D:/KSL/teat"`, 수동 제외 목록은 `--exclude-csv "D:/manual.csv"`를 추가합니다. 결과는 새 out 폴더 아래 test/train/check와 ZIP으로 생성됩니다. 코랩 노트북은 마지막에 이 test를 Drive의 teat로 고정 저장합니다.

## 2. TFLite 하나로 평가 · 분류기 또는 YOLO

평가 노트북을 새로 열고 설정 셀부터 실행하세요. 예전 실행의 3번 셀만 다시 실행하면 내장 소스가 교체되지 않습니다. 학습을 다시 할 필요는 없습니다.

```python
MODEL_PATH = Path('/content/drive/MyDrive/KSL/best.tflite')
TEST_DATA_PATH = Path('/content/drive/MyDrive/KSL/teat')
REQUIRE_FROZEN_TESTSET = True
MODEL_KIND = 'auto'
INPUT_RANGE = 'auto'
DETECTION_CONFIDENCE = 0.25
NMS_IOU = 0.45
MATCH_IOU = 0.50
```

모델만 바꿔 평가할 때도 같은 시험 폴더를 사용합니다. 일반 시험 폴더/ZIP에 frozen_testset.json이 없다면 의도적으로 REQUIRE_FROZEN_TESTSET=False로 설정하세요. 외부 metadata.json을 따로 준비할 필요는 없습니다. TFLite 입력·출력과 모델 안에 포함된 정보가 있으면 읽어 사용합니다.

### 이번 오류의 원인

기존 코드는 순수 이미지 분류기 `[1,H,W,3] → [1,31]`만 지원했습니다. 첨부 best.tflite의 실제 정보는 다음과 같습니다.

| 항목 | 첨부 모델 |
|---|---|
| 종류 | Ultralytics YOLO11n, task=detect, head=Detect |
| 입력 | FLOAT32 `[1,3,320,320]`, NCHW |
| 출력 | FLOAT32 `[1,35,2100]` |
| 출력 의미 | 후보 박스 2,100개 × (정규화 xywh 4개 + 자모 sigmoid 점수 31개) |
| NMS 포함 여부 | end2end=false; 외부에서 confidence 필터·NMS 필요 |

입력 축만 바꾸어도 출력이 분류기와 달라 기존 코드는 동작하지 않습니다. 이번 버전은 평가 방식을 자동 선택합니다.

| 모델 출력 | 처리 방식 |
|---|---|
| `[1,31]` | 분류기: TXT 정답 손 박스를 crop해서 분류 |
| `[1,35,N]` 또는 `[1,N,35]` | raw YOLO: 원본 전체에서 위치와 자모를 함께 예측 |

입력 배치는 NHWC/NCHW 모두 지원하며 FLOAT32/INT8/UINT8의 양자화를 처리합니다. 현재는 RGB 정사각 입력 하나·출력 하나인 모델만 지원합니다. 4+31 이외의 검출 출력, NMS 포함 출력, pose/segment, RT-DETR, 관절 입력은 대상이 아닙니다. 내장 정보 없는 YOLO 모양 모델은 자동으로 해석하지 않고 명시적 MODEL_KIND='yolo_detect' 및 좌표 단위 확인을 요구합니다.

### 입력 전처리

- YOLO 자동 모드: **원본 사진 전체**, RGB, 종횡비 유지 resize, 중앙 letterbox 패딩 114, 0~1 입력, 모델의 채널 배치 적용. 출력 xywh를 모델 입력 크기로 환산한 후 NMS를 적용하고 원본 좌표로 복원합니다. 정답 TXT는 출력 비교에만 사용하며 박스를 고를 때 사용하지 않습니다.
- 분류기 자동 모드: 기존처럼 정답 박스에 양쪽 10% 여백을 둔 정사각 crop·검정 패딩·RGB 0~255. 모델 내부 정규화가 없는 다른 학습이라면 INPUT_RANGE='zero_one' 또는 'minus_one_one'을 맞추세요.
- YOLO_BOX_UNITS='normalized'는 첨부 Ultralytics TFLite의 형식입니다. 다른 exporter에서 픽셀 좌표를 내도록 만들었다면 명시적으로 'pixels'를 지정해야 합니다. 값의 크기만 보고 단위를 추정하지 않습니다.

IMAGES_ARE_CROPPED=False를 유지하세요. YOLO 평가에는 원본 사진과 박스 TXT가 필요합니다. 이미 손만 잘린 TXT 없는 클래스 폴더는 순수 분류기 평가에서만 IMAGES_ARE_CROPPED=True로 쓸 수 있습니다.

### 첨부 모델의 내장 이름 경고

| 숫자 ID | 사용자가 확정한 자모 | 기대 키 | 모델 내장 표시 이름 |
|---:|---|---|---|
| 2 | ㄷ | e | d |
| 14 | ㅏ | k | l |

ID 7에도 d, ID 27에도 l이 있어 이름표가 중복됩니다. 코드는 **사용자가 확정한 숫자 ID 순서**로 평가하고 이 경고를 model_info.json과 보고서에 남깁니다. 이름표 문자열만 오타인 경우에는 가중치의 클래스 ID와 별개일 수 있습니다. 실제 학습 TXT에서 ID 2가 ㄷ, ID 14가 ㅏ였는지도 확인해야 하며, 이 자료 없이는 자동 확정하거나 라벨을 재배치하지 않습니다.

### YOLO 결과를 읽는 법

- Top-1/Top-3: confidence 필터·NMS 후 **최고 점수 박스**의 자모 점수와 정답 비교. 미검출도 전체 사진 수에 포함합니다.
- end_to_end_success_rate: 최고 점수 박스의 자모가 맞고 정답 박스와 IoU가 MATCH_IOU 이상인 사진 비율.
- detection_metrics의 Precision/Recall: 모든 최종 검출 박스 중 정답 클래스·IoU가 맞는 한 박스까지 TP, 나머지는 FP. 일치하는 박스가 없으면 FN. 한 이미지에 정답 박스 하나인 현재 데이터 구조를 사용하며, 이 지표는 mAP가 아닙니다.
- DETECTION_CONFIDENCE를 바꾸면 검출 수·미검출·정확도가 달라집니다. 모델 비교에는 이 설정과 NMS_IOU, MATCH_IOU를 동일하게 유지하세요.
- CONFIDENCE_THRESHOLD와 CONFIDENCE_MARGIN은 입력 허용/보류 표시 기준입니다. DETECTION_CONFIDENCE와 다른 설정입니다.
- YOLO의 sigmoid 점수 31개에 softmax를 다시 적용하지 않습니다. 31개 점수 합이 1일 필요가 없으며 보정된 실제 정답 확률을 보장하지 않습니다.

### 결과 저장 위치

마지막 **6번 저장 셀**까지 실행합니다.

```text
/content/drive/MyDrive/KSL/model_benchmarks/<실행ID>/
```

| 파일·폴더 | 내용 |
|---|---|
| `current/benchmark.csv`, `.json` | Top-1/Top-3, macro-F1, 클래스 수, 시간; YOLO는 위치+자모 성공률도 포함 |
| `current/predictions.csv`, `.jsonl` | 사진별 정답·예측·최고 점수·IoU·미검출·위치 오류·Top-3 |
| `current/scores.csv`, `.npz` | 사진별 최고 점수 박스 또는 분류기의 31개 점수; YOLO 미검출은 빈 값 |
| `current/detections.csv` | YOLO에서 남긴 모든 박스의 클래스·점수·좌표·31개 점수 |
| `current/detection_metrics.csv`, `.json` | YOLO TP/FP/FN, 임계값 기준 Precision/Recall |
| `current/per_class_failures.csv` | YOLO 자모별 성공·미검출·자모 오분류·위치 오류 |
| `current/per_class_metrics.csv` | 최고 점수 자모의 이미지 기준 Precision/Recall/F1 |
| `current/confusion_matrix.csv`, `confusion_pairs.csv` | 정답→예측·미검출 혼동 |
| `current/graphs/` | 혼동행렬·클래스별 성능·정오답·점수·시간; YOLO는 실패 유형 그래프 추가 |
| `current/errors/yolo/정답_ㅎ/예측_ㅏ/` | YOLO 오답 원본·실제 letterbox 입력·TXT·박스 표시 사진·점수 JSON |
| `current/errors/yolo/정답_ㅎ/예측_미검출/` | 미검출 자료 |
| `current/errors/yolo/정답_ㅎ/예측_ㅎ__위치오류/` | 자모는 맞고 위치 기준이 미달인 자료 |
| `current/errors/classifier/` | 순수 분류기일 때 기존 오답 폴더 |
| `current/report.html` | 사진별 필터·31개 점수·박스·그래프 |
| `current/model_info.json`, `summary.json` | 실제 모델 종류·입출력·내장 정보·이름 경고·전처리·집계 |
| `frozen_testset_verification.json` | 고정 시험 사진·TXT의 해시 검사 결과 |
| `evaluation_results.zip` | 결과 전체 묶음 |

`SAVE_RAW_OUTPUTS=True`이면 사진마다 전체 YOLO 출력 텐서 `[1,35,2100]`도 `current/raw_outputs/<ID>.npz`에 저장합니다. 기본값 False에서도 최고 점수 박스의 31개 값과 모든 최종 검출 박스의 점수는 저장됩니다. 미검출 사진은 raw_max_score, raw_best_name으로 confidence 필터 전 최고값을 확인할 수 있습니다.

YOLO의 추론 시간은 워밍업 후 TFLite invoke만 측정하며 letterbox·NMS·사진 읽기·저장은 제외합니다. 순수 분류기의 시간은 이전처럼 predict 호출입니다. 현재 CPU에서 잰 값이며 Pi FPS나 전체 카메라 지연은 아닙니다.

## 공정한 비교와 검증 범위

같은 KSL/teat와 전처리 조건으로 모델만 바꾸어 새 실행을 하세요. 결과의 frozen_testset_verification.json에서 testset_sha256이 같은지 확인하면 같은 이미지·TXT를 사용했는지 비교할 수 있습니다. 고정 시험 세트를 개선에 반복 사용했다면 최종 성능은 별도 촬영으로 다시 확인하는 것이 좋습니다. 학습에 이미 사용한 사진을 뽑아 시험하면 동작 진단은 가능하지만 독립 시험 정확도는 아닙니다. 외부 입력이 모델 하나이므로 학습 사진과의 중복은 자동 확인할 수 없습니다.

첨부 best.tflite와 기존 ㄱ 사진 1장으로 실제 추론을 실행했습니다. 전체 데이터셋 정확도, 원격 Colab 인증, 라즈베리파이 속도를 확인했다는 뜻은 아닙니다. 합성 자료로 분할·양자화·검출 지표·오답 저장도 확인합니다. 자세한 작성 환경 검증은 소스의 VALIDATION_KO.md를 참고하세요.

한글 그래프용 KSLReport 폰트는 Noto Sans CJK KR의 이름을 변경한 부분집합입니다. SIL OFL 1.1 및 저작권 고지는 ksl_evaluate/assets에 포함되어 있습니다.

## 구현 참고

- Ultralytics LiteRT 입력 배치·정규화·좌표 복원: https://docs.ultralytics.com/reference/nn/backends/litert/
- Ultralytics LetterBox: https://docs.ultralytics.com/reference/data/augment/
- 직접 확인한 첨부 모델 정보는 MODEL_CHECK_KO.md에 정리했습니다.
