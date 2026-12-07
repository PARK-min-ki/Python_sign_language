import cv2 
import os
import time
from datetime import datetime
import mediapipe as mp

# ==========================================
# 1. 초기화 및 카메라 설정
# ==========================================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

# 최상위 데이터셋 기본 폴더 생성
base_dir = f"./dataset_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
os.makedirs(base_dir, exist_ok=True)
mapping_file = os.path.join(base_dir, "class_mapping.txt")

total_saved = 0
class_dict = {}

def get_new_label():
    """터미널에서 라벨 이름과 클래스 ID를 받아 해당 전용 폴더 생성"""
    print("\n" + "=" * 50)
    print(" [새 라벨 설정 및 폴더 생성]")
    name = input("라벨링: ").strip()
    while True:
        cid_str = input("클래스: ").strip()
        if cid_str.isdigit():
            cid = int(cid_str)
            break
        print("[경고] 클래스는 0 이상의 정수(숫자)로 입력하세요.")
    
    class_dict[cid] = name
    
    # 1. 폴더명 생성 (예: '0_ㄱ')
    class_folder_name = f"{cid}_{name}"
    class_dir = os.path.join(base_dir, class_folder_name)
    os.makedirs(class_dir, exist_ok=True)
    
    # 2. 해당 폴더 내 기존 파일 수 확인 (0부터 시작 또는 이어서 저장)
    existing_files = [f for f in os.listdir(class_dir) if f.endswith('.jpg')]
    count = len(existing_files)

    # 3. 매핑 장부 갱신
    with open(mapping_file, "w", encoding="utf-8-sig") as f:
        for c in sorted(class_dict.keys()):
            f.write(f"클래스 {c} : {class_dict[c]} (폴더: {c}_{class_dict[c]})\n")
            
    print(f">> 설정 완료: '{name}' (클래스 ID: {cid})")
    print(f">> 파일 저장 규격: {class_folder_name}_img_00000.jpg/.txt")
    print(">> 캠 창을 클릭하고 [SPACE] 또는 [R]을 눌러 저장하세요.")
    print("=" * 50 + "\n")
    return name, cid, class_dir, class_folder_name, count

# 시작 시 첫 라벨 및 폴더 설정
current_label, current_class_id, current_save_dir, current_folder_name, current_count = get_new_label()

cv2.namedWindow('Sign Labeling Tool', cv2.WINDOW_NORMAL)
auto_record = False
last_auto_save_time = 0.0
capture_msg_time = 0.0
startTime = time.time()

# ==========================================
# 2. 메인 루프
# ==========================================
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    raw_frame = frame.copy()
    h, w, _ = frame.shape

    # 손 검출 및 바운딩 박스 계산
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    hand_detected = False
    yolo_bbox = None

    if results.multi_hand_landmarks:
        hand_detected = True
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            x_coords = [lm.x for lm in hand_landmarks.landmark]
            y_coords = [lm.y for lm in hand_landmarks.landmark]

            pad = 0.04
            x_min = max(0.0, min(x_coords) - pad)
            x_max = min(1.0, max(x_coords) + pad)
            y_min = max(0.0, min(y_coords) - pad)
            y_max = min(1.0, max(y_coords) + pad)

            box_w = x_max - x_min
            box_h = y_max - y_min
            x_center = x_min + (box_w / 2.0)
            y_center = y_min + (box_h / 2.0)
            yolo_bbox = (x_center, y_center, box_w, box_h)

            pt1 = (int(x_min * w), int(y_min * h))
            pt2 = (int(x_max * w), int(y_max * h))
            cv2.rectangle(frame, pt1, pt2, (0, 255, 0), 2)
            cv2.putText(frame, f"CLASS: {current_class_id}", (pt1[0], max(25, pt1[1] - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # UI 렌더링
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 45), (20, 20, 20), -1)
    cv2.rectangle(overlay, (0, h - 35), (w, h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    cv2.putText(frame, f"CLASS ID: {current_class_id}", (15, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.putText(frame, f"FOLDER CNT: {current_count} | TOTAL: {total_saved}", (180, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)

    if auto_record:
        cv2.rectangle(frame, (w - 140, 8), (w - 15, 37), (0, 0, 200), -1)
        cv2.putText(frame, "[AUTO REC]", (w - 130, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    else:
        cv2.rectangle(frame, (w - 140, 8), (w - 15, 37), (60, 60, 60), -1)
        cv2.putText(frame, "STANDBY", (w - 120, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)

    guide_text = "[SPACE] Shot  |  [R] Auto REC  |  [N] New Label  |  [Q] Quit"
    cv2.putText(frame, guide_text, (15, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 255, 200), 1)

    if not hand_detected:
        cv2.putText(frame, "! NO HAND DETECTED !", (w // 2 - 130, h // 2), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    if time.time() - capture_msg_time < 0.25:
        cv2.putText(frame, "SAVED!", (w // 2 - 50, h // 2 - 40), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 3)

    cv2.imshow('Sign Labeling Tool', frame)
    key = cv2.waitKey(10) & 0xFF

    # ==========================================
    # 3. 키 제어 및 저장 로직
    # ==========================================
    if key == ord('n'):
        auto_record = False
        current_label, current_class_id, current_save_dir, current_folder_name, current_count = get_new_label()

    elif key == ord('r'):
        auto_record = not auto_record

    elif key == ord('q'):
        break

    # 저장 조건 (스페이스바 또는 자동 연사 모드 0.15초 간격)
    trigger_save = (key == 32) or (auto_record and (time.time() - last_auto_save_time > 0.15))

    if trigger_save:
        if hand_detected and yolo_bbox is not None:
            # 파일명에 폴더명을 접두사로 붙임: {폴더명}_img_{0부터 시작하는 카운트:05d}
            file_base = f"{current_folder_name}_img_{current_count:05d}"
            img_path = os.path.join(current_save_dir, f"{file_base}.jpg")
            txt_path = os.path.join(current_save_dir, f"{file_base}.txt")

            # 1. 원본 이미지 저장
            cv2.imwrite(img_path, raw_frame)

            # 2. YOLO 라벨 텍스트 저장
            xc, yc, bw, bh = yolo_bbox
            with open(txt_path, 'w') as f:
                f.write(f"{current_class_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")

            total_saved += 1
            current_count += 1
            capture_msg_time = time.time()
            last_auto_save_time = time.time()

hands.close()
cap.release()
cv2.destroyAllWindows()
print(f"\n[작업 완료] 총 {total_saved}장의 데이터 수집이 끝났습니다.")
print(f"최상위 저장 경로: {os.path.abspath(base_dir)}")