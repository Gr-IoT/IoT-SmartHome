import cv2
import os
import time
import numpy as np
from facenet_pytorch import MTCNN

RTSP_URL = "rtsp://admin:L22B5203@192.168.1.221:554/cam/realmonitor?channel=1&subtype=1"
NAME = "cha"
SAVE_DIR = f"dataset/{NAME}"
MAX_IMAGES = 50
SAVE_INTERVAL = 0.4

os.makedirs(SAVE_DIR, exist_ok=True)

mtcnn = MTCNN(keep_all=False, device="cpu")
cap = cv2.VideoCapture(RTSP_URL)

count = 0
last_save_time = 0

print("📸 Nhìn thẳng – xoay trái/phải – tiến/lùi nhẹ")

while cap.isOpened() and count < MAX_IMAGES:
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    face = mtcnn(rgb)

    current_time = time.time()

    if face is not None and (current_time - last_save_time) >= SAVE_INTERVAL:
        img_path = f"{SAVE_DIR}/{count}.jpg"

        # ===== FIX QUAN TRỌNG =====
        face = face.permute(1, 2, 0).numpy()      # (160,160,3)
        face = (face * 255).astype(np.uint8)     # float → uint8
        face = cv2.cvtColor(face, cv2.COLOR_RGB2BGR)

        cv2.imwrite(img_path, face)
        count += 1
        last_save_time = current_time
        print(f"✔ Saved {img_path}")

    cv2.imshow("Collect Face", frame)
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
print("✅ Thu thập xong")
