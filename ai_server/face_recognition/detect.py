import cv2
import numpy as np
import time
from datetime import datetime
import torch
from facenet_pytorch import MTCNN, InceptionResnetV1
from numpy.linalg import norm

# ===================== RTSP =====================
RTSP_URL = "rtsp://admin:L22B5203@192.168.1.221:554/cam/realmonitor?channel=1&subtype=1"

# ===================== CONFIG =====================
OPEN_CONF = 85          # >= 90% mới cho mở
UNKNOWN_CONF = 70       # < 70% coi là UNKNOWN
REQUIRED_FRAMES = 3     # cần đúng 3 frame liên tiếp
OPEN_DELAY = 5          # chống mở liên tục (giây)

# ===================== STATE =====================
last_open_time = 0
verify_counter = {}     # {name: count}
current_candidate = None

# ===================== DEVICE =====================
device = "cuda" if torch.cuda.is_available() else "cpu"

# ===================== MODELS =====================
mtcnn = MTCNN(keep_all=True, device=device)
facenet = InceptionResnetV1(pretrained="vggface2").eval().to(device)

# ===================== DATABASE =====================
known_embeddings = np.load("embeddings.npy")
known_names = np.load("names.npy")

if len(known_embeddings) == 0:
    print("❌ Face database rỗng – train trước khi detect")
    exit()

# ===================== UTILS =====================
def cosine_similarity(a, b):
    return np.dot(a, b) / (norm(a) * norm(b))

def similarity_to_conf(sim):
    return max(0, min(100, sim * 100))

# ===================== CAMERA =====================
cap = cv2.VideoCapture(RTSP_URL)
if not cap.isOpened():
    print("❌ Không mở được RTSP")
    exit()

print("✅ FaceNet Access Control đang chạy")

# ===================== MAIN LOOP =====================
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    boxes, _ = mtcnn.detect(rgb)

    h, w, _ = frame.shape
    now = datetime.now().strftime("%H:%M:%S")

    if boxes is not None:
        for box in boxes:
            x1, y1, x2, y2 = map(int, box)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)

            if x2 - x1 < 60 or y2 - y1 < 60:
                continue

            face = rgb[y1:y2, x1:x2]
            face = cv2.resize(face, (160, 160))

            face = torch.tensor(face).permute(2, 0, 1).unsqueeze(0).float()
            face = (face - 127.5) / 128.0
            face = face.to(device)

            with torch.no_grad():
                emb = facenet(face).cpu().numpy()[0]

            sims = [cosine_similarity(emb, e) for e in known_embeddings]
            best_idx = int(np.argmax(sims))
            best_sim = sims[best_idx]
            confidence = similarity_to_conf(best_sim)

            # ===================== DECISION =====================
            if confidence < UNKNOWN_CONF:
                name = "UNKNOWN"
                status = "DENY"
                color = (0, 0, 255)
                verify_counter.clear()
                current_candidate = None

            else:
                name = known_names[best_idx]

                if name != current_candidate:
                    verify_counter.clear()
                    current_candidate = name

                if confidence >= OPEN_CONF:
                    verify_counter[name] = verify_counter.get(name, 0) + 1

                    if verify_counter[name] >= REQUIRED_FRAMES:
                        if time.time() - last_open_time > OPEN_DELAY:
                            print(f"[{now}] 🔓 OPEN | {name} | {confidence:.1f}%")
                            last_open_time = time.time()
                            verify_counter.clear()
                            current_candidate = None
                            # TODO: trigger relay / ESP32 / MQTT

                        status = "OPEN"
                        color = (0, 255, 0)
                    else:
                        status = f"VERIFY {verify_counter[name]}/{REQUIRED_FRAMES}"
                        color = (0, 255, 255)
                else:
                    status = "VERIFY"
                    color = (0, 255, 255)

            # ===================== UI =====================
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                frame,
                f"{name} | {confidence:.1f}% | {status}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

    cv2.imshow("FaceNet Access Control", frame)
    if cv2.waitKey(1) == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
