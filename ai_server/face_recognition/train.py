import os
import cv2
import numpy as np
import torch
from facenet_pytorch import InceptionResnetV1

DATASET = "dataset"

facenet = InceptionResnetV1(pretrained="vggface2").eval()

embeddings = []
names = []

for person in os.listdir(DATASET):
    person_path = os.path.join(DATASET, person)
    if not os.path.isdir(person_path):
        continue

    for img_name in os.listdir(person_path):
        img_path = os.path.join(person_path, img_name)
        img = cv2.imread(img_path)
        if img is None:
            continue

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (160, 160))

        face = torch.tensor(img).permute(2, 0, 1).unsqueeze(0).float()
        face = (face - 127.5) / 128.0

        with torch.no_grad():
            emb = facenet(face).numpy()[0]

        embeddings.append(emb)
        names.append(person)

embeddings = np.array(embeddings)
names = np.array(names)

np.save("embeddings.npy", embeddings)
np.save("names.npy", names)

print("✅ Train xong FaceNet database")
print("Embeddings shape:", embeddings.shape)
