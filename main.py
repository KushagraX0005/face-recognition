import os
import cv2
import numpy as np
from deepface import DeepFace
import threading

# === Configuration ===
dataset_path = os.path.join(os.path.dirname(__file__), "face-dataset")
model_name = "Facenet512"
threshold = 10  # You can lower this to 0.9–1.2 if needed
frame_check_interval = 30

# === Load Face Detection Model ===
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# === Load reference embeddings ===
print("[INFO] Loading reference images...")
reference_embeddings = []

for person_name in os.listdir(dataset_path):
    person_folder = os.path.join(dataset_path, person_name)
    if not os.path.isdir(person_folder):
        continue
    for img_name in os.listdir(person_folder):
        img_path = os.path.join(person_folder, img_name)
        try:
            embedding = DeepFace.represent(
                img_path=img_path,
                model_name=model_name,
                enforce_detection=False
            )[0]["embedding"]
            reference_embeddings.append((person_name, embedding))
        except Exception as e:
            print(f"[WARNING] Failed to process {img_path}: {e}")

print(f"[INFO] Loaded {len(reference_embeddings)} reference images.")

# === Initialize webcam ===
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# === Global State ===
counter = 0
results = []

# === Distance function ===
def euclidean_distance(a, b):
    return np.linalg.norm(np.array(a) - np.array(b))

# === Face recognition thread ===
def check_faces(frame):
    global results
    results = []

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    detected_faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in detected_faces:
        face_img = frame[y:y + h, x:x + w]
        try:
            embedding = DeepFace.represent(
                img_path=face_img,
                model_name=model_name,
                enforce_detection=False
            )[0]["embedding"]

            min_dist = float('inf')
            identity = "Unknown"

            for name, ref_emb in reference_embeddings:
                dist = euclidean_distance(embedding, ref_emb)
                if dist < min_dist and dist < threshold:
                    min_dist = dist
                    identity = name

            results.append((x, y, w, h, identity))
        except Exception as e:
            print(f"[ERROR] Embedding error: {e}")

# === Main loop ===
while True:
    ret, frame = cap.read()
    if not ret:
        break

    if counter % frame_check_interval == 0:
        threading.Thread(target=check_faces, args=(frame.copy(),)).start()
    counter += 1

    for x, y, w, h, name in results:
        color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(frame, name, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

    cv2.imshow("Face Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
