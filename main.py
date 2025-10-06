# recognize.py
import cv2
import json
import os

trainer_path = "trainer.yml"
labels_path = "labels.json"

if not os.path.exists(trainer_path) or not os.path.exists(labels_path):
    print("[ERROR] Model or labels not found. Train first with train_recognizer.py")
    exit(1)

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read(trainer_path)
with open(labels_path, "r") as f:
    label_map = json.load(f)  # numeric id -> name

import os
from pathlib import Path
import urllib.request

CASCADE_FILENAME = "haarcascade_frontalface_default.xml"
GITHUB_RAW = "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/" + CASCADE_FILENAME

def get_cascade_path():
    try:
        haar_dir = getattr(cv2.data, "haarcascades", None)
        if haar_dir:
            p = Path(haar_dir) / CASCADE_FILENAME
            if p.exists():
                return str(p)
    except Exception:
        pass
    # Try local fallback
    local = Path.cwd() / CASCADE_FILENAME
    if not local.exists():
        print(f"[INFO] Cascade not found locally. Downloading {CASCADE_FILENAME}...")
        urllib.request.urlretrieve(GITHUB_RAW, str(local))
    return str(local)

cascade_path = get_cascade_path()
face_cascade = cv2.CascadeClassifier(cascade_path)

cam = cv2.VideoCapture(0)

print("[INFO] Starting recognition. Press 'q' to quit.")
while True:
    ret, frame = cam.read()
    if not ret:
        break
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(100,100))

    for (x,y,w,h) in faces:
        face_roi = cv2.resize(gray[y:y+h, x:x+w], (200,200))
        label_id, confidence = recognizer.predict(face_roi)  # lower confidence = better
        name = label_map.get(str(label_id), "Unknown")
        # show confidence as % match (approx): higher match => lower distance
        cv2.rectangle(frame, (x,y), (x+w, y+h), (0,255,0), 2)
        text = f"{name} ({confidence:.1f})"
        cv2.putText(frame, text, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

    cv2.imshow("Recognition - Press q to quit", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cam.release()
cv2.destroyAllWindows()
