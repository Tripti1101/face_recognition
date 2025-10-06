# train_recognizer.py
import os
import cv2
import numpy as np

dataset_path = "dataset"
trainer_path = "trainer.yml"

def get_images_and_labels(path):
    face_samples = []
    ids = []
    label_map = {}     # name -> numeric id
    next_id = 0

    for person_name in sorted(os.listdir(path)):
        person_dir = os.path.join(path, person_name)
        if not os.path.isdir(person_dir):
            continue
        label_map[next_id] = person_name
        for image_name in os.listdir(person_dir):
            img_path = os.path.join(person_dir, image_name)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            face_resized = cv2.resize(img, (200,200))
            face_samples.append(face_resized)
            ids.append(next_id)
        next_id += 1

    return face_samples, ids, label_map

if __name__ == "__main__":
    print("[INFO] Preparing training data...")
    faces, ids, label_map = get_images_and_labels(dataset_path)
    if len(faces) == 0:
        print("[ERROR] No training images found in dataset/. Run collect_faces.py first.")
        exit(1)

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(faces, np.array(ids))
    recognizer.write(trainer_path)
    # Save label map
    import json
    with open("labels.json", "w") as f:
        json.dump(label_map, f)
    print(f"[INFO] Training complete. Model saved to {trainer_path}. Labels saved to labels.json")
