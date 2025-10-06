# collect.py
import cv2
import os
import sys
import urllib.request
from pathlib import Path

CASCADE_FILENAME = "haarcascade_frontalface_default.xml"
GITHUB_RAW = "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/" + CASCADE_FILENAME

def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)

def find_cascade():
    # 1) try cv2.data.haarcascades (preferred)
    try:
        haar_dir = getattr(cv2.data, "haarcascades", None)
        if haar_dir:
            p = Path(haar_dir) / CASCADE_FILENAME
            if p.exists():
                return str(p)
    except Exception:
        pass

    # 2) try path relative to cv2 package
    try:
        cv2_file = Path(cv2.__file__)
        candidate = cv2_file.parent / "data" / CASCADE_FILENAME
        if candidate.exists():
            return str(candidate)
    except Exception:
        pass

    # 3) check site-packages common location(s)
    common_paths = [
        Path(sys.prefix) / "share" / "opencv4" / "haarcascades" / CASCADE_FILENAME,
        Path(sys.prefix) / "lib" / "python" / "site-packages" / "cv2" / "data" / CASCADE_FILENAME,
        Path(sys.prefix) / "lib" / "site-packages" / "cv2" / "data" / CASCADE_FILENAME
    ]
    for p in common_paths:
        if p.exists():
            return str(p)

    # 4) fallback: local project file
    local = Path.cwd() / CASCADE_FILENAME
    if local.exists():
        return str(local)

    # 5) Not found — attempt download into current working directory
    print(f"[INFO] Cascade not found locally. Downloading {CASCADE_FILENAME} from OpenCV GitHub...")
    try:
        urllib.request.urlretrieve(GITHUB_RAW, str(local))
        if local.exists():
            print(f"[INFO] Downloaded cascade to {local}")
            return str(local)
    except Exception as e:
        print("[ERROR] Failed to download cascade:", e)
    return None

def collect(person_name, output_dir="dataset", samples=40):
    cascade_path = find_cascade()
    if not cascade_path:
        print("[FATAL] Haar cascade file not found and download failed. Exiting.")
        return

    face_cascade = cv2.CascadeClassifier(cascade_path)
    if face_cascade.empty():
        print("[FATAL] Cascade file loaded but classifier is empty. Path:", cascade_path)
        return

    cam = cv2.VideoCapture(0)
    # on macOS sometimes need AVFoundation backend
    if not cam.isOpened():
        try:
            cam.open(0, cv2.CAP_AVFOUNDATION)
        except Exception:
            pass
    if not cam.isOpened():
        print("[FATAL] Cannot open webcam. Check camera permissions and try again.")
        return

    ensure_dir(output_dir)
    person_dir = Path(output_dir) / person_name
    ensure_dir(person_dir)

    count = 0
    print(f"[INFO] Starting capture for '{person_name}'. Press 'q' to quit early.")
    while True:
        ret, frame = cam.read()
        if not ret:
            print("[WARN] Frame not received from camera. Exiting capture loop.")
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80,80))

        for (x,y,w,h) in faces:
            count += 1
            face_img = gray[y:y+h, x:x+w]
            filename = person_dir / f"{person_name}_{count:03d}.jpg"
            cv2.imwrite(str(filename), cv2.resize(face_img, (200,200)))
            cv2.rectangle(frame, (x,y), (x+w, y+h), (0,255,0), 2)

        cv2.putText(frame, f"Captured: {count}/{samples}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)
        cv2.imshow("Capture - Press q to stop", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        if count >= samples:
            break

    cam.release()
    cv2.destroyAllWindows()
    print(f"[INFO] Finished. Collected {count} images for {person_name} in {person_dir}")

if __name__ == "__main__":
    name = input("Enter person name (no spaces): ").strip()
    if not name:
        print("Please enter a non-empty name.")
        sys.exit(1)
    collect(name)
