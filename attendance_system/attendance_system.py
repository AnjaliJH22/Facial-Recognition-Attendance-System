import cv2
import face_recognition
import numpy as np
import csv
from datetime import datetime
import os

marked_today = set()
# Camera setup
video = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not video.isOpened():
    print("❌ Error: Camera not accessible")
    exit()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def load_encoding(image_name):
    path = os.path.join(BASE_DIR, image_name)

    if not os.path.exists(path):
        raise Exception(f"Image not found: {image_name}")

    image = face_recognition.load_image_file(path)
    encodings = face_recognition.face_encodings(image)

    if len(encodings) == 0:
        raise Exception(f"No face found in {image_name}")

    return encodings[0]

# Load faces
known_face_encoding = [
    load_encoding('urvi.jpg'),
    load_encoding('anjali.jpg'),
    load_encoding('urja.jpg'),
    load_encoding('riddhi.jpg'),
    load_encoding('nensi.jpg')
]

known_faces_names = ['urvi', 'anjali', 'urja', 'riddhi', 'nensi']
students = known_faces_names.copy()

# CSV setup
current_date = datetime.now().strftime('%Y-%m-%d')
filename = os.path.join(BASE_DIR, f"{current_date}.csv")
print("File will be saved at:", filename)

if not os.path.exists(filename):
    with open(filename, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Name', 'Time'])


print("✅ Attendance system started... Press 'q' to exit.")

while True:
    ret, frame = video.read()

    if not ret or frame is None:
        print("❌ Failed to grab frame")
        break

    small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
    rgb_small_frame = small_frame[:, :, ::-1]
    rgb_small_frame = np.ascontiguousarray(rgb_small_frame, dtype=np.uint8)

    # Detect faces
    face_locations = face_recognition.face_locations(rgb_small_frame)

    face_encodings = []
    if len(face_locations) > 0:
        try:
            face_encodings = face_recognition.face_encodings(
                rgb_small_frame,
                face_locations,
                num_jitters=2   # ✅ improves accuracy
            )
        except Exception as e:
            print("⚠️ Encoding error:", e)
            continue

    face_names = []

    for face_encoding in face_encodings:
        matches = face_recognition.compare_faces(known_face_encoding, face_encoding)
        face_distance = face_recognition.face_distance(known_face_encoding, face_encoding)

        best_match_index = np.argmin(face_distance)

        tolerance = 0.5
        name = "Unknown"

        # ✅ Debug print INSIDE loop (safe)
        if len(face_distance) > 0:
            print("Distance:", face_distance[best_match_index])

        if matches[best_match_index] and face_distance[best_match_index] < tolerance:
            name = known_faces_names[best_match_index]

        face_names.append(name)

        # Mark attendance
        if name != "Unknown" and name not in marked_today:
            marked_today.add(name)

            print(f"Saving: {name}")
            current_time = datetime.now().strftime('%H:%M:%S')

            with open(filename, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([name, current_time])

            print("Written:", name)

    # Draw boxes
    for (top, right, bottom, left), name in zip(face_locations, face_names):
        top *= 4
        right *= 4
        bottom *= 4
        left *= 4

        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
        cv2.rectangle(frame, (left, bottom - 35), (right, bottom), (0, 255, 0), cv2.FILLED)
        confidence = 0
        
        if len(face_distance) > 0:
            confidence = 1 - face_distance[best_match_index]
        
        label = f"{name} ({confidence:.2f})"

        cv2.putText(frame, label, (left + 6, bottom - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

    cv2.imshow('Attendance System', frame)

    # Exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

video.release()
cv2.destroyAllWindows()
