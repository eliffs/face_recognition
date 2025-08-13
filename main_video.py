import cv2
from simple_facerec import SimpleFacerec
from deepface import DeepFace
import face_recognition
import os

unknown_save_path = "images/unknown_faces"
os.makedirs(unknown_save_path, exist_ok=True)

unknown_encodings = []
unknown_counter = 0

def predict_gender_with_deepface(face_img):
    try:
        analysis = DeepFace.analyze(face_img, actions=['gender'], enforce_detection=False)
        if isinstance(analysis[0]['gender'], dict):
            gender_scores = analysis[0]['gender']
            gender = max(gender_scores, key=gender_scores.get)
        else:
            gender = analysis[0]['gender']
        return gender
    except:
        return "Unknown"

sfr = SimpleFacerec()
sfr.load_encoding_images("images/")

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    face_locations, face_names = sfr.detect_known_faces(frame)

    for face_loc, name in zip(face_locations, face_names):
        y1, x2, y2, x1 = face_loc
        face_img = frame[y1:y2, x1:x2]

        gender = predict_gender_with_deepface(face_img)

        label = f"{name}, {gender}"
        cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_DUPLEX, 1, (0, 0, 200), 2)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 200), 4)

        if name == "Unknown":
            try:
                rgb_face = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
                encodings = face_recognition.face_encodings(rgb_face)
                if len(encodings) > 0:
                    new_encoding = encodings[0]

                    matches = face_recognition.compare_faces(unknown_encodings, new_encoding, tolerance=0.6)

                    if not any(matches):
                        unknown_counter += 1
                        filename = f"unknown_{unknown_counter:03}.jpg"
                        filepath = os.path.join(unknown_save_path, filename)
                        cv2.imwrite(filepath, face_img)
                        unknown_encodings.append(new_encoding)
                        print(f"[+] Yeni unknown yüz kaydedildi: {filename}")
            except Exception as e:
                print(f"[!] Encoding hatası: {e}")

    cv2.imshow("Frame", frame)

    if cv2.waitKey(1) == 27:  # ESC tuşu
        break

cap.release()
cv2.destroyAllWindows()
