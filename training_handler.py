import os
import cv2
import face_recognition
import pickle

def train_model():
    """Reads all captured images and creates the encodings.pkl file."""
    print("[INFO] Training model from images...")
    RAW_DATA_PATH = os.path.join("..", "data", "images")
    PROCESSED_PATH = os.path.join("..", "data", "processed")
    os.makedirs(PROCESSED_PATH, exist_ok=True)
    ENCODED_FILE = os.path.join(PROCESSED_PATH, "encodings.pkl")

    known_encodings = []
    known_roll_numbers = []

    for roll_number in os.listdir(RAW_DATA_PATH):
        person_folder = os.path.join(RAW_DATA_PATH, roll_number)
        if not os.path.isdir(person_folder):
            continue
        
        for image_file in os.listdir(person_folder):
            image_path = os.path.join(person_folder, image_file)
            image = cv2.imread(image_path)
            if image is None:
                continue
            
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            boxes = face_recognition.face_locations(rgb, model="hog")
            encodings = face_recognition.face_encodings(rgb, boxes)

            for encoding in encodings:
                known_encodings.append(encoding)
                known_roll_numbers.append(roll_number)

    with open(ENCODED_FILE, "wb") as f:
        pickle.dump({"encodings": known_encodings, "roll_numbers": known_roll_numbers}, f)

    print(f"[INFO] Training complete. Encodings saved to {ENCODED_FILE}")