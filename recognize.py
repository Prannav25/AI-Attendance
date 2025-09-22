import cv2
import face_recognition
import pickle
import os
import pandas as pd
from datetime import datetime
import numpy as np
import requests
import time 

# --- Paths ---
DATA_DIR = os.path.join("..", "data")
ENCODED_FILE = os.path.join(DATA_DIR, "processed", "encodings.pkl")
STUDENT_CSV_FILE = os.path.join(DATA_DIR, "students.csv")
LOGS_PATH = os.path.join("..", "logs")
os.makedirs(LOGS_PATH, exist_ok=True)

# --- n8n Webhook Configuration ---
N8N_WEBHOOK_URL = "https://attendanceai.app.n8n.cloud/webhook/6be8cc78-11de-40fe-b6e3-50564381ddea" # <-- IMPORTANT: PASTE YOUR URL HERE

def send_n8n_notification(roll_number, name, email):
    """Formats data and sends a POST request to the n8n webhook."""
    if not N8N_WEBHOOK_URL or "YOUR_N8N" in N8N_WEBHOOK_URL:
        print("[WARNING] n8n webhook URL is not set. Skipping notification.")
        return
    headers = {'Content-Type': 'application/json'}
    payload = {'roll_number': roll_number, 'name': name, 'email': email}
    try:
        response = requests.post(N8N_WEBHOOK_URL, json=payload, headers=headers)
        if response.status_code == 200:
            print(f"[INFO] Successfully sent notification to n8n for {name}.")
        else:
            print(f"[ERROR] Failed to send notification. Status: {response.status_code}")
    except requests.exceptions.RequestException as e:
        print(f"[ERROR] Could not send notification: {e}")

# --- Load Data ---
print("[INFO] Loading encodings and student data...")
with open(ENCODED_FILE, "rb") as f:
    data = pickle.load(f)
known_encodings = data["encodings"]
known_roll_numbers = data["roll_numbers"]
student_df = pd.read_csv(STUDENT_CSV_FILE, dtype={'Roll Number': str})
student_data = student_df.set_index('Roll Number').to_dict('index')

# --- Prepare Attendance Log ---
today = datetime.now().strftime("%Y-%m-%d")
attendance_file = os.path.join(LOGS_PATH, f"attendance_{today}.csv")
ATTENDANCE_COLS = ["Roll Number", "Name", "Email", "Time"]
try:
    attendance_df = pd.read_csv(attendance_file, dtype={'Roll Number': str})
except (FileNotFoundError, pd.errors.EmptyDataError):
    attendance_df = pd.DataFrame(columns=ATTENDANCE_COLS)
already_marked = set(attendance_df["Roll Number"])

# --- Start Webcam and Initialize Timer Variables ---
cap = cv2.VideoCapture(0)
print("[INFO] Starting video stream...")
face_recognized_time = None
RECOGNITION_WAIT_TIME = 7 

while True:
    ret, frame = cap.read()
    if not ret: break

    rgb_small = cv2.cvtColor(cv2.resize(frame, (0, 0), fx=0.25, fy=0.25), cv2.COLOR_BGR2RGB)
    boxes = face_recognition.face_locations(rgb_small)
    encodings = face_recognition.face_encodings(rgb_small, boxes)

    for encoding, box in zip(encodings, boxes):
        face_distances = face_recognition.face_distance(known_encodings, encoding)
        best_match_index = np.argmin(face_distances)
        name, roll_number = "Unknown", "Unknown"

        if face_distances[best_match_index] < 0.5:
            roll_number = str(known_roll_numbers[best_match_index])
            if roll_number in student_data:
                name = student_data[roll_number]['Name']
                email = student_data[roll_number]['Email']
                
                if roll_number not in already_marked:
                    if face_recognized_time is None:
                        face_recognized_time = time.time()
                    
                    time_str = datetime.now().strftime("%H:%M:%S")
                    new_entry = pd.DataFrame([[roll_number, name, email, time_str]], columns=ATTENDANCE_COLS)
                    attendance_df = pd.concat([attendance_df, new_entry], ignore_index=True)
                    already_marked.add(roll_number)
                    print(f"[INFO] Attendance marked for {name} ({roll_number})")
                    
                    # --- THIS LINE IS THE FIX ---
                    send_n8n_notification(roll_number, name, email)

        top, right, bottom, left = [v * 4 for v in box]
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
        cv2.putText(frame, name, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    if face_recognized_time is not None:
        elapsed_time = time.time() - face_recognized_time
        msg = f"Attendance Marked! Closing in {RECOGNITION_WAIT_TIME - int(elapsed_time)}s"
        cv2.putText(frame, msg, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        if elapsed_time > RECOGNITION_WAIT_TIME:
            print("[INFO] Time elapsed. Closing window.")
            break

    cv2.imshow("Attendance System", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

# --- Save and Cleanup ---
if not attendance_df.empty:
    attendance_df.to_csv(attendance_file, index=False)
    print(f"[INFO] Attendance saved to {attendance_file}")

cap.release()
cv2.destroyAllWindows()
print("[INFO] Session ended.")