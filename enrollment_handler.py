import cv2
import os
import pandas as pd

# --- Paths ---
DATA_DIR = os.path.join("..", "data")
IMAGES_DIR = os.path.join(DATA_DIR, "images")
STUDENT_CSV_FILE = os.path.join(DATA_DIR, "students.csv")

def enroll_student(roll_number, name, email):
    """Handles the full enrollment process: saves details and captures images."""
    try:
        df = pd.read_csv(STUDENT_CSV_FILE)
    except FileNotFoundError:
        df = pd.DataFrame(columns=["Roll Number", "Name", "Email"])
    if roll_number in df["Roll Number"].values:
        print(f"Roll Number {roll_number} already exists.")
        return "Error: Roll Number exists."
    
    new_student = pd.DataFrame([[roll_number, name, email]], columns=["Roll Number", "Name", "Email"])
    df = pd.concat([df, new_student], ignore_index=True)
    df.to_csv(STUDENT_CSV_FILE, index=False)
    print(f"New student {name} added to CSV.")

    person_path = os.path.join(IMAGES_DIR, roll_number)
    os.makedirs(person_path, exist_ok=True)
    cap = cv2.VideoCapture(0)
    count = 0
    print("Starting image capture...")
    while count < 30:
        ret, frame = cap.read()
        if not ret: break
        cv2.putText(frame, f"Capturing for: {name}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(frame, f"Image {count+1}/30", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, "Press 'q' to close", (frame.shape[1] - 180, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.imshow(f"Enrollment Capture - Roll {roll_number}", frame)
        img_name = os.path.join(person_path, f"{roll_number}_{count}.jpg")
        cv2.imwrite(img_name, frame)
        count += 1
        if cv2.waitKey(200) & 0xFF == ord('q'): break
    cap.release(), cv2.destroyAllWindows(), print("Image capture completed.")
    return "Success"