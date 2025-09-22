# capture_images.py (Corrected for Email)
import cv2
import os
import pandas as pd

DATA_DIR = os.path.join("..", "data")
IMAGES_DIR = os.path.join(DATA_DIR, "images")
os.makedirs(IMAGES_DIR, exist_ok=True)

STUDENT_CSV_FILE = os.path.join(DATA_DIR, "students.csv")

print("--- New Student Enrollment ---")

try:
    df = pd.read_csv(STUDENT_CSV_FILE)
except FileNotFoundError:
    df = pd.DataFrame(columns=["Roll Number", "Name", "Email"]) # Creates with "Email"

roll_number = input("Enter Roll Number: ").strip()

if roll_number in df["Roll Number"].values:
    student_name = df.loc[df["Roll Number"] == roll_number, "Name"].iloc[0]
    print(f"Roll Number {roll_number} ({student_name}) already exists.")
else:
    student_name = input("Enter Full Name: ").strip()
    email = input("Enter Email Address: ").strip() # Asks for "Email"
    
    new_student = pd.DataFrame(
        [[roll_number, student_name, email]],
        columns=["Roll Number", "Name", "Email"] # Uses "Email"
    )
    df = pd.concat([df, new_student], ignore_index=True)
    df.to_csv(STUDENT_CSV_FILE, index=False)
    print(f"New student {student_name} added successfully.")

person_path = os.path.join(IMAGES_DIR, roll_number)
os.makedirs(person_path, exist_ok=True)

cap = cv2.VideoCapture(0)
count = 0

print("Capturing images...")
while count < 30:
    ret, frame = cap.read()
    if not ret: break

    cv2.putText(frame, f"Capturing for: {student_name}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(frame, f"Image count: {count+1}/30", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.imshow(f"Capturing - Roll {roll_number}", frame)

    img_name = os.path.join(person_path, f"{roll_number}_{count}.jpg")
    cv2.imwrite(img_name, frame)
    
    count += 1
    if cv2.waitKey(200) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()
print("Image capture completed.")