import customtkinter as ctk
import os
import cv2
import face_recognition
import pickle
import pandas as pd
from datetime import datetime
import numpy as np
import requests
import time
import threading
from enrollment_handler import enroll_student
from training_handler import train_model

# --- Configuration ---
AUTHORIZED_USERS = {"admin@gmail.com": "admin123"}
WATERMARK_TEXT = "Developed by Prannav"
N8N_WEBHOOK_URL = "https://attendanceai.app.n8n.cloud/webhook/6be8cc78-11de-40fe-b6e3-50564381ddea"

# =============================================================================
#  NOTIFICATION FUNCTION
# =============================================================================
def send_n8n_notification(roll_number, name, email):
    if not N8N_WEBHOOK_URL or "YOUR_N8N" in N8N_WEBHOOK_URL:
        print("[WARNING] n8n webhook URL is not set.")
        return
    headers = {'Content-Type': 'application/json'}
    payload = {'roll_number': roll_number, 'name': name, 'email': email}
    try:
        response = requests.post(N8N_WEBHOOK_URL, json=payload, headers=headers)
        if response.status_code == 200:
            print(f"[INFO] Successfully sent notification for {name}.")
        else:
            print(f"[ERROR] Failed to send notification. Status: {response.status_code}")
    except requests.exceptions.RequestException as e:
        print(f"[ERROR] Could not send notification: {e}")

# =============================================================================
#  LOGIN WINDOW CLASS
# =============================================================================
class LoginWindow(ctk.CTkToplevel):
    def __init__(self, master):
        super().__init__(master)
        self.main_app = master
        self.title("Admin Login")
        self.geometry("350x250")
        self.transient(master)
        self.grab_set()

        ctk.CTkLabel(self, text="Admin Login", font=ctk.CTkFont(size=18, weight="bold")).pack(pady=20)
        ctk.CTkLabel(self, text="Email:").pack()
        self.email_entry = ctk.CTkEntry(self, width=200)
        self.email_entry.pack()
        ctk.CTkLabel(self, text="Password:").pack(pady=(10, 0))
        self.password_entry = ctk.CTkEntry(self, width=200, show="*")
        self.password_entry.pack()
        self.login_button = ctk.CTkButton(self, text="Login", command=self.attempt_login)
        self.login_button.pack(pady=20)
        self.error_label = ctk.CTkLabel(self, text="", text_color="red")
        self.error_label.pack()
        ctk.CTkLabel(self, text=WATERMARK_TEXT, font=ctk.CTkFont(size=10)).pack(side="bottom", pady=5)

    def attempt_login(self):
        email = self.email_entry.get()
        password = self.password_entry.get()
        if email in AUTHORIZED_USERS and AUTHORIZED_USERS[email] == password:
            self.main_app.is_admin_logged_in = True
            self.destroy()
            self.main_app.setup_ui()
        else:
            self.error_label.configure(text="Invalid email or password.")

# =============================================================================
#  MAIN APPLICATION CLASS
# =============================================================================
class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("AI Attendance System")
        self.geometry("450x300")
        ctk.set_appearance_mode("dark")
        self.is_admin_logged_in = False
        self.enrollment_window = None
        self.main_frame = ctk.CTkFrame(self)
        self.main_frame.pack(pady=20, padx=20, fill="both", expand=True)
        self.setup_ui()
        ctk.CTkLabel(self, text=WATERMARK_TEXT, font=ctk.CTkFont(size=10)).pack(side="bottom", pady=5)

    def setup_ui(self):
        for widget in self.main_frame.winfo_children(): widget.destroy()
        if not self.is_admin_logged_in:
            login_text, login_command = "Admin Login", self.open_login_window
        else:
            login_text, login_command = "Logout", self.logout
        admin_button = ctk.CTkButton(self.main_frame, text=login_text, width=100, command=login_command)
        admin_button.place(relx=1.0, rely=0.0, x=-10, y=10, anchor="ne")
        title_label = ctk.CTkLabel(self.main_frame, text="AI Attendance System", font=ctk.CTkFont(size=20, weight="bold"))
        title_label.pack(pady=(40, 20))
        start_button = ctk.CTkButton(self.main_frame, text="Start Attendance", height=40, command=self.start_attendance_callback)
        start_button.pack(pady=10, padx=20, fill="x")
        if self.is_admin_logged_in:
            enroll_button = ctk.CTkButton(self.main_frame, text="Enroll New Student", height=40, command=self.open_enrollment_window)
            enroll_button.pack(pady=10, padx=20, fill="x")

    def open_login_window(self):
        LoginWindow(self)

    def logout(self):
        self.is_admin_logged_in = False
        self.setup_ui()

    def start_attendance_callback(self):
        self.iconify()
        self.after(200, self.launch_recognition_thread)

    def launch_recognition_thread(self):
        recognition_thread = threading.Thread(target=self.run_recognition_logic, daemon=True)
        recognition_thread.start()
        self.check_if_thread_is_done(recognition_thread)

    def check_if_thread_is_done(self, thread):
        if thread.is_alive():
            self.after(100, lambda: self.check_if_thread_is_done(thread))
        else:
            self.deiconify()

    def run_recognition_logic(self):
        print("[INFO] Loading encodings and student data...")
        DATA_DIR = os.path.join("..", "data")
        ENCODED_FILE = os.path.join(DATA_DIR, "processed", "encodings.pkl")
        STUDENT_CSV_FILE = os.path.join(DATA_DIR, "students.csv")
        LOGS_PATH = os.path.join("..", "logs")
        with open(ENCODED_FILE, "rb") as f: data = pickle.load(f)
        known_encodings, known_roll_numbers = data["encodings"], data["roll_numbers"]
        student_df = pd.read_csv(STUDENT_CSV_FILE, dtype={'Roll Number': str})
        student_data = student_df.set_index('Roll Number').to_dict('index')
        today = datetime.now().strftime("%Y-%m-%d")
        attendance_file = os.path.join(LOGS_PATH, f"attendance_{today}.csv")
        ATTENDANCE_COLS = ["Roll Number", "Name", "Email", "Time"]
        try:
            attendance_df = pd.read_csv(attendance_file, dtype={'Roll Number': str})
        except (FileNotFoundError, pd.errors.EmptyDataError):
            attendance_df = pd.DataFrame(columns=ATTENDANCE_COLS)
        already_marked = set(attendance_df["Roll Number"])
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
            name_to_display = "Unknown"
            for encoding, box in zip(encodings, boxes):
                face_distances = face_recognition.face_distance(known_encodings, encoding)
                best_match_index = np.argmin(face_distances)
                name, roll_number = "Unknown", "Unknown"
                if face_distances[best_match_index] < 0.5:
                    roll_number = str(known_roll_numbers[best_match_index])
                    if roll_number in student_data:
                        name, email = student_data[roll_number]['Name'], student_data[roll_number]['Email']
                        name_to_display = name
                        if roll_number not in already_marked:
                            if face_recognized_time is None: face_recognized_time = time.time()
                            time_str = datetime.now().strftime("%H:%M:%S")
                            new_entry = pd.DataFrame([[roll_number, name, email, time_str]], columns=ATTENDANCE_COLS)
                            attendance_df = pd.concat([attendance_df, new_entry], ignore_index=True)
                            already_marked.add(roll_number)
                            print(f"[INFO] Attendance marked for {name} ({roll_number})")
                            send_n8n_notification(roll_number, name, email)
                top, right, bottom, left = [v * 4 for v in box] if boxes else (0,0,0,0)
                cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
                cv2.putText(frame, name_to_display, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            if face_recognized_time is not None:
                elapsed_time = time.time() - face_recognized_time
                msg = f"Marked! Closing in {RECOGNITION_WAIT_TIME - int(elapsed_time)}s"
                cv2.putText(frame, msg, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                if elapsed_time > RECOGNITION_WAIT_TIME: break
            cv2.imshow("Attendance System", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'): break
        if not attendance_df.empty:
            attendance_df.to_csv(attendance_file, index=False)
            print(f"[INFO] Attendance saved to {attendance_file}")
        cap.release(), cv2.destroyAllWindows(), print("[INFO] Session ended.")

    def open_enrollment_window(self):
        if self.enrollment_window is None or not self.enrollment_window.winfo_exists():
            self.enrollment_window = ctk.CTkToplevel(self)
            self.enrollment_window.title("Enroll New Student")
            self.enrollment_window.geometry("400x300")
            self.enrollment_window.transient(self), self.enrollment_window.grab_set()
            ctk.CTkLabel(self.enrollment_window, text="Roll Number:").pack(pady=(10,0))
            self.roll_entry = ctk.CTkEntry(self.enrollment_window, width=200)
            self.roll_entry.pack()
            ctk.CTkLabel(self.enrollment_window, text="Full Name:").pack(pady=(10,0))
            self.name_entry = ctk.CTkEntry(self.enrollment_window, width=200)
            self.name_entry.pack()
            ctk.CTkLabel(self.enrollment_window, text="Email Address:").pack(pady=(10,0))
            self.email_entry = ctk.CTkEntry(self.enrollment_window, width=200)
            self.email_entry.pack()
            submit_button = ctk.CTkButton(self.enrollment_window, text="Submit and Capture Images", command=self.submit_enrollment)
            submit_button.pack(pady=20)
            ctk.CTkLabel(self.enrollment_window, text=WATERMARK_TEXT, font=ctk.CTkFont(size=10)).pack(side="bottom", pady=5)
        else:
            self.enrollment_window.focus()

    def submit_enrollment(self):
        roll_number, name, email = self.roll_entry.get(), self.name_entry.get(), self.email_entry.get()
        if roll_number and name and email:
            self.iconify()
            result = enroll_student(roll_number, name, email)
            self.deiconify()
            if result == "Success":
                print("Re-training model...")
                train_model()
                print("Model re-trained.")
            self.enrollment_window.destroy()

# --- Run the application ---
if __name__ == "__main__":
    app = App()
    app.mainloop()