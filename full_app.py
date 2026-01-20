import tkinter as tk
from tkinter import messagebox
import cv2
import os
import uuid
from PIL import Image, ImageTk
import numpy as np
from keras.models import load_model
from keras.utils import img_to_array
import pickle
import datetime
import csv
import shutil
import mediapipe as mp

# ---------------------- CONFIG -------------------------
REGISTERED_FACES_DIR = "registered_faces"
LBPH_MODEL_PATH = "lbph_model.yml"
ATTENDANCE_CSV = "attendance.csv"
LIVENESS_MODEL = "liveness.h5"
LABEL_ENCODER = "le.pickle"

if not os.path.exists(REGISTERED_FACES_DIR):
    os.makedirs(REGISTERED_FACES_DIR)

# Load models
liveness_model = load_model(LIVENESS_MODEL)
le = pickle.loads(open(LABEL_ENCODER, "rb").read())

mp_face = mp.solutions.face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.55)

TITLE_FONT = ("Helvetica", 18, "bold")
LABEL_FONT = ("Helvetica", 12)
BUTTON_FONT = ("Helvetica", 12, "bold")

# ------------------ LIGHTING FIX FUNCTIONS ------------------

def apply_gamma(image, gamma=1.5):
    invGamma = 1.0 / gamma
    table = np.array([(i / 255.0) ** invGamma * 255 for i in range(256)]).astype("uint8")
    return cv2.LUT(image, table)

def apply_clahe(gray):
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)

def denoise(gray):
    return cv2.fastNlMeansDenoising(gray, None, 8, 7, 21)

# ------------------------------------------------------------

def mediapipe_detect_faces(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = mp_face.process(rgb)
    faces = []

    if results.detections:
        for detection in results.detections:
            b = detection.location_data.relative_bounding_box
            h, w, _ = frame.shape

            x = int(b.xmin * w)
            y = int(b.ymin * h)
            width = int(b.width * w)
            height = int(b.height * h)

            faces.append((x, y, width, height))
    return faces

# ---------------------- GUI HELPERS -------------------------

def center_window(win):
    win.update_idletasks()
    width = win.winfo_width()
    height = win.winfo_height()
    x = (win.winfo_screenwidth() // 2) - (width // 2)
    y = (win.winfo_screenheight() // 2) - (height // 2)
    win.geometry(f'{width}x{height}+{x}+{y}')

# ---------------------- STUDENT REGISTRATION ----------------------

class StudentRegistrationApp:
    def __init__(self, master):
        self.master = master
        master.title("Student Registration")
        master.configure(bg="#f0f0f0")

        title = tk.Label(master, text="Student Registration", font=TITLE_FONT, bg="#f0f0f0", fg="#333")
        title.pack(pady=(15, 10))

        label_frame = tk.Frame(master, bg="#f0f0f0")
        label_frame.pack(padx=20, pady=10, fill="x")

        tk.Label(label_frame, text="Student Name:", font=LABEL_FONT, bg="#f0f0f0").grid(row=0, column=0, sticky="w")
        self.name_entry = tk.Entry(label_frame, font=LABEL_FONT)
        self.name_entry.grid(row=0, column=1, sticky="ew")

        tk.Label(label_frame, text="Student ID:", font=LABEL_FONT, bg="#f0f0f0").grid(row=1, column=0, sticky="w")
        self.id_entry = tk.Entry(label_frame, font=LABEL_FONT)
        self.id_entry.grid(row=1, column=1, sticky="ew")

        label_frame.columnconfigure(1, weight=1)

        self.register_btn = tk.Button(master, text="Register Face", font=BUTTON_FONT, bg="#4caf50", fg="white",
                                      command=self.start_capture)
        self.register_btn.pack(pady=10)

        self.students_listbox = tk.Listbox(master, height=6, font=LABEL_FONT)
        self.students_listbox.pack(padx=20, pady=(10, 5), fill="x")

        self.delete_btn = tk.Button(master, text="Delete Selected Student", font=BUTTON_FONT,
                                    bg="#f44336", fg="white", command=self.delete_selected_student)
        self.delete_btn.pack(pady=(0, 15))

        self.video_label = tk.Label(master, bg="#000")
        self.video_label.pack(padx=20, pady=(0, 20), fill="both", expand=True)

        self.cap = None
        self.capturing = False
        self.count = 0

        self.refresh_students_list()

    # ---------------------------------------

    def refresh_students_list(self):
        self.students_listbox.delete(0, tk.END)
        for folder in os.listdir(REGISTERED_FACES_DIR):
            if os.path.isdir(os.path.join(REGISTERED_FACES_DIR, folder)):
                self.students_listbox.insert(tk.END, folder)

    # ---------------------------------------

    def delete_selected_student(self):
        selected = self.students_listbox.curselection()
        if not selected:
            messagebox.showwarning("Warning", "Select a student.")
            return

        folder = self.students_listbox.get(selected[0])
        path = os.path.join(REGISTERED_FACES_DIR, folder)

        if messagebox.askyesno("Confirm", f"Delete {folder}?"):
            shutil.rmtree(path)
            self.refresh_students_list()
            self.train_lbph_model()

    # ---------------------------------------

    def start_capture(self):
        name = self.name_entry.get().strip()
        sid = self.id_entry.get().strip()

        if not name or not sid:
            messagebox.showerror("Error", "Enter name & ID.")
            return

        self.save_dir = os.path.join(REGISTERED_FACES_DIR, f"{sid}_{name}")
        os.makedirs(self.save_dir, exist_ok=True)

        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        self.capturing = True
        self.count = 0
        self.capture_faces()

    # ---------------------------------------

    def capture_faces(self):
        if not self.capturing or self.count >= 120:
            self.capturing = False
            if self.cap: self.cap.release()
            self.video_label.config(image="")
            self.train_lbph_model()
            messagebox.showinfo("Success", f"Captured {self.count} samples.")
            self.refresh_students_list()
            return

        ret, frame = self.cap.read()
        if ret:
            # Lighting improvements
            frame = apply_gamma(frame, 1.3)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            # ❌ Remove CLAHE & denoise here → LBPH mismatch


            faces = mediapipe_detect_faces(frame)

            if faces:
                x, y, w, h = faces[0]
                face = gray[y:y+h, x:x+w]

                if face.size > 0:
                    face = cv2.resize(face, (100,100))
                    filepath = os.path.join(self.save_dir, f"{uuid.uuid4()}.jpg")
                    cv2.imwrite(filepath, face)
                    self.count += 1

                cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2)

            img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = ImageTk.PhotoImage(Image.fromarray(img))
            self.video_label.imgtk = img
            self.video_label.config(image=img)

        self.master.after(120, self.capture_faces)

    # ---------------------------------------

    def train_lbph_model(self):
        faces, labels = [], []

        for folder in os.listdir(REGISTERED_FACES_DIR):
            path = os.path.join(REGISTERED_FACES_DIR, folder)
            if not os.path.isdir(path): continue

            sid = int(folder.split("_")[0])

            for img_name in os.listdir(path):
                img = cv2.imread(os.path.join(path, img_name), cv2.IMREAD_GRAYSCALE)
                # img = apply_clahe(img)
                img = cv2.resize(img, (100,100))
                faces.append(img)
                labels.append(sid)

        if faces:
            lbph = cv2.face.LBPHFaceRecognizer_create()
            lbph.train(faces, np.array(labels))
            lbph.write(LBPH_MODEL_PATH)
            messagebox.showinfo("LBPH", "Model trained.")

# ===================================================================
#                 TEACHER ATTENDANCE (MEDIAPIPE VERSION)
# ===================================================================

class TeacherAttendanceApp:
    def __init__(self, master):
        self.master = master
        master.title("Teacher Attendance")
        master.configure(bg="#f0f0f0")

        title = tk.Label(master, text="Teacher Attendance", font=TITLE_FONT,
                         bg="#f0f0f0", fg="#333")
        title.pack(pady=15)

        self.start_btn = tk.Button(master, text="Start Attendance",
                                   font=BUTTON_FONT, bg="#2196F3", fg="white",
                                   command=self.start_attendance)
        self.start_btn.pack(pady=10)

        self.save_btn = tk.Button(master, text="Save Attendance",
                                  font=BUTTON_FONT, bg="#4CAF50", fg="white",
                                  state="disabled",
                                  command=self.save_attendance)
        self.save_btn.pack(pady=10)

        self.video_label = tk.Label(master, bg="#000")
        self.video_label.pack(padx=20, pady=20, fill="both", expand=True)

        self.cap = None
        self.running = False
        self.attendance = {}

        self.lbph = None
        self.known_ids = []
        self.known_names = []

        self.load_registered_students()

    # ---------------------------------------------------------

    def load_registered_students(self):
        """Load LBPH model + student list."""
        self.known_ids.clear()
        self.known_names.clear()

        if os.path.exists(LBPH_MODEL_PATH):
            self.lbph = cv2.face.LBPHFaceRecognizer_create()
            self.lbph.read(LBPH_MODEL_PATH)

        for folder in os.listdir(REGISTERED_FACES_DIR):
            if "_" not in folder:
                continue
            sid, name = folder.split("_", 1)
            self.known_ids.append(int(sid))
            self.known_names.append(name)

    # ---------------------------------------------------------

    def start_attendance(self):
        self.attendance = {}
        self.running = True

        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.cap.set(cv2.CAP_PROP_BRIGHTNESS, 160)

        self.save_btn.config(state="normal")
        self.process_frames()

    # ---------------------------------------------------------

    def process_frames(self):
        if not self.running:
            if self.cap:
                self.cap.release()
            self.video_label.config(image="")
            self.save_btn.config(state="disabled")
            return

        ret, frame = self.cap.read()
        if ret:
            orig = frame.copy()

            # Lighting fixes
            frame = apply_gamma(frame, 1.25)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = apply_clahe(gray)
            gray = denoise(gray)

            faces = mediapipe_detect_faces(frame)

            for (x, y, w, h) in faces:
                x = max(0, x); y = max(0, y)

                face_color = orig[y:y+h, x:x+w]

                # ------------------- LIVENESS -------------------
                live_in = cv2.resize(face_color, (32,32))
                live_in = live_in.astype("float") / 255.0
                live_in = img_to_array(live_in)
                live_in = np.expand_dims(live_in, axis=0)

                preds = liveness_model.predict(live_in)[0]
                idx = np.argmax(preds)
                label = le.classes_[idx]

                # ------------------- FACE RECOGNITION -------------------
                pad = int(0.15 * h)  # 15% padding
                x1 = max(0, x - pad)
                y1 = max(0, y - pad)
                x2 = min(orig.shape[1], x + w + pad)
                y2 = min(orig.shape[0], y + h + pad)

                face_gray = cv2.cvtColor(orig[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
                face_gray = cv2.resize(face_gray, (100,100))



                if label == "real" and self.lbph is not None:
                    sid_pred, conf = self.lbph.predict(face_gray)

                    if conf < 80 and sid_pred in self.known_ids:
                        name = self.known_names[self.known_ids.index(sid_pred)]
                        status = f"{name} (Real)"
                        color = (0,255,0)

                        # Save attendance entry once
                        if sid_pred not in self.attendance:
                            timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                            self.attendance[sid_pred] = (name, timestamp)
                    else:
                        status = "Unknown (Real)"
                        color = (0,0,255)

                else:
                    status = "Spoof Detected"
                    color = (0,0,255)

                cv2.rectangle(orig, (x,y), (x+w,y+h), color, 2)
                cv2.putText(orig, status, (x, y-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            # Display
            img = cv2.cvtColor(orig, cv2.COLOR_BGR2RGB)
            img = ImageTk.PhotoImage(Image.fromarray(img))
            self.video_label.imgtk = img
            self.video_label.config(image=img)

        self.master.after(100, self.process_frames)

    # ---------------------------------------------------------

    def save_attendance(self):
        if not self.attendance:
            messagebox.showinfo("No Attendance", "No student detected.")
            return

        with open(ATTENDANCE_CSV, "a", newline='') as f:
            writer = csv.writer(f)
            for sid, (name, time) in self.attendance.items():
                writer.writerow([sid, name, time])

        messagebox.showinfo("Saved", "Attendance recorded.")
        self.running = False
        if self.cap:
            self.cap.release()
        self.video_label.config(image="")
        self.save_btn.config(state="disabled")

# ===================================================================
#                          MAIN APP
# ===================================================================

class MainApp:
    def __init__(self, master):
        self.master = master
        master.title("Face Liveness Attendance System")
        master.configure(bg="#f0f0f0")

        tk.Label(master, text="Select Mode", font=TITLE_FONT,
                 bg="#f0f0f0", fg="#333").pack(pady=15)

        tk.Button(master, text="Student Registration", font=BUTTON_FONT,
                  bg="#4CAF50", fg="white",
                  command=self.open_registration).pack(pady=10, ipadx=10)

        tk.Button(master, text="Teacher Attendance", font=BUTTON_FONT,
                  bg="#2196F3", fg="white",
                  command=self.open_attendance).pack(pady=10, ipadx=10)

    def open_registration(self):
        top = tk.Toplevel()
        StudentRegistrationApp(top)
        center_window(top)

    def open_attendance(self):
        top = tk.Toplevel()
        TeacherAttendanceApp(top)
        center_window(top)

# ===================================================================
#                            RUN APP
# ===================================================================

if __name__ == "__main__":
    root = tk.Tk()
    root.geometry("500x650")
    MainApp(root)
    root.mainloop()
