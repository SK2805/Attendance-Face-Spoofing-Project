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
import pandas as pd  # required for writing excel

REGISTERED_FACES_DIR = "registered_faces"
LBPH_MODEL_PATH = "lbph_model.yml"
ATTENDANCE_CSV = "attendance.csv"
LIVENESS_MODEL = "liveness.h5"
LABEL_ENCODER = "le.pickle"

if not os.path.exists(REGISTERED_FACES_DIR):
    os.makedirs(REGISTERED_FACES_DIR)

liveness_model = load_model("liveness.h5")
le = pickle.loads(open(LABEL_ENCODER, "rb").read())

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Keep your original fonts (logic unchanged)
TITLE_FONT = ("Helvetica", 18, "bold")
LABEL_FONT = ("Helvetica", 12)
BUTTON_FONT = ("Helvetica", 12, "bold")

# Dashboard style colors (UI-only)
BG_COLOR = "#f6f8fa"
CARD_COLOR = "#ffffff"
ACCENT_COLOR = "#1976D2"
POSITIVE_COLOR = "#4caf50"
NEGATIVE_COLOR = "#f44336"
TEXT_COLOR = "#222222"
BADGE_OK = "#4caf50"
BADGE_WARN = "#f44336"

def remove_overlaps(faces, overlapThresh=0.7):
    if len(faces) == 0:
        return []
    boxes = np.array(faces)
    pick = []
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = x1 + boxes[:, 2]
    y2 = y1 + boxes[:, 3]
    area = (x2 - x1) * (y2 - y1)
    idxs = np.argsort(y2)
    while len(idxs) > 0:
        last = idxs[-1]
        pick.append(last)
        suppress = [len(idxs) - 1]
        for pos in range(len(idxs) - 1):
            i = idxs[pos]
            xx1 = max(x1[last], x1[i])
            yy1 = max(y1[last], y1[i])
            xx2 = min(x2[last], x2[i])
            yy2 = min(y2[last], y2[i])
            w = max(0, xx2 - xx1)
            h = max(0, yy2 - yy1)
            overlap = float(w * h) / area[i]
            if overlap > overlapThresh:
                suppress.append(pos)
        idxs = np.delete(idxs, suppress)
    return boxes[pick].astype(int)

def center_window(win):
    win.update_idletasks()  # Update "requested size" from geometry manager
    
    width = win.winfo_width()
    height = win.winfo_height()
    x = (win.winfo_screenwidth() // 2) - (width // 2)
    y = (win.winfo_screenheight() // 2) - (height // 2)
    
    win.geometry(f'{width}x{height}+{x}+{y}')

class StudentRegistrationApp:
    def __init__(self, master):
        self.master = master
        master.title("Student Registration")
        master.configure(bg="#f0f0f0")

        title = tk.Label(master, text="Student Registration", font=TITLE_FONT, bg="#f0f0f0", fg="#333")
        title.pack(pady=(15, 10))

        label_frame = tk.Frame(master, bg="#f0f0f0")
        label_frame.pack(padx=20, pady=10, fill="x")

        tk.Label(label_frame, text="Student Name:", font=LABEL_FONT, bg="#f0f0f0").grid(row=0, column=0, sticky="w", pady=8)
        self.name_entry = tk.Entry(label_frame, font=LABEL_FONT)
        self.name_entry.grid(row=0, column=1, sticky="ew", pady=8, padx=(10, 0))

        tk.Label(label_frame, text="Student ID:", font=LABEL_FONT, bg="#f0f0f0").grid(row=1, column=0, sticky="w", pady=8)
        self.id_entry = tk.Entry(label_frame, font=LABEL_FONT)
        self.id_entry.grid(row=1, column=1, sticky="ew", pady=8, padx=(10, 0))

        label_frame.columnconfigure(1, weight=1)

        self.register_btn = tk.Button(master, text="Register Face", font=BUTTON_FONT, bg="#4caf50", fg="white",
                                      activebackground="#45a049", cursor="hand2", command=self.start_capture)
        self.register_btn.pack(pady=(5, 10), ipadx=10, ipady=6)

        self.students_listbox = tk.Listbox(master, height=6, font=LABEL_FONT)
        self.students_listbox.pack(padx=20, pady=(10, 5), fill="x")

        self.delete_btn = tk.Button(master, text="Delete Selected Student", font=BUTTON_FONT,
                                    bg="#f44336", fg="white", activebackground="#d32f2f",
                                    cursor="hand2", command=self.delete_selected_student)
        self.delete_btn.pack(pady=(0, 15), ipadx=10, ipady=6)

        self.video_label = tk.Label(master, bg="#000")
        self.video_label.pack(padx=20, pady=(0, 20), fill="both", expand=True)

        self.cap = None
        self.capturing = False
        self.count = 0

        self.refresh_students_list()

    def refresh_students_list(self):
        self.students_listbox.delete(0, tk.END)
        for folder in os.listdir(REGISTERED_FACES_DIR):
            if os.path.isdir(os.path.join(REGISTERED_FACES_DIR, folder)):
                self.students_listbox.insert(tk.END, folder)

    def delete_selected_student(self):
        selected = self.students_listbox.curselection()
        if not selected:
            messagebox.showwarning("Warning", "Please select a student to delete.")
            return
        student_folder = self.students_listbox.get(selected[0])
        full_path = os.path.join(REGISTERED_FACES_DIR, student_folder)
        confirm = messagebox.askyesno("Confirm Delete", f"Delete student '{student_folder}' and all associated images?")
        if confirm:
            try:
                shutil.rmtree(full_path)
                messagebox.showinfo("Deleted", f"Deleted {student_folder} successfully.")
                self.refresh_students_list()
                self.train_lbph_model()
            except Exception as e:
                messagebox.showerror("Error", f"Failed to delete: {str(e)}")

    def start_capture(self):
        name = self.name_entry.get().strip()
        sid = self.id_entry.get().strip()
        if not name or not sid:
            messagebox.showerror("Error", "Please enter both name and ID.")
            return
        self.save_dir = os.path.join(REGISTERED_FACES_DIR, f"{sid}_{name}")
        if not os.path.exists(self.save_dir):
            os.makedirs(self.save_dir)
        self.capturing = True
        self.count = 0
        self.cap = cv2.VideoCapture(0)
        self.name = name
        self.id = int(sid)
        self.capture_faces()

    def capture_faces(self):
        if not self.capturing or self.count >= 250:
            self.capturing = False
            if self.cap:
                self.cap.release()
            self.video_label.config(image="")
            messagebox.showinfo("Info", f"Captured {self.count} face samples for {self.name}.")
            self.train_lbph_model()
            self.name_entry.delete(0, tk.END)
            self.id_entry.delete(0, tk.END)
            self.refresh_students_list()
            return

        ret, frame = self.cap.read()
        if ret:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            # RELAXED parameters for better webcam detection
            faces = face_cascade.detectMultiScale(gray, 1.3, 3, minSize=(30, 30))
            
            # Visual feedback: show count and detection status
            cv2.putText(frame, f"Capturing: {self.count}/60", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            
            saved_this_frame = False
            for (x, y, w, h) in faces:
                face_img = gray[y:y + h, x:x + w]
                if face_img.size > 0:  # Valid face
                    img_path = os.path.join(self.save_dir, f"{uuid.uuid4()}.jpg")
                    cv2.imwrite(img_path, face_img)
                    self.count += 1
                    saved_this_frame = True
                    # GREEN rectangle + count on face
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 3)
                    cv2.putText(frame, f"SAVED #{self.count}", (x, y-10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    break  # Only first face per frame
            
            if not saved_this_frame and len(faces) == 0:
                cv2.putText(frame, "NO FACE - Face the camera!", (10, 70), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            # Resize for display (was missing)
            display_frame = cv2.resize(frame, (640, 480))
            img = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
            imgtk = ImageTk.PhotoImage(image=Image.fromarray(img))
            self.video_label.imgtk = imgtk
            self.video_label.configure(image=imgtk)
        
        self.master.after(100, self.capture_faces)


    def train_lbph_model(self):
        faces = []
        labels = []
        for folder in os.listdir(REGISTERED_FACES_DIR):
            folder_path = os.path.join(REGISTERED_FACES_DIR, folder)
            if os.path.isdir(folder_path):
                sid_name = folder.split('_', 1)
                if len(sid_name) == 2:
                    label = int(sid_name[0])
                    for img_name in os.listdir(folder_path):
                        img_path = os.path.join(folder_path, img_name)
                        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                        faces.append(img)
                        labels.append(label)
        if faces and labels:
            lbph = cv2.face.LBPHFaceRecognizer_create()
            lbph.train(faces, np.array(labels))
            lbph.save(LBPH_MODEL_PATH)
            messagebox.showinfo("Info", "LBPH model trained successfully.")

class TeacherAttendanceApp:
    def __init__(self, master):
        self.master = master
        master.title("Teacher Attendance")
        master.configure(bg=BG_COLOR)

        card = tk.Frame(master, bg=CARD_COLOR, bd=1, relief="groove")
        card.pack(padx=16, pady=16, fill="both", expand=True)

        title = tk.Label(card, text="🧑‍🏫 Teacher Attendance", font=TITLE_FONT, bg=CARD_COLOR, fg=TEXT_COLOR)
        title.pack(pady=(12, 8), anchor="w", padx=12)

        control_frame = tk.Frame(card, bg=CARD_COLOR)
        control_frame.pack(fill="x", padx=12, pady=(0, 12))

        # scheduling controls (UI only + enforcement wrapper)
        sched_frame = tk.Frame(control_frame, bg=CARD_COLOR)
        sched_frame.pack(side="left", fill="x", expand=True)

        tk.Label(sched_frame, text="Subject:", font=LABEL_FONT, bg=CARD_COLOR, fg=TEXT_COLOR).grid(row=0, column=0, sticky="w")
        self.subject_entry = tk.Entry(sched_frame, font=LABEL_FONT, relief="solid", bd=1)
        self.subject_entry.grid(row=0, column=1, sticky="ew", padx=(6,10))

        tk.Label(sched_frame, text="Date (YYYY-MM-DD):", font=LABEL_FONT, bg=CARD_COLOR, fg=TEXT_COLOR).grid(row=1, column=0, sticky="w", pady=(6,0))
        self.date_entry = tk.Entry(sched_frame, font=LABEL_FONT, relief="solid", bd=1)
        self.date_entry.grid(row=1, column=1, sticky="ew", padx=(6,10), pady=(6,0))

        tk.Label(sched_frame, text="Start (HH:MM):", font=LABEL_FONT, bg=CARD_COLOR, fg=TEXT_COLOR).grid(row=0, column=2, sticky="w", padx=(4,0))
        self.start_time_entry = tk.Entry(sched_frame, font=LABEL_FONT, relief="solid", bd=1, width=8)
        self.start_time_entry.grid(row=0, column=3, sticky="w", padx=(6,10))

        tk.Label(sched_frame, text="End (HH:MM):", font=LABEL_FONT, bg=CARD_COLOR, fg=TEXT_COLOR).grid(row=1, column=2, sticky="w", padx=(4,0))
        self.end_time_entry = tk.Entry(sched_frame, font=LABEL_FONT, relief="solid", bd=1, width=8)
        self.end_time_entry.grid(row=1, column=3, sticky="w", padx=(6,10), pady=(6,0))

        # default values
        today_str = datetime.datetime.now().strftime("%Y-%m-%d")
        self.date_entry.insert(0, today_str)
        now = datetime.datetime.now()
        self.start_time_entry.insert(0, now.strftime("%H:%M"))
        self.end_time_entry.insert(0, (now + datetime.timedelta(hours=1)).strftime("%H:%M"))

        sched_frame.columnconfigure(1, weight=1)

        # Optional override: allow start even if outside scheduled window
        self.override_var = tk.BooleanVar(value=False)
        tk.Checkbutton(control_frame, text="Allow outside schedule", variable=self.override_var, bg=CARD_COLOR).pack(side="left", padx=(8,0))

        # --- Attendance control buttons (logic unchanged) ---
        btns_frame = tk.Frame(control_frame, bg=CARD_COLOR)
        btns_frame.pack(side="right")

        self.start_btn = tk.Button(btns_frame, text="▶ Start Attendance", font=BUTTON_FONT, bg=ACCENT_COLOR,
                                   fg="white", cursor="hand2", activebackground="#0b7dda", command=self.start_attendance,
                                   bd=0, padx=12, pady=6)
        self.start_btn.pack(side="left")

        self.save_btn = tk.Button(btns_frame, text="💾 Save Attendance", font=BUTTON_FONT, bg=POSITIVE_COLOR,
                                  fg="white", activebackground="#388e3c", cursor="hand2",
                                  command=self.save_attendance, state="disabled", bd=0, padx=12, pady=6)
        self.save_btn.pack(side="left", padx=(8,0))

        # video area (unchanged logic)
        video_card = tk.Frame(card, bg="#111", bd=2, relief="ridge")
        video_card.pack(padx=12, pady=(0, 12), fill="both", expand=True)

        self.video_label = tk.Label(video_card, bg="#000")
        self.video_label.pack(fill="both", expand=True)

        # small footer area for quick stats
        footer = tk.Frame(card, bg=CARD_COLOR)
        footer.pack(fill="x", padx=12, pady=(0, 12))
        tk.Label(footer, text="Status: Ready", font=LABEL_FONT, bg=CARD_COLOR, fg=TEXT_COLOR).pack(side="left")

        # internal state (logic unchanged)
        self.cap = None
        self.running = False
        self.attendance = {}
        self.lbph = None
        self.known_ids = []
        self.known_names = []
        self.load_registered_students()

    def _parse_schedule(self):
        """
        Parse date + start/end time entries into datetime objects.
        Returns (start_dt, end_dt) or (None, None) on parse error.
        """
        try:
            date_s = self.date_entry.get().strip()
            start_s = self.start_time_entry.get().strip()
            end_s = self.end_time_entry.get().strip()
            start_dt = datetime.datetime.strptime(f"{date_s} {start_s}", "%Y-%m-%d %H:%M")
            end_dt = datetime.datetime.strptime(f"{date_s} {end_s}", "%Y-%m-%d %H:%M")
            # allow end on next day if end <= start
            if end_dt <= start_dt:
                end_dt += datetime.timedelta(days=1)
            return start_dt, end_dt
        except Exception:
            return None, None

    def load_registered_students(self):
        self.known_ids.clear()
        self.known_names.clear()
        if os.path.exists(LBPH_MODEL_PATH):
            self.lbph = cv2.face.LBPHFaceRecognizer_create()
            self.lbph.read(LBPH_MODEL_PATH)
        for folder in os.listdir(REGISTERED_FACES_DIR):
            folder_path = os.path.join(REGISTERED_FACES_DIR, folder)
            if os.path.isdir(folder_path):
                sid_name = folder.split('_', 1)
                if len(sid_name) == 2:
                    self.known_ids.append(int(sid_name[0]))
                    self.known_names.append(sid_name[1])

    def start_attendance(self):
        # check schedule unless override enabled
        start_dt, end_dt = self._parse_schedule()
        if not self.override_var.get():
            if start_dt is None or end_dt is None:
                messagebox.showerror("Schedule Error", "Invalid date/time format. Use YYYY-MM-DD and HH:MM.")
                return
            now = datetime.datetime.now()
            if not (start_dt <= now <= end_dt):
                messagebox.showinfo("Outside Schedule", f"Current time is outside the scheduled window:\n{start_dt} — {end_dt}")
                return

        # Ensure subject provided
        subject = self.subject_entry.get().strip()
        if not subject:
            messagebox.showerror("Missing Subject", "Please enter a subject before starting attendance.")
            return

        # logic unchanged: start camera and process frames
        self.cap = cv2.VideoCapture(0)
        self.running = True
        self.attendance = {}
        self.save_btn.config(state="normal")
        self.process_frames()

    def process_frames(self):
        if not self.running:
            if self.cap:
                self.cap.release()
            self.video_label.config(image="")
            self.save_btn.config(state="disabled")
            return

        ret, frame = self.cap.read()
        if ret:
            frame_display = cv2.resize(frame, (640, 480))
            gray = cv2.cvtColor(frame_display, cv2.COLOR_BGR2GRAY)
            raw_faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(50, 50))
            faces = remove_overlaps(raw_faces)

            for (x, y, w, h) in faces:
                # For liveness detection
                face_color = frame_display[y:y + h, x:x + w]
                face_resized = cv2.resize(face_color, (32, 32))
                face_normalized = face_resized.astype("float") / 255.0
                face_input = img_to_array(face_normalized)
                face_input = np.expand_dims(face_input, axis=0)
                preds = liveness_model.predict(face_input)[0]
                j = np.argmax(preds)
                label = le.classes_[j]

                # For face recognition (LBPH) ensure always 100x100 and grayscale
                face_img = gray[y:y + h, x:x + w]
                face_img = cv2.resize(face_img, (100, 100))  # <- crucial for accuracy

                if label == "real" and self.lbph is not None:
                    label_id, confidence = self.lbph.predict(face_img)
                    print(f"LBPH label: {label_id} | Confidence: {confidence}")  # for tuning threshold

                    if confidence < 70:  # adjust as needed for your dataset
                        name = self.known_names[self.known_ids.index(label_id)]
                        if label_id not in self.attendance:
                            self.attendance[label_id] = (name, datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
                        cv2.putText(frame_display, f"{name} ({label})", (x, y - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                        cv2.rectangle(frame_display, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    else:
                        cv2.putText(frame_display, f"Unknown ({label})", (x, y - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                        cv2.rectangle(frame_display, (x, y), (x + w, y + h), (0, 0, 255), 2)
                else:
                    cv2.putText(frame_display, "Spoof Detected", (x, y - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                    cv2.rectangle(frame_display, (x, y), (x + w, y + h), (0, 0, 255), 2)

            img = cv2.cvtColor(frame_display, cv2.COLOR_BGR2RGB)
            imgtk = ImageTk.PhotoImage(image=Image.fromarray(img))
            self.video_label.imgtk = imgtk
            self.video_label.configure(image=imgtk)
        self.master.after(250, self.process_frames)


    def save_attendance(self):
        # same guard logic as before
        if not self.running:
            messagebox.showinfo("Not Active", "Start attendance first.")
            return
        if not self.attendance:
            messagebox.showinfo("No Attendance", "No student detected for attendance.")
            return

        # Gather subject and date for file naming and file contents
        subject = self.subject_entry.get().strip() or "UnknownSubject"
        date_str = self.date_entry.get().strip() or datetime.datetime.now().strftime("%Y-%m-%d")
        safe_subject = "".join(c if c.isalnum() or c in (" ", "_", "-") else "_" for c in subject).strip().replace(" ", "_")
        excel_filename = f"attendance_{safe_subject}_{date_str}.xlsx"

        # Append to CSV as before (but include subject & date)
        with open(ATTENDANCE_CSV, "a", newline='') as f:
            writer = csv.writer(f)
            for sid, (name, timestamp) in self.attendance.items():
                writer.writerow([sid, name, timestamp, subject, date_str])

        # Also save to an Excel file grouped by subject/date
        rows = []
        for sid, (name, timestamp) in self.attendance.items():
            rows.append({
                "StudentID": sid,
                "Name": name,
                "AttendanceTime": timestamp,
                "Subject": subject,
                "DateSaved": date_str
            })

        try:
            df = pd.DataFrame(rows)
            # overwrite per subject+date for simplicity
            df.to_excel(excel_filename, index=False)
        except Exception as e:
            messagebox.showwarning("Excel Warning", f"Could not write Excel file: {e}")

        messagebox.showinfo("Save Successful", f"Attendance has been saved.\nCSV: {ATTENDANCE_CSV}\nExcel: {excel_filename}")
        self.running = False
        self.save_btn.config(state="disabled")
        if self.cap:
            self.cap.release()
        self.video_label.config(image="")

# --- Dashboard helpers updated to handle new CSV format (subject & date columns) ---



def get_registered_count():
    count = 0
    for folder in os.listdir(REGISTERED_FACES_DIR):
        if os.path.isdir(os.path.join(REGISTERED_FACES_DIR, folder)):
            count += 1
    return count

def get_attendance_stats_today():
    today = datetime.datetime.now().strftime("%Y-%m-%d")
    present = 0
    unknowns = 0
    if os.path.exists(ATTENDANCE_CSV):
        try:
            with open(ATTENDANCE_CSV, "r", newline='') as f:
                reader = csv.reader(f)
                for row in reader:
                    # new CSV rows have at least 5 columns [sid, name, timestamp, subject, date]
                    if len(row) >= 3:
                        timestamp = row[2]
                        name = row[1]
                        if timestamp.startswith(today):
                            present += 1
                            if name.lower().startswith("unknown"):
                                unknowns += 1
        except Exception:
            pass
    return present, unknowns

def get_last_trained_time():
    if os.path.exists(LBPH_MODEL_PATH):
        try:
            mtime = os.path.getmtime(LBPH_MODEL_PATH)
            return datetime.datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M:%S")
        except Exception:
            return "Unknown"
    return "Never"

def camera_available():
    try:
        cap = cv2.VideoCapture(0)
        if cap is None or not cap.isOpened():
            return False
        cap.release()
        return True
    except Exception:
        return False

def models_status():
    liveness_ok = os.path.exists(LIVENESS_MODEL)
    lbph_ok = os.path.exists(LBPH_MODEL_PATH)
    le_ok = os.path.exists(LABEL_ENCODER)
    return liveness_ok, lbph_ok, le_ok

class MainApp:
    def __init__(self, master):
        self.master = master
        master.title("Face Liveness Attendance System")
        master.configure(bg=BG_COLOR)

        container = tk.Frame(master, bg=BG_COLOR)
        container.pack(fill="both", expand=True)

        # Header area with logo, title and subtitle
        header = tk.Frame(container, bg=BG_COLOR)
        header.pack(fill="x", pady=(12,0))

        left = tk.Frame(header, bg=BG_COLOR)
        left.pack(side="left", padx=16)
        logo = tk.Label(left, text="🛡️", font=("Helvetica", 28), bg=BG_COLOR)
        logo.pack(side="left")

        title_block = tk.Frame(header, bg=BG_COLOR)
        title_block.pack(side="left", padx=8)
        tk.Label(title_block, text="Face Liveness Attendance System", font=TITLE_FONT, bg=BG_COLOR, fg=TEXT_COLOR).pack(anchor="w")
        tk.Label(title_block, text="Secure, camera-based attendance with liveness checks", font=LABEL_FONT, bg=BG_COLOR, fg="#666").pack(anchor="w")

        # Status badges (camera, liveness model, lbph model)
        status_frame = tk.Frame(header, bg=BG_COLOR)
        status_frame.pack(side="right", padx=24)

        cam_ok = camera_available()
        liveness_ok, lbph_ok, le_ok = models_status()

        def make_badge(parent, text, ok=True):
            bg = BADGE_OK if ok else BADGE_WARN
            frame = tk.Frame(parent, bg=bg, padx=8, pady=4)
            tk.Label(frame, text=text, bg=bg, fg="white", font=(LABEL_FONT[0], 9, "bold")).pack()
            return frame

        badge_cam = make_badge(status_frame, "Camera: OK" if cam_ok else "Camera: Missing", cam_ok)
        badge_cam.pack(side="right", padx=6)
        badge_live = make_badge(status_frame, "Liveness Model: Loaded" if liveness_ok else "Liveness Model: Missing", liveness_ok)
        badge_live.pack(side="right", padx=6)
        badge_lbph = make_badge(status_frame, "LBPH Model: Loaded" if lbph_ok else "LBPH Model: Missing", lbph_ok)
        badge_lbph.pack(side="right", padx=6)

        # Main action buttons
        content = tk.Frame(container, bg=BG_COLOR)
        content.pack(fill="both", expand=True, padx=16, pady=12)

        action_frame = tk.Frame(content, bg=BG_COLOR)
        action_frame.pack(fill="x")

        reg_btn = tk.Button(action_frame, text="👨‍🎓 Student Registration", font=BUTTON_FONT, bg=POSITIVE_COLOR, fg="white",
                            activebackground="#45a049", cursor="hand2", command=self.open_registration, bd=0, padx=12, pady=10)
        reg_btn.pack(side="left", expand=True, fill="x", padx=(0,8))

        att_btn = tk.Button(action_frame, text="🧑‍🏫 Teacher Attendance", font=BUTTON_FONT, bg=ACCENT_COLOR, fg="white",
                            activebackground="#0b7dda", cursor="hand2", command=self.open_attendance, bd=0, padx=12, pady=10)
        att_btn.pack(side="left", expand=True, fill="x", padx=(8,0))

        # Stats cards row
        stats_frame = tk.Frame(content, bg=BG_COLOR)
        stats_frame.pack(fill="x", pady=(12, 8))

        def stat_card(parent, title, value):
            card = tk.Frame(parent, bg=CARD_COLOR, bd=1, relief="ridge", padx=12, pady=10)
            tk.Label(card, text=title, font=(LABEL_FONT[0], 10), bg=CARD_COLOR, fg="#666").pack(anchor="w")
            tk.Label(card, text=value, font=(LABEL_FONT[0], 16, "bold"), bg=CARD_COLOR, fg=TEXT_COLOR).pack(anchor="w", pady=(6,0))
            return card

        reg_count = get_registered_count()
        present_today, unknowns_today = get_attendance_stats_today()
        last_trained = get_last_trained_time()

        c1 = stat_card(stats_frame, "Registered Students", str(reg_count))
        c1.pack(side="left", expand=True, fill="x", padx=(0,8))
        c2 = stat_card(stats_frame, "Present Today", str(present_today))
        c2.pack(side="left", expand=True, fill="x", padx=8)
        c4 = stat_card(stats_frame, "Last Trained", last_trained)
        c4.pack(side="left", expand=True, fill="x", padx=(8,0))

        # Bottom area: Recent activity + Quick actions
        bottom_frame = tk.Frame(content, bg=BG_COLOR)
        bottom_frame.pack(fill="both", expand=True)

        # Recent activity (left)
        recent_card = tk.Frame(bottom_frame, bg=CARD_COLOR, bd=1, relief="groove")
        recent_card.pack(side="left", fill="both", expand=True, padx=(0,8), pady=8)
        tk.Label(recent_card, text="Recent Activity", font=(LABEL_FONT[0], 12, "bold"), bg=CARD_COLOR, fg=TEXT_COLOR).pack(anchor="w", padx=12, pady=(8,0))

        self.recent_list = tk.Listbox(recent_card, bd=0, highlightthickness=0, font=LABEL_FONT)
        self.recent_list.pack(fill="both", expand=True, padx=12, pady=8)
        self.refresh_recent_activity()

        # Quick actions (right)
        qa_card = tk.Frame(bottom_frame, bg=CARD_COLOR, bd=1, relief="groove", width=240)
        qa_card.pack(side="right", fill="y", padx=(8,0), pady=8)
        tk.Label(qa_card, text="Quick Actions", font=(LABEL_FONT[0], 12, "bold"), bg=CARD_COLOR, fg=TEXT_COLOR).pack(anchor="w", padx=12, pady=(8,0))

        tk.Button(qa_card, text="Train LBPH Model", font=BUTTON_FONT, bg="#ffb74d", fg="#111", bd=0, padx=8, pady=6,
                  command=self.manual_train).pack(fill="x", padx=12, pady=(8,4))
        tk.Button(qa_card, text="Open Attendance CSV", font=BUTTON_FONT, bg="#90caf9", fg="#111", bd=0, padx=8, pady=6,
                  command=self.open_attendance_csv).pack(fill="x", padx=12, pady=4)
        tk.Button(qa_card, text="Refresh Status", font=BUTTON_FONT, bg="#e0e0e0", fg="#111", bd=0, padx=8, pady=6,
                  command=self.refresh_status).pack(fill="x", padx=12, pady=4)

    def refresh_recent_activity(self):
        self.recent_list.delete(0, tk.END)
        entries = []
        if os.path.exists(ATTENDANCE_CSV):
            try:
                with open(ATTENDANCE_CSV, "r", newline='') as f:
                    reader = list(csv.reader(f))
                    for row in reader[-10:]:
                        if len(row) >= 3:
                            sid, name, timestamp = row[0], row[1], row[2]
                            subject = row[3] if len(row) > 3 else "N/A"
                            entries.append(f"{timestamp} — {name} ({sid}) — {subject}")
            except Exception:
                pass
        if not entries:
            entries = ["No recent activity"]
        for e in reversed(entries[-5:]):
            self.recent_list.insert(tk.END, e)

    def manual_train(self):
        top = tk.Toplevel()
        top.title("Training LBPH")
        tk.Label(top, text="Training model. This may take a moment...", font=LABEL_FONT).pack(padx=16, pady=12)
        center_window(top)
        temp = StudentRegistrationApp(top)
        temp.train_lbph_model()
        top.destroy()
        self.refresh_status()

    def open_attendance_csv(self):
        if os.path.exists(ATTENDANCE_CSV):
            try:
                if os.name == 'nt':
                    os.startfile(ATTENDANCE_CSV)
                elif os.name == 'posix':
                    os.system(f'xdg-open "{ATTENDANCE_CSV}"')
                else:
                    messagebox.showinfo("Open File", f"File located at: {os.path.abspath(ATTENDANCE_CSV)}")
            except Exception as e:
                messagebox.showerror("Error", f"Unable to open file: {e}")
        else:
            messagebox.showinfo("Not Found", "No attendance CSV found yet.")

    def refresh_status(self):
        self.master.destroy()
        root = tk.Tk()
        root.geometry("820x720")
        app = MainApp(root)
        root.mainloop()

    def open_registration(self):
        top = tk.Toplevel()
        StudentRegistrationApp(top)
        center_window(top)

    def open_attendance(self):
        top = tk.Toplevel()
        TeacherAttendanceApp(top)
        center_window(top)

if __name__ == "__main__":
    root = tk.Tk()
    root.geometry("820x720")
    app = MainApp(root)
    root.mainloop()

