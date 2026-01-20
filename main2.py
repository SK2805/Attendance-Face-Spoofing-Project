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

TITLE_FONT = ("Helvetica", 18, "bold")
LABEL_FONT = ("Helvetica", 12)
BUTTON_FONT = ("Helvetica", 12, "bold")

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
        master.configure(bg="#f0f0f0")
        title = tk.Label(master, text="Teacher Attendance", font=TITLE_FONT, bg="#f0f0f0", fg="#333")
        title.pack(pady=(15, 15))
        self.start_btn = tk.Button(master, text="Start Attendance", font=BUTTON_FONT, bg="#2196F3",
                                   fg="white", cursor="hand2", activebackground="#0b7dda", command=self.start_attendance)
        self.start_btn.pack(pady=(0, 15), ipadx=12, ipady=6)
        self.save_btn = tk.Button(master, text="Save Attendance", font=BUTTON_FONT, bg="#4caf50",
                                  fg="white", activebackground="#388e3c", cursor="hand2",
                                  command=self.save_attendance, state="disabled")
        self.save_btn.pack(pady=(0, 10), ipadx=12, ipady=6)
        self.video_label = tk.Label(master, bg="#000")
        self.video_label.pack(padx=20, pady=10, fill="both", expand=True)
        self.cap = None
        self.running = False
        self.attendance = {}
        self.lbph = None
        self.known_ids = []
        self.known_names = []
        self.load_registered_students()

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
        if not self.running:
            messagebox.showinfo("Not Active", "Start attendance first.")
            return
        if not self.attendance:
            messagebox.showinfo("No Attendance", "No student detected for attendance.")
            return
        with open(ATTENDANCE_CSV, "a", newline='') as f:
            writer = csv.writer(f)
            for sid, (name, timestamp) in self.attendance.items():
                writer.writerow([sid, name, timestamp])
        messagebox.showinfo("Save Successful", "Attendance has been saved.")
        self.running = False
        self.save_btn.config(state="disabled")
        if self.cap:
            self.cap.release()
        self.video_label.config(image="")

class MainApp:
    def __init__(self, master):
        self.master = master
        master.title("Face Liveness Attendance System")
        master.configure(bg="#f0f0f0")
        tk.Label(master, text="Select Mode", font=TITLE_FONT, bg="#f0f0f0", fg="#333").pack(pady=15)
        tk.Button(master, text="Student Registration", font=BUTTON_FONT, bg="#4caf50", fg="white",
                  activebackground="#45a049", cursor="hand2", command=self.open_registration).pack(pady=10, ipadx=10, ipady=5)
        tk.Button(master, text="Teacher Attendance", font=BUTTON_FONT, bg="#2196F3", fg="white",
                  activebackground="#0b7dda", cursor="hand2", command=self.open_attendance).pack(pady=10, ipadx=10, ipady=5)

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
    root.geometry("500x650")
    app = MainApp(root)
    root.mainloop()
