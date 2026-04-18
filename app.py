import cv2
from ultralytics import YOLO
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk

# ===============================
# LOAD YOLO MODEL
# ===============================
model = YOLO("best.pt")

# ===============================
# MAIN WINDOW
# ===============================
root = tk.Tk()
root.title("Waste Classification System")
root.geometry("1000x750")
root.resizable(False, False)

# ===============================
# GLOBAL VARIABLES
# ===============================
cap = None
webcam_running = False
uploaded_image_cv = None

video_label = tk.Label(root)
video_label.pack(pady=10)

image_label = tk.Label(root)
image_label.pack(pady=10)

# ===============================
# OPEN WEBCAM & AUTO DETECT
# ===============================
def open_webcam():
    global cap, webcam_running

    if webcam_running:
        return

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        messagebox.showerror("Error", "Webcam not accessible")
        return

    webcam_running = True
    update_webcam()

def update_webcam():
    global webcam_running

    if not webcam_running:
        return

    ret, frame = cap.read()
    if ret:
        # YOLO prediction
        results = model.predict(
            source=frame,
            conf=0.4,
            device="cpu",
            verbose=False
        )

        annotated = frame.copy()

        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cls_id = int(box.cls[0])
                confidence = float(box.conf[0])
                class_name = model.names[cls_id]

                # Color coding
                color = (0, 255, 0) if class_name.lower() == "biodegradable" else (0, 0, 255)

                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                label = f"{class_name} {confidence:.2f}"
                cv2.putText(
                    annotated, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
                )

        frame_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame_rgb)
        img = img.resize((640, 480))
        imgtk = ImageTk.PhotoImage(img)

        video_label.imgtk = imgtk
        video_label.configure(image=imgtk)

    root.after(10, update_webcam)

# ===============================
# UPLOAD IMAGE
# ===============================
def upload_image():
    global uploaded_image_cv

    path = filedialog.askopenfilename(
        title="Select Image",
        filetypes=[("Image Files", "*.jpg *.jpeg *.png")]
    )

    if path:
        uploaded_image_cv = cv2.imread(path)

        img = Image.open(path)
        img = img.resize((500, 350))
        img = ImageTk.PhotoImage(img)

        image_label.imgtk = img
        image_label.configure(image=img)

# ===============================
# SUBMIT IMAGE FOR DETECTION
# ===============================
def submit_image():
    if uploaded_image_cv is None:
        messagebox.showwarning("Warning", "Please upload an image first!")
        return

    results = model.predict(
        source=uploaded_image_cv,
        conf=0.4,
        device="cpu",
        verbose=False
    )

    annotated = uploaded_image_cv.copy()

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls_id = int(box.cls[0])
            confidence = float(box.conf[0])
            class_name = model.names[cls_id]

            color = (0, 255, 0) if class_name.lower() == "biodegradable" else (0, 0, 255)

            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            label = f"{class_name} {confidence:.2f}"
            cv2.putText(
                annotated, label, (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
            )

    cv2.imshow("Uploaded Image Detection Result", annotated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# ===============================
# UI BUTTONS
# ===============================
title = tk.Label(
    root,
    text="Biodegradable & Non-Biodegradable Waste Detection",
    font=("Arial", 18, "bold")
)
title.pack(pady=10)

btn_webcam = tk.Button(
    root, text="Open Webcam (Auto Detect)",
    width=30, height=2,
    command=open_webcam
)
btn_webcam.pack(pady=5)

btn_upload = tk.Button(
    root, text="Upload Image",
    width=30, height=2,
    command=upload_image
)
btn_upload.pack(pady=5)

btn_submit = tk.Button(
    root, text="Submit Uploaded Image",
    width=30, height=2,
    command=submit_image
)
btn_submit.pack(pady=10)

# ===============================
# CLEAN EXIT
# ===============================
def on_close():
    global webcam_running
    webcam_running = False
    if cap:
        cap.release()
    root.destroy()

root.protocol("WM_DELETE_WINDOW", on_close)

# ===============================
# START APP
# ===============================
root.mainloop()
