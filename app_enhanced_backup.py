"""
Enhanced Waste Classification System
- Modern GUI with customtkinter
- Confidence slider
- Detection statistics
- Theme toggle
- Video support
- Telegram notifications
- Local history storage (SQLite)
- Detection image logging
"""

import cv2
import os
import json
import threading
import sqlite3
import smtplib
import uuid
from datetime import datetime
from email.message import EmailMessage
from pathlib import Path
from ultralytics import YOLO
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk
import requests
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# ===============================
# CONFIGURATION
# ===============================
MODEL_PATH = "best.pt"
CONFIDENCE_THRESHOLD = 0.4
TELEGRAM_BOT_TOKEN = "8339925632:AAEzObpM6GZaINK6IE9iLOSGLNEsNCOOa60"
TELEGRAM_CHAT_ID = "1498287623"

# Local storage
STATS_FILE = "detection_stats.json"
DB_PATH = "detections.db"
DETECTIONS_DIR = Path("detections")
DETECTIONS_DIR.mkdir(exist_ok=True)

# Email notifications (optional)
EMAIL_ENABLED = True
EMAIL_SMTP_SERVER = "smtp.gmail.com"
EMAIL_SMTP_PORT = 587
EMAIL_USERNAME = "myprojectalerts@gmail.com"
EMAIL_PASSWORD = "hariezuqasgnhuuf"
EMAIL_TO = "chrisjacques1004@gmail.com"

# ===============================
# LOAD MODEL
# ===============================
print("Loading YOLO model...")
model = YOLO("best.pt")
print("Model loaded successfully!")

# ===============================
# MAIN WINDOW
# ===============================
try:
    import customtkinter as ctk
    ctk.set_appearance_mode("System")
    ctk.set_default_color_theme("green")
    root = ctk.CTk()
except ImportError:
    root = tk.Tk()
    ctk = None

root.title("Waste Classification System - Enhanced")
root.geometry("1100x800")

# ===============================
# GLOBAL VARIABLES
# ===============================
cap = None
webcam_running = False
uploaded_image_cv = None
current_confidence = CONFIDENCE_THRESHOLD
dark_mode = True
stats = {"biodegradable": 0, "non_biodegradable": 0, "total": 0}
detection_history = []

# ===============================
# DATA STORAGE (SQLite + JSON)
# ===============================

def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS detections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            source TEXT,
            class TEXT NOT NULL,
            confidence REAL NOT NULL,
            bbox TEXT,
            image_path TEXT
        )
    """)
    conn.commit()
    conn.close()


def load_stats():
    """Load aggregated statistics from the local JSON file (fallback) or rebuild from the database."""
    global stats

    # Try JSON stats first (fast, for UI responsiveness)
    if os.path.exists(STATS_FILE):
        try:
            with open(STATS_FILE, 'r') as f:
                stats = json.load(f)
                return
        except Exception:
            pass

    # Fall back to computing from the database
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT class, COUNT(*) FROM detections GROUP BY class")
    rows = c.fetchall()
    conn.close()

    stats = {"biodegradable": 0, "non_biodegradable": 0, "total": 0}
    for cls, cnt in rows:
        key = cls.lower().replace("-", "_")
        if key in stats:
            stats[key] = cnt
            stats["total"] += cnt


def save_stats():
    try:
        with open(STATS_FILE, 'w') as f:
            json.dump(stats, f)
    except Exception:
        pass


def load_history(limit=100):
    """Load the most recent detection events into the in-memory history list."""
    global detection_history
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT timestamp, class, confidence FROM detections ORDER BY timestamp DESC LIMIT ?", (limit,))
    rows = c.fetchall()
    conn.close()

    detection_history = []
    for ts, cls, conf in rows:
        # Keep only time portion for display
        time_str = ts.split('T')[-1].split('.')[0]
        detection_history.append(f"{time_str} - {cls} ({conf:.2f})")


def record_detection(source, class_name, confidence, bbox=None, image_path=None):
    """Persist a detection event and update runtime stats."""
    timestamp = datetime.now().isoformat()
    bbox_str = json.dumps(bbox) if bbox is not None else None

    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        "INSERT INTO detections (timestamp, source, class, confidence, bbox, image_path) VALUES (?, ?, ?, ?, ?, ?)",
        (timestamp, source, class_name, confidence, bbox_str, image_path)
    )
    conn.commit()
    conn.close()

    # Update in-memory stats
    key = class_name.lower().replace("-", "_")
    if key == "biodegradable":
        stats["biodegradable"] += 1
    else:
        stats["non_biodegradable"] += 1
    stats["total"] += 1
    save_stats()

    # Keep a short, in-memory history for UI
    entry = f"{datetime.now().strftime('%H:%M:%S')} - {class_name} ({confidence:.2f})"
    detection_history.insert(0, entry)
    if len(detection_history) > 200:
        detection_history.pop()


# Initialize storage
init_db()
load_stats()
load_history()

# ===============================
# TELEGRAM NOTIFICATION
# ===============================
def send_telegram_notification(waste_type, confidence):
    # Remove the check that prevents sending with default token
    # if TELEGRAM_BOT_TOKEN == "8339925632:AAEzObpM6GZaINK6IE9iLOSGLNEsNCOOa60":
    #     return

    message = f"🚮 Waste Detected!\nType: {waste_type}\nConfidence: {confidence:.2%}"
    url = f"https://api.telegram.org/bot{8339925632:AAEzObpM6GZaINK6IE9iLOSGLNEsNCOOa60}/sendMessage"
    data = {"chat_id": 1498287623, "text": message}

    try:
        response = requests.post(url, data=data, timeout=5)
        if response.status_code == 200:
            print("✅ Telegram notification sent!")
        else:
            print(f"❌ Telegram error: {response.status_code}")
    except Exception as e:
        print("❌ Telegram error:", e)


def send_email_notification(waste_type, confidence, image_path=None):
    if not EMAIL_ENABLED:
        return

    try:
        msg = EmailMessage()
        msg["Subject"] = f"Waste Detected: {waste_type}"
        msg["From"] = EMAIL_USERNAME
        msg["To"] = EMAIL_TO
        body = (
            f"Waste Type: {waste_type}\n"
            f"Confidence: {confidence:.2%}\n"
            f"Time: {datetime.now().isoformat()}\n"
        )
        msg.set_content(body)

        if image_path and os.path.exists(image_path):
            with open(image_path, "rb") as img_f:
                img_data = img_f.read()
                msg.add_attachment(
                    img_data,
                    maintype="image",
                    subtype="jpeg",
                    filename=os.path.basename(image_path)
                )

        with smtplib.SMTP(EMAIL_SMTP_SERVER, EMAIL_SMTP_PORT, timeout=10) as smtp:
            smtp.starttls()
            smtp.login(EMAIL_USERNAME, EMAIL_PASSWORD)
            smtp.send_message(msg)
    except Exception as e:
        print("Email error:", e)

# ===============================
# DETECTION FUNCTION
# ===============================
def export_history():
    """Export all stored detection events to a CSV file."""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT timestamp, source, class, confidence, bbox, image_path FROM detections ORDER BY timestamp DESC")
    rows = c.fetchall()
    conn.close()

    if not rows:
        messagebox.showwarning("No History", "No detection history available.")
        return

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"history_{timestamp}.csv"
    with open(filename, 'w', encoding='utf-8') as f:
        f.write("Timestamp,Source,Class,Confidence,BBox,ImagePath\n")
        for ts, src, cls, conf, bbox, img_path in rows:
            f.write(f"{ts},{src},{cls},{conf},{bbox or ''},{img_path or ''}\n")

    messagebox.showinfo("Exported", f"History exported to {filename}")

def show_stats_chart():
    fig, ax = plt.subplots(figsize=(4,3))
    categories = ['Biodegradable','Non-Biodegradable']
    counts = [stats['biodegradable'], stats['non_biodegradable']]
    ax.bar(categories, counts, color=['green','red'])
    ax.set_title('Detection Counts')
    ax.set_ylabel('Count')

    # embed in tkinter window
    chart_win = tk.Toplevel(root)
    chart_win.title('Statistics Chart')
    canvas = FigureCanvasTkAgg(fig, master=chart_win)
    canvas.draw()
    canvas.get_tk_widget().pack(fill='both', expand=True)


def save_annotated_image(image, prefix="det"):
    """Save the annotated image to disk and return the path."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_id = uuid.uuid4().hex[:8]
    filename = f"{prefix}_{timestamp}_{file_id}.jpg"
    path = DETECTIONS_DIR / filename
    cv2.imwrite(str(path), image)
    return str(path)


def detect_waste(image, conf_threshold=0.4, source="unknown"):
    """Run detection, persist results, and return annotated image + detections."""
    try:
        results = model.predict(
            source=image,
            conf=conf_threshold,
            device="cpu",
            verbose=False
        )
    except Exception as e:
        print(f"Detection error: {e}")
        return image.copy(), []

    annotated = image.copy()
    detections = []

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls_id = int(box.cls[0])
            confidence = float(box.conf[0])
            class_name = model.names[cls_id]

            detections.append({
                "class": class_name,
                "confidence": confidence,
                "bbox": (x1, y1, x2, y2),
                "image_path": None
            })

            # Color coding
            color = (0, 255, 0) if class_name.lower() == "biodegradable" else (0, 0, 255)

            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)
            label = f"{class_name} {confidence:.2f}"
            cv2.putText(
                annotated, label, (x1, y1 - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2
            )

    if detections:
        image_path = save_annotated_image(annotated, prefix=source)
        for d in detections:
            d["image_path"] = image_path
            record_detection(source, d['class'], d['confidence'], d['bbox'], image_path)

    return annotated, detections

# ===============================
# FUNCTIONS
# ===============================
def update_statistics_display():
    text = f"Total: {stats['total']} | Biodegradable: {stats['biodegradable']} | Non-Biodegradable: {stats['non_biodegradable']}"
    stats_display.configure(text=text)

# ===============================
# WEBCAM FUNCTIONS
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
        annotated, detections = detect_waste(frame, current_confidence, source="webcam")
        update_statistics_display()
        update_history_display()
        
        # Send notification for detected waste
        if detections:
            for d in detections:
                send_telegram_notification(d['class'], d['confidence'])

        frame_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame_rgb)
        img = img.resize((640, 480))
        imgtk = ImageTk.PhotoImage(img)

        video_label.imgtk = imgtk
        video_label.configure(image=imgtk)

    root.after(10, update_webcam)

# ===============================
# IMAGE FUNCTIONS
# ===============================
def upload_image():
    global uploaded_image_cv

    path = filedialog.askopenfilename(
        title="Select Image",
        filetypes=[("Image Files", "*.jpg *.jpeg *.png *.bmp")]
    )

    if path:
        uploaded_image_cv = cv2.imread(path)

        img = Image.open(path)
        img = img.resize((500, 350))
        img = ImageTk.PhotoImage(img)

        image_label.imgtk = img
        image_label.configure(image=img)

def submit_image():
    if uploaded_image_cv is None:
        messagebox.showwarning("Warning", "Please upload an image first!")
        return

    annotated, detections = detect_waste(uploaded_image_cv, current_confidence, source="upload")
    update_statistics_display()
    update_history_display()

    # Send notifications
    for d in detections:
        send_telegram_notification(d['class'], d['confidence'])

    cv2.imshow("Detection Result", annotated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# ===============================
# VIDEO FUNCTIONS
# ===============================
def upload_video():
    path = filedialog.askopenfilename(
        title="Select Video",
        filetypes=[("Video Files", "*.mp4 *.avi *.mov")]
    )
    
    if path:
        process_video(path)

def process_video(video_path):
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        messagebox.showerror("Error", "Could not open video")
        return
    
    frame_count = 0
    detection_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        
        # Process every 5th frame for speed
        if frame_count % 5 == 0:
            annotated, detections = detect_waste(frame, current_confidence, source="video")
            update_statistics_display()
            update_history_display()
            detection_count += len(detections)
            
            cv2.imshow("Video Detection", annotated)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    
    cap.release()
    cv2.destroyAllWindows()
    messagebox.showinfo("Complete", f"Processed {frame_count} frames, {detection_count} detections")

# ===============================
# BATCH PROCESSING
# ===============================
def batch_process():
    folder = filedialog.askdirectory(title="Select Image Folder")
    
    if not folder:
        return
    
    image_files = [f for f in os.listdir(folder) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    
    if not image_files:
        messagebox.showwarning("Warning", "No images found in folder")
        return
    
    results = []
    
    for img_file in image_files:
        img_path = os.path.join(folder, img_file)
        img = cv2.imread(img_path)
        
        if img is not None:
            annotated, detections = detect_waste(img, current_confidence, source="batch")
            update_statistics_display()
            update_history_display()
            
            results.append({
                "file": img_file,
                "detections": len(detections),
                "types": [d['class'] for d in detections]
            })
            
            # Save annotated image
            output_path = os.path.join("output", f"detected_{img_file}")
            os.makedirs("output", exist_ok=True)
            cv2.imwrite(output_path, annotated)
    
    messagebox.showinfo("Complete", f"Processed {len(image_files)} images. Results saved in 'output' folder")

# ===============================
# EXPORT STATISTICS
# ===============================
def export_statistics():
    from datetime import datetime
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"waste_stats_{timestamp}.csv"
    
    with open(filename, 'w') as f:
        f.write("Category,Count\n")
        f.write(f"Biodegradable,{stats['biodegradable']}\n")
        f.write(f"Non-Biodegradable,{stats['non_biodegradable']}\n")
        f.write(f"Total,{stats['total']}\n")
    
    messagebox.showinfo("Exported", f"Statistics exported to {filename}")

# ===============================
# CLEAN EXIT
# ===============================
def on_close():
    global webcam_running
    webcam_running = False
    if cap:
        cap.release()
    cv2.destroyAllWindows()
    root.destroy()

root.protocol("WM_DELETE_WINDOW", on_close)

# History display and clear functions are defined later once the UI components are created.

# ===============================
# UI COMPONENTS
# ===============================
# Header
header_frame = ctk.CTkFrame(root) if ctk else tk.Frame(root)
header_frame.pack(fill="x", padx=10, pady=10)

title_label = ctk.CTkLabel(
    header_frame,
    text="♻️ Biodegradable & Non-Biodegradable Waste Detection",
    font=("Arial", 22, "bold")
) if ctk else tk.Label(
    header_frame,
    text="♻️ Biodegradable & Non-Biodegradable Waste Detection",
    font=("Arial", 18, "bold")
)
title_label.pack(pady=10)

# Theme toggle
def toggle_theme():
    global dark_mode
    dark_mode = not dark_mode
    if ctk:
        ctk.set_appearance_mode("dark" if dark_mode else "light")

theme_btn = ctk.CTkButton(header_frame, text="🌙 Toggle Theme", command=toggle_theme, width=120) if ctk else tk.Button(header_frame, text="Toggle Theme", command=toggle_theme)
theme_btn.pack(side="right", padx=10)

# Main content
content_frame = ctk.CTkFrame(root) if ctk else tk.Frame(root)
content_frame.pack(fill="both", expand=True, padx=10, pady=10)

# Left panel - Video/Image display
left_panel = ctk.CTkFrame(content_frame) if ctk else tk.Frame(content_frame)
left_panel.pack(side="left", fill="both", expand=True, padx=5, pady=5)

video_label = ctk.CTkLabel(left_panel, text="") if ctk else tk.Label(left_panel)
video_label.pack(pady=10)

image_label = ctk.CTkLabel(left_panel, text="") if ctk else tk.Label(left_panel)
image_label.pack(pady=10)

# Right panel - Controls
right_panel = ctk.CTkFrame(content_frame) if ctk else tk.Frame(content_frame)
right_panel.pack(side="right", fill="y", padx=5, pady=5)

# Confidence slider
conf_label = ctk.CTkLabel(right_panel, text="Confidence Threshold", font=("Arial", 14)) if ctk else tk.Label(right_panel, text="Confidence Threshold", font=("Arial", 12))
conf_label.pack(pady=(20, 5))

conf_slider = ctk.CTkSlider(right_panel, from_=0.1, to=1.0, number_of_steps=9) if ctk else tk.Scale(right_panel, from_=0.1, to=1.0, orient="horizontal")
conf_slider.set(CONFIDENCE_THRESHOLD)
conf_slider.pack(pady=5, padx=20)

conf_value_label = ctk.CTkLabel(right_panel, text=f"{CONFIDENCE_THRESHOLD:.1f}") if ctk else tk.Label(right_panel, text=f"{CONFIDENCE_THRESHOLD:.1f}")
conf_value_label.pack()

def on_confidence_change(value):
    global current_confidence
    current_confidence = float(value)
    conf_value_label.configure(text=f"{current_confidence:.1f}")

if ctk:
    conf_slider.configure(command=on_confidence_change)
else:
    conf_slider.configure(command=lambda v: on_confidence_change(float(v)))

# Buttons
btn_width = 25

btn_webcam = ctk.CTkButton(
    right_panel, text="📷 Open Webcam",
    font=("Arial", 14, "bold"),
    height=45,
    command=lambda: open_webcam()
) if ctk else tk.Button(right_panel, text="Open Webcam", width=btn_width, height=2, command=lambda: open_webcam())
btn_webcam.pack(pady=10, padx=20, fill="x")

btn_upload = ctk.CTkButton(
    right_panel, text="🖼️ Upload Image",
    font=("Arial", 14, "bold"),
    height=45,
    command=upload_image
) if ctk else tk.Button(right_panel, text="Upload Image", width=btn_width, height=2, command=upload_image)
btn_upload.pack(pady=10, padx=20, fill="x")

btn_video = ctk.CTkButton(
    right_panel, text="🎬 Upload Video",
    font=("Arial", 14, "bold"),
    height=45,
    command=upload_video
) if ctk else tk.Button(right_panel, text="Upload Video", width=btn_width, height=2, command=upload_video)
btn_video.pack(pady=10, padx=20, fill="x")

btn_batch = ctk.CTkButton(
    right_panel, text="📁 Batch Process",
    font=("Arial", 14, "bold"),
    height=45,
    command=batch_process
) if ctk else tk.Button(right_panel, text="Batch Process", width=btn_width, height=2, command=batch_process)
btn_batch.pack(pady=10, padx=20, fill="x")

btn_export = ctk.CTkButton(
    right_panel, text="📊 Export Statistics",
    font=("Arial", 14, "bold"),
    height=45,
    command=export_statistics
) if ctk else tk.Button(right_panel, text="Export Statistics", width=btn_width, height=2, command=export_statistics)
btn_export.pack(pady=10, padx=20, fill="x")

btn_export_history = ctk.CTkButton(
    right_panel, text="📁 Export History",
    font=("Arial", 14, "bold"),
    height=45,
    command=lambda: export_history()
) if ctk else tk.Button(right_panel, text="Export History", width=btn_width, height=2, command=export_history)
btn_export_history.pack(pady=10, padx=20, fill="x")

btn_chart = ctk.CTkButton(
    right_panel, text="📈 Show Stats Chart",
    font=("Arial", 14, "bold"),
    height=45,
    command=lambda: show_stats_chart()
) if ctk else tk.Button(right_panel, text="Show Stats Chart", width=btn_width, height=2, command=show_stats_chart)
btn_chart.pack(pady=10, padx=20, fill="x")

# Statistics panel
stats_frame = ctk.CTkFrame(root) if ctk else tk.Frame(root)
stats_frame.pack(fill="x", padx=10, pady=10)

stats_title = ctk.CTkLabel(stats_frame, text="📈 Detection Statistics", font=("Arial", 16, "bold")) if ctk else tk.Label(stats_frame, text="Detection Statistics", font=("Arial", 14, "bold"))
stats_title.pack(pady=5)

stats_display = ctk.CTkLabel(stats_frame, text="", font=("Arial", 12)) if ctk else tk.Label(stats_frame, text="", font=("Arial", 10))
stats_display.pack(pady=5)

update_statistics_display()

# History panel
history_frame = ctk.CTkFrame(root) if ctk else tk.Frame(root)
history_frame.pack(fill="both", expand=True, padx=10, pady=10)

history_title = ctk.CTkLabel(history_frame, text="📜 Detection History", font=("Arial", 16, "bold")) if ctk else tk.Label(history_frame, text="Detection History", font=("Arial", 14, "bold"))
history_title.pack(pady=5)

history_listbox = tk.Listbox(history_frame, height=10, font=("Arial", 10))
history_listbox.pack(fill="both", expand=True, padx=5, pady=5)

def update_history_display():
    history_listbox.delete(0, tk.END)
    for entry in detection_history:
        history_listbox.insert(tk.END, entry)

# Initialize history list
update_history_display()

def clear_history():
    global detection_history, stats
    confirm = messagebox.askyesno("Confirm", "This will clear all history and reset statistics. Continue?")
    if not confirm:
        return

    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("DELETE FROM detections")
    conn.commit()
    conn.close()

    stats = {"biodegradable": 0, "non_biodegradable": 0, "total": 0}
    save_stats()

    detection_history = []
    update_statistics_display()
    update_history_display()

clear_history_btn = ctk.CTkButton(history_frame, text="Clear History", command=clear_history) if ctk else tk.Button(history_frame, text="Clear History", command=clear_history)
clear_history_btn.pack(pady=5)

# ===============================
# START APP
# ===============================
root.mainloop()

