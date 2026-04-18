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
import numpy as np
import ssl
import qrcode
import socket
ssl._create_default_https_context = ssl._create_unverified_context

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
EMAIL_ENABLED = False  # Temporarily disabled until credentials are fixed
EMAIL_SMTP_SERVER = "smtp.gmail.com"
EMAIL_SMTP_PORT = 587
EMAIL_USERNAME = "myprojectalerts@gmail.com"
EMAIL_PASSWORD = "hariezuqasgnhuuf"  # Replace with correct app password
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


def infer_waste_type(class_name: str) -> str:
    """Infer biodegradable/non-biodegradable from a class name or label."""
    if not class_name:
        return "unknown"

    cls = class_name.lower().strip()
    if "non_biodegradable" in cls or "nonbiodegradable" in cls:
        return "non_biodegradable"
    if "biodegradable" in cls:
        return "biodegradable"

    # Keyword-based inference
    non_bio_keywords = ["plastic", "glass", "metal", "can", "bottle", "bag", "cup", "container", "wrapper", "battery", "electronics"]
    bio_keywords = ["paper", "cardboard", "food", "organic", "fruit", "vegetable", "leaves", "wood", "cloth"]

    if any(k in cls for k in non_bio_keywords):
        return "non_biodegradable"
    if any(k in cls for k in bio_keywords):
        return "biodegradable"

    return "unknown"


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
        waste_type = infer_waste_type(cls)
        if waste_type in stats:
            stats[waste_type] += cnt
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


def record_detection(source, object_label, waste_type, confidence, bbox=None, image_path=None):
    """Persist a detection event and update runtime stats."""
    timestamp = datetime.now().isoformat()
    bbox_str = json.dumps(bbox) if bbox is not None else None

    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        "INSERT INTO detections (timestamp, source, class, confidence, bbox, image_path) VALUES (?, ?, ?, ?, ?, ?)",
        (timestamp, source, object_label, confidence, bbox_str, image_path)
    )
    conn.commit()
    conn.close()

    # Update in-memory stats based on inferred waste type
    if waste_type == "biodegradable":
        stats["biodegradable"] += 1
    elif waste_type == "non_biodegradable":
        stats["non_biodegradable"] += 1
    else:
        # Treat unknown as non-biodegradable for display purposes
        stats["non_biodegradable"] += 1

    stats["total"] += 1
    save_stats()

    # Keep a short, in-memory history for UI
    entry = f"{datetime.now().strftime('%H:%M:%S')} - {object_label} ({confidence:.2f})"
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
def send_telegram_notification(object_label, waste_type, confidence):
    # Remove the check that prevents sending with default token
    # if TELEGRAM_BOT_TOKEN == "8339925632:AAEzObpM6GZaINK6IE9iLOSGLNEsNCOOa60":
    #     return

    message = (
        f"🚮 Waste Detected!\n"
        f"Object: {object_label}\n"
        f"Type: {waste_type}\n"
        f"Confidence: {confidence:.2%}"
    )
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    data = {"chat_id": TELEGRAM_CHAT_ID, "text": message}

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

def send_detailed_telegram_notification(detections, source="unknown"):
    if not detections:
        return
    
    # Format detailed message
    message = f"🗑️ Waste Detection Alert ({source})\n\n"
    obj_count = len(detections)
    message += f"Detected {obj_count} waste object{'' if obj_count == 1 else 's'}:\n\n"

    for i, detection in enumerate(detections, 1):
        obj = detection['object_label']
        waste_type = detection['waste_type']
        conf = detection['confidence']
        bbox = detection['bbox']

        emoji = "♻️" if waste_type == "biodegradable" else "🚫" if waste_type == "non_biodegradable" else "❓"
        message += f"{i}. {emoji} {obj} ({waste_type})\n"
        message += f"Confidence: {conf:.2f}\n"
        message += f"Location: x={bbox[0]},y={bbox[1]},w={bbox[2]},h={bbox[3]}\n\n"
    
    # Summary
    bio_count = sum(1 for d in detections if d['waste_type'] == 'biodegradable')
    non_bio_count = sum(1 for d in detections if d['waste_type'] == 'non_biodegradable')
    
    message += f"📊 Summary:\n"
    message += f"• Biodegradable: {bio_count}\n"
    message += f"• Non-biodegradable: {non_bio_count}\n"
    message += f"• Total: {len(detections)}\n\n"
    message += f"⏰ {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    
    # Send photo if available, else text
    if detections and detections[0].get("image_path") and os.path.exists(detections[0]["image_path"]):
        photo_path = detections[0]["image_path"]
        photo_url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendPhoto"
        with open(photo_path, 'rb') as photo:
            files = {'photo': photo}
            data = {"chat_id": TELEGRAM_CHAT_ID, "caption": message}
            try:
                response = requests.post(photo_url, files=files, data=data, timeout=10)
                if response.status_code == 200:
                    print("✅ Detailed Telegram photo notification sent!")
                else:
                    print(f"❌ Telegram photo error: {response.status_code}")
            except Exception as e:
                print("❌ Telegram photo error:", e)
    else:
        # Fallback to text
        url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
        data = {"chat_id": TELEGRAM_CHAT_ID, "text": message}
        try:
            response = requests.post(url, data=data, timeout=5)
            if response.status_code == 200:
                print("✅ Detailed Telegram notification sent!")
            else:
                print(f"❌ Telegram error: {response.status_code}")
        except Exception as e:
            print("❌ Telegram error:", e)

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

    # Waste classification mapping
    waste_classification = {
        # Biodegradable
        'paper': 'biodegradable',
        'cardboard': 'biodegradable',
        'food_waste': 'biodegradable',
        'organic_waste': 'biodegradable',
        'fruit': 'biodegradable',
        'vegetable': 'biodegradable',
        'leaves': 'biodegradable',
        'wood': 'biodegradable',
        'cloth': 'biodegradable',
        'biodegradable': 'biodegradable',
        'apple': 'biodegradable',
        'banana': 'biodegradable',
        'orange': 'biodegradable',

        # Non-biodegradable
        'plastic_bottle': 'non_biodegradable',
        'bottle': 'non_biodegradable',  # Added for water bottles
        'water_bottle': 'non_biodegradable',
        'plastic_bag': 'non_biodegradable',
        'metal_can': 'non_biodegradable',
        'can': 'non_biodegradable',
        'glass_bottle': 'non_biodegradable',
        'glass': 'non_biodegradable',
        'plastic': 'non_biodegradable',
        'metal': 'non_biodegradable',
        'battery': 'non_biodegradable',
        'electronics': 'non_biodegradable',
        'non_biodegradable': 'non_biodegradable',
        'cup': 'non_biodegradable',
        'container': 'non_biodegradable',
        'wrapper': 'non_biodegradable'
    }

    # Object label mapping for better descriptions
    object_labels = {
        'bottle': 'Plastic Bottle',
        'water_bottle': 'Water Bottle',
        'plastic_bottle': 'Plastic Bottle',
        'can': 'Metal Can',
        'metal_can': 'Metal Can',
        'glass_bottle': 'Glass Bottle',
        'plastic_bag': 'Plastic Bag',
        'paper': 'Paper',
        'cardboard': 'Cardboard',
        'apple': 'Apple',
        'banana': 'Banana',
        'orange': 'Orange'
    }

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls_id = int(box.cls[0])
            confidence = float(box.conf[0])
            class_name = model.names[cls_id]

            # Get waste classification
            waste_type = waste_classification.get(class_name.lower().replace(' ', '_'), 'unknown')

            # Get descriptive object label
            print(f"DEBUG: raw class_name='{class_name}' → mapped='{object_labels.get(class_name.lower().replace(' ', '_'), class_name)}'")
            object_label = object_labels.get(class_name.lower().replace(' ', '_'), class_name)
            # Enhanced descriptive mapping for binary classes
            if class_name.lower() == 'biodegradable':
                object_label = "Organic Waste/Paper/Food Scraps"
            elif class_name.lower() == 'non_biodegradable':
                object_label = "Plastic Bottle/Metal Can/Glass"
            print(f"Final object_label: '{object_label}'")

            # Create detection record
            detection = {
                "object_label": object_label,
                "waste_type": waste_type,
                "confidence": round(confidence, 3),
                "bbox": [x1, y1, x2, y2],
                "image_path": None
            }
            detections.append(detection)

            # Color coding based on waste type
            if waste_type == 'biodegradable':
                color = (0, 255, 0)  # Green
            elif waste_type == 'non_biodegradable':
                color = (0, 0, 255)  # Red
            else:
                color = (255, 255, 0)  # Yellow for unknown

            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)
            label = f"{class_name} ({waste_type}) {confidence:.2f}"
            cv2.putText(
                annotated, label, (x1, y1 - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2
            )

    if detections:
        image_path = save_annotated_image(annotated, prefix=source)
        for d in detections:
            d["image_path"] = image_path
            record_detection(source, d['object_label'], d['waste_type'], d['confidence'], d['bbox'], image_path)

        # Send detailed results to Telegram
        send_detailed_telegram_notification(detections, source)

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
        
# Send notification for detected waste (one message per frame)
        if detections:
            pass  # Disabled per-frame notifications (spam/crash prevention)
            # for d in detections:
            #     send_telegram_notification(d['object_label'], d['waste_type'], d['confidence'])

        frame_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame_rgb)
        img = img.resize((640, 480))
        imgtk = ImageTk.PhotoImage(img)

        video_label.imgtk = imgtk
        video_label.configure(image=imgtk)

    root.after(10, update_webcam)

# ===============================
# QR CODE FUNCTIONS
# ===============================
def get_local_ip():
    """Get the local IP address of the machine"""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "localhost"

def show_qr_code():
    """Generate and display QR code for mobile camera access"""
    try:
        local_ip = get_local_ip()
        mobile_url = f"https://{local_ip}:5000/mobile"
        
        # Generate QR code
        qr = qrcode.QRCode(
            version=1,
            error_correction=qrcode.constants.ERROR_CORRECT_L,
            box_size=10,
            border=4,
        )
        qr.add_data(mobile_url)
        qr.make(fit=True)
        
        # Create PIL image
        qr_img = qr.make_image(fill_color="black", back_color="white")
        
        # Create new window for QR code
        qr_window = tk.Toplevel(root)
        qr_window.title("📱 Waste Detection Mobile Camera - QR Code")
        qr_window.geometry("600x700")
        qr_window.configure(bg="#1a1a1a")
        
        # Title
        title_label = tk.Label(
            qr_window,
            text="📱 Scan to Access Mobile Camera",
            font=("Arial", 18, "bold"),
            fg="#fff",
            bg="#1a1a1a"
        )
        title_label.pack(pady=20)
        
        # QR Code
        qr_photo = ImageTk.PhotoImage(qr_img.resize((400, 400)))
        qr_label = tk.Label(qr_window, image=qr_photo, bg="#1a1a1a")
        qr_label.image = qr_photo
        qr_label.pack(pady=10)
        
        # URL Info
        url_label = tk.Label(
            qr_window,
            text=f"URL: {mobile_url}",
            font=("Arial", 12),
            fg="#4CAF50",
            bg="#1a1a1a",
            wraplength=500
        )
        url_label.pack(pady=10)
        
        # Instructions
        instructions = tk.Label(
            qr_window,
            text="1. Scan or copy URL\n2. Use HTTPS in browser\n3. Allow camera access\n4. Start detection",
            font=("Arial", 11),
            fg="#aaa",
            bg="#1a1a1a",
            justify="left"
        )
        instructions.pack(pady=15)
        
        # Security note
        security_note = tk.Label(
            qr_window,
            text="Note: You may see 'Not Secure' warning.\nThis is normal. Click 'Advanced' → 'Proceed'",
            font=("Arial", 9, "italic"),
            fg="#ffc107",
            bg="#1a1a1a",
            justify="center"
        )
        security_note.pack(pady=5)
        
        # Copy button
        def copy_url():
            qr_window.clipboard_clear()
            qr_window.clipboard_append(mobile_url)
            messagebox.showinfo("Copied", f"URL copied to clipboard:\n{mobile_url}")
        
        copy_btn = tk.Button(
            qr_window,
            text="📋 Copy URL",
            command=copy_url,
            bg="#4CAF50",
            fg="white",
            font=("Arial", 11, "bold"),
            padx=20,
            pady=10
        )
        copy_btn.pack(pady=10)
        
        qr_window.transient(root)
        qr_window.grab_set()
        
    except Exception as e:
        messagebox.showerror("QR Code Error", f"Failed to generate QR code:\n{str(e)}")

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
        send_telegram_notification(d['object_label'], d['waste_type'], d['confidence'])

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

btn_laptop = ctk.CTkButton(
    right_panel, text="💻 Laptop Webcam",
    font=("Arial", 14, "bold"),
    height=45,
    command=lambda: open_webcam()
) if ctk else tk.Button(right_panel, text="Laptop Webcam", width=btn_width, height=2, command=lambda: open_webcam())
btn_laptop.pack(pady=10, padx=20, fill="x")

btn_phone = ctk.CTkButton(
    right_panel, text="📱 Phone Camera (QR)",
    font=("Arial", 14, "bold"),
    height=45,
    command=show_qr_code
) if ctk else tk.Button(right_panel, text="📱 Phone Camera (QR)", width=btn_width, height=2, command=show_qr_code)
btn_phone.pack(pady=10, padx=20, fill="x")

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

