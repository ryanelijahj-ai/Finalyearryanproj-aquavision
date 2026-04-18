import cv2
import requests
from ultralytics import YOLO
import tkinter as tk
from tkinter import filedialog, messagebox

# ===============================
# LOAD MODEL
# ===============================
model = YOLO("best.pt")  # make sure best.pt exists

# ===============================
# BLYNK CONFIG
# ===============================
BLYNK_TOKEN = "JoUJs6AWCOye7tJ032p9t8fmjZTjZ6qo"
BLYNK_VPIN = "V7"

def update_blynk(value):
    url = f"https://blynk.cloud/external/api/update?token={BLYNK_TOKEN}&{BLYNK_VPIN}={value}"
    try:
        r = requests.get(url, timeout=3)
        if r.status_code == 200:
            print(f"📡 Blynk Updated → {value}")
        else:
            print("⚠️ Blynk update failed")
    except Exception as e:
        print("❌ Blynk Error:", e)

# ===============================
# PREDICTION FUNCTION
# ===============================
def predict_image(image):
    results = model.predict(
        source=image,
        conf=0.4,
        device="cpu",
        verbose=False
    )

    annotated = image.copy()
    blynk_value = 0

    if len(results[0].boxes) == 0:
        print("⚠️ No objects detected")
    else:
        print("🔍 Prediction Results:")

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls_id = int(box.cls[0])
            confidence = float(box.conf[0])
            class_name = model.names[cls_id]

            print(f"   ➜ {class_name} | Confidence: {confidence:.2f}")

            # Blynk mapping
            if class_name == "biodegradable":
                blynk_value = "Biodegradable"
            else:
                blynk_value = "Non-Biodegradable"

            # Draw box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"{class_name} {confidence:.2f}"
            cv2.putText(
                annotated, label, (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2
            )

    update_blynk(blynk_value)
    cv2.imshow("Prediction Result", annotated)

# ===============================
# CAMERA OPTION
# ===============================
def open_camera():
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        messagebox.showerror("Error", "Camera not accessible")
        return

    print("\n📷 Webcam Started")
    print("➡ Press SPACE to capture & predict")
    print("➡ Press ESC to exit camera\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        cv2.imshow("Live Camera", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == 32:  # SPACE
            print("\n📸 Image captured")
            predict_image(frame)

        elif key == 27:  # ESC
            break

    cap.release()
    cv2.destroyAllWindows()

# ===============================
# IMAGE UPLOAD OPTION
# ===============================
def choose_image():
    file_path = filedialog.askopenfilename(
        title="Select Image",
        filetypes=[("Image Files", "*.jpg *.png *.jpeg")]
    )

    if not file_path:
        return

    image = cv2.imread(file_path)
    if image is None:
        messagebox.showerror("Error", "Invalid image")
        return

    print(f"\n🖼️ Image Selected: {file_path}")
    predict_image(image)

# ===============================
# TKINTER UI
# ===============================
root = tk.Tk()
root.title("YOLO Object Detection")
root.geometry("350x250")
root.resizable(False, False)

title = tk.Label(
    root,
    text="YOLO Detection System",
    font=("Arial", 16, "bold")
)
title.pack(pady=20)

btn_camera = tk.Button(
    root,
    text="📷 Open Camera",
    font=("Arial", 12),
    width=20,
    command=open_camera
)
btn_camera.pack(pady=10)

btn_image = tk.Button(
    root,
    text="🖼️ Choose Image",
    font=("Arial", 12),
    width=20,
    command=choose_image
)
btn_image.pack(pady=10)

btn_exit = tk.Button(
    root,
    text="❌ Exit",
    font=("Arial", 12),
    width=20,
    command=root.destroy
)
btn_exit.pack(pady=10)

root.mainloop()
