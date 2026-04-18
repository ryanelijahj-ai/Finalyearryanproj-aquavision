"""
IoT Dashboard for Waste Management
- Telegram notifications
- Analytics dashboard
- Real-time monitoring
- REST API
"""

from flask import Flask, request, jsonify, send_from_directory
from ultralytics import YOLO
import cv2
import os
import os.path
import json
import datetime
from threading import Thread
import requests
import numpy as np
import ssl

# ===============================
# CONFIGURATION
# ===============================
app = Flask(__name__, static_folder='static', static_url_path='/static')
MODEL_PATH = "best.pt"

# Telegram Configuration
TELEGRAM_BOT_TOKEN = "8339925632:AAEzObpM6GZaINK6IE9iLOSGLNEsNCOOa60"
TELEGRAM_CHAT_ID = "1498287623"

# Statistics
stats = {
    "biodegradable": 0,
    "non_biodegradable": 0,
    "total": 0,
    "daily": {},
    "hourly": {}
}

# ===============================
# LOAD MODEL
# ===============================
print("Loading YOLO model...")
model = YOLO('best.pt')
print("Model loaded successfully!")

# ===============================
# TELEGRAM NOTIFICATIONS
# ===============================
def send_telegram_message(message):
    if TELEGRAM_BOT_TOKEN == "8339925632:AAEzObpM6GZaINK6IE9iLOSGLNEsNCOOa60":
        print(f"[TELEGRAM DISABLED] {message}")
        return
    
    url = f"https://api.telegram.org/bot{8339925632:AAEzObpM6GZaINK6IE9iLOSGLNEsNCOOa60}/sendMessage"
    data = {"chat_id": 1498287623, "text": message}
    
    try:
        response = requests.post(url, data=data, timeout=10)
        return response.status_code == 200
    except Exception as e:
        print(f"Telegram error: {e}")
        return False

def send_photo(image_path, caption=""):
    if TELEGRAM_BOT_TOKEN == "8339925632:AAEzObpM6GZaINK6IE9iLOSGLNEsNCOOa60":
        return
    
    url = f"https://api.telegram.org/bot{8339925632:AAEzObpM6GZaINK6IE9iLOSGLNEsNCOOa60}/sendPhoto"
    
    try:
        with open(image_path, 'rb') as photo:
            requests.post(url, files={'photo': photo}, data={'caption': caption}, timeout=10)
    except Exception as e:
        print(f"Photo send error: {e}")
def send_detailed_telegram_notification(detections, source="unknown"):
    if not detections:
        return
    
    # Format detailed message
    message = f"🗑️ Waste Detection Alert ({source})\n\n"
    message += f"Detected {len(detections)} waste objects:\n\n"
    
    for i, detection in enumerate(detections, 1):
        obj = detection['object_label']
        waste_type = detection['waste_type']
        conf = detection['confidence']
        bbox = detection['bbox']
        
        emoji = "♻️" if waste_type == "biodegradable" else "🚫" if waste_type == "non_biodegradable" else "❓"
        message += f"{i}. {emoji} {obj} ({waste_type})\n"
        message += f"   Confidence: {conf:.2f}\n"
        message += f"   Location: x={bbox[0]}, y={bbox[1]}, w={bbox[2]}, h={bbox[3]}\n\n"
    
    # Summary
    bio_count = sum(1 for d in detections if d['waste_type'] == 'biodegradable')
    non_bio_count = sum(1 for d in detections if d['waste_type'] == 'non_biodegradable')
    
    message += f"📊 Summary:\n"
    message += f"• Biodegradable: {bio_count}\n"
    message += f"• Non-biodegradable: {non_bio_count}\n"
    message += f"• Total: {len(detections)}\n\n"
    message += f"⏰ {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    
    send_telegram_message(message)
# ===============================
# DETECTION FUNCTION
# ===============================
def detect_waste(image, conf=0.4):
    results = model.predict(source=image, conf=conf, device="cpu", verbose=False)

    detections = []
    annotated = image.copy()

    # Waste classification mapping
    waste_types = {
        # Biodegradable
        'food_waste': 'biodegradable',
        'paper': 'biodegradable',
        'cardboard': 'biodegradable',
        'organic_waste': 'biodegradable',
        'fruit_peel': 'biodegradable',
        'vegetable_waste': 'biodegradable',

        # Non-biodegradable
        'plastic_bottle': 'non_biodegradable',
        'plastic_bag': 'non_biodegradable',
        'metal_can': 'non_biodegradable',
        'glass_bottle': 'non_biodegradable',
        'plastic_container': 'non_biodegradable',
        'aluminum_can': 'non_biodegradable',
        'tin_can': 'non_biodegradable',

        # Generic classes from model
        'biodegradable': 'biodegradable',
        'non_biodegradable': 'non_biodegradable'
    }

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls_id = int(box.cls[0])
            confidence = float(box.conf[0])
            class_name = model.names[cls_id]

            # Get waste classification
            waste_category = waste_types.get(class_name.lower(), 'unknown')
            if waste_category == 'unknown':
                # Try partial matching
                if 'plastic' in class_name.lower():
                    waste_category = 'non_biodegradable'
                elif 'paper' in class_name.lower() or 'cardboard' in class_name.lower():
                    waste_category = 'biodegradable'
                elif 'metal' in class_name.lower() or 'can' in class_name.lower():
                    waste_category = 'non_biodegradable'
                elif 'glass' in class_name.lower():
                    waste_category = 'non_biodegradable'
                elif 'food' in class_name.lower() or 'organic' in class_name.lower():
                    waste_category = 'biodegradable'
                else:
                    waste_category = 'non_biodegradable'  # Default to non-biodegradable

            detections.append({
                "object_label": class_name,
                "waste_type": waste_category,
                "confidence": round(confidence, 2),
                "bbox": [x1, y1, x2, y2]
            })

            # Update statistics
            stats["total"] += 1
            if waste_category == "biodegradable":
                stats["biodegradable"] += 1
            else:
                stats["non_biodegradable"] += 1

            # Update daily stats
            today = datetime.date.today().isoformat()
            if today not in stats["daily"]:
                stats["daily"][today] = {"biodegradable": 0, "non_biodegradable": 0, "total": 0}
            stats["daily"][today][waste_category.replace("-", "_")] += 1
            stats["daily"][today]["total"] += 1

            # Color coding based on biodegradability
            if waste_category == 'biodegradable':
                color = (0, 255, 0)  # Green
            else:
                color = (0, 0, 255)  # Red

            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)
            label = f"{class_name} ({waste_category}) {confidence:.2f}"
            cv2.putText(annotated, label, (x1, y1 - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    return annotated, detections

# ===============================
# REST API ROUTES
# ===============================

@app.route('/')
def index():
    return jsonify({
        "service": "Waste Classification API",
        "version": "2.0",
        "endpoints": {
            "/detect": "POST - Detect waste in image",
            "/stats": "GET - Get detection statistics",
            "/stats/reset": "POST - Reset statistics",
            "/health": "GET - Health check"
        }
    })

@app.route('/health')
def health():
    return jsonify({"status": "healthy", "model": "YOLO", "timestamp": datetime.datetime.now().isoformat()})

@app.route('/detect', methods=['POST'])
def detect():
    import base64
    
    image = None
    conf = 0.4
    
    # Handle JSON with base64 image (from mobile camera)
    if request.is_json:
        data = request.get_json()
        if 'image' in data:
            # Extract base64 image
            img_data = data['image']
            if ',' in img_data:
                # Remove data URI prefix (e.g., "data:image/jpeg;base64,")
                img_data = img_data.split(',')[1]
            
            try:
                # Decode base64
                img_array = base64.b64decode(img_data)
                nparr = np.frombuffer(img_array, np.uint8)
                image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            except Exception as e:
                return jsonify({"error": f"Failed to decode image: {str(e)}"}), 400
        
        conf = float(data.get('conf', 0.4))
    
    # Handle file upload (legacy)
    elif 'image' in request.files:
        file = request.files['image']
        conf = float(request.form.get('conf', 0.4))
        
        # Save uploaded image
        img_array = file.read()
        nparr = np.frombuffer(img_array, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    else:
        return jsonify({"error": "No image provided"}), 400
    
    if image is None:
        return jsonify({"error": "Failed to process image"}), 400

    # Detect
    annotated, detections = detect_waste(image, conf)

    # Send detailed results to Telegram
    if detections:
        send_detailed_telegram_notification(detections, "api_upload")

    # Save annotated image
    output_path = "static/detections"
    os.makedirs(output_path, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    img_path = f"{output_path}/{timestamp}.jpg"
    cv2.imwrite(img_path, annotated)

    # Enhanced response with detailed detection info
    response_data = {
        "detections": detections,
        "statistics": {
            "total": len(detections),
            "biodegradable": sum(1 for d in detections if d['waste_type'] == 'biodegradable'),
            "non_biodegradable": sum(1 for d in detections if d['waste_type'] == 'non_biodegradable'),
            "unknown": sum(1 for d in detections if d['waste_type'] == 'unknown')
        },
        "image_url": f"/{img_path}",
        "summary": {
            "message": f"Detected {len(detections)} waste objects",
            "biodegradable_items": [d['object_label'] for d in detections if d['waste_type'] == 'biodegradable'],
            "non_biodegradable_items": [d['object_label'] for d in detections if d['waste_type'] == 'non_biodegradable']
        }
    }

    return jsonify(response_data)

@app.route('/stats', methods=['GET'])
def get_stats():
    # Load stats from the shared database
    try:
        conn = sqlite3.connect('detections.db')
        c = conn.cursor()

        # Get total count
        c.execute("SELECT COUNT(*) FROM detections")
        total = c.fetchone()[0]

        # Get counts by class
        c.execute("SELECT class, COUNT(*) FROM detections GROUP BY class")
        rows = c.fetchall()
        conn.close()

        # Parse results - handle exact class names from the database
        biodegradable = 0
        non_biodegradable = 0

        print(f"Dashboard loading {len(rows)} class types from database")

        for cls, count in rows:
            print(f"  Found class: '{cls}' with {count} detections")
            if 'biodegradable' in cls.lower():
                biodegradable += count
                print(f"    ✓ Added to biodegradable")
            elif 'non' in cls.lower() and 'biodegradable' in cls.lower():
                non_biodegradable += count
                print(f"    ✓ Added to non_biodegradable")
            else:
                print(f"    ⚠️ Unknown class: {cls}")

        # Update in-memory stats
        stats["total"] = total
        stats["biodegradable"] = biodegradable
        stats["non_biodegradable"] = non_biodegradable

        print(f"Final stats: {total} total, {biodegradable} bio, {non_biodegradable} non-bio")

    except Exception as e:
        print(f"Database error in dashboard: {e}")
        import traceback
        traceback.print_exc()

    return jsonify({
        "total": stats["total"],
        "biodegradable": stats["biodegradable"],
        "non_biodegradable": stats["non_biodegradable"],
        "daily": stats["daily"],
        "percentage": {
            "biodegradable": round(stats["biodegradable"] / max(stats["total"], 1) * 100, 2),
            "non_biodegradable": round(stats["non_biodegradable"] / max(stats["total"], 1) * 100, 2)
        }
    })

@app.route('/stats/reset', methods=['POST'])
def reset_stats():
    stats["biodegradable"] = 0
    stats["non_biodegradable"] = 0
    stats["total"] = 0
    stats["daily"] = {}
    return jsonify({"status": "Statistics reset successfully"})

@app.route('/mobile')
def mobile():
    return send_from_directory('static', 'mobile.html')

# ===============================
# ANALYTICS DASHBOARD
# ===============================
@app.route('/dashboard')
def dashboard():
    html = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Waste Management Dashboard</title>
        <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
        <style>
            * { margin: 0; padding: 0; box-sizing: border-box; }
            body { font-family: 'Segoe UI', sans-serif; background: #1a1a2e; color: #fff; padding: 20px; }
            .header { text-align: center; margin-bottom: 30px; }
            .header h1 { color: #00d9ff; }
            .stats-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 20px; margin-bottom: 30px; }
            .stat-card { background: #16213e; padding: 25px; border-radius: 15px; text-align: center; box-shadow: 0 4px 15px rgba(0,0,0,0.3); }
            .stat-card h3 { color: #888; font-size: 14px; margin-bottom: 10px; }
            .stat-card .value { font-size: 36px; font-weight: bold; }
            .stat-card.total .value { color: #00d9ff; }
            .stat-card.bio .value { color: #00ff88; }
            .stat-card.non-bio .value { color: #ff6b6b; }
            .charts { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }
            .chart-container { background: #16213e; padding: 20px; border-radius: 15px; }
            .chart-container h2 { margin-bottom: 15px; color: #00d9ff; }
            .btn { background: #00d9ff; color: #000; padding: 10px 20px; border: none; border-radius: 5px; cursor: pointer; font-weight: bold; }
            .btn:hover { background: #00b8d4; }
        </style>
    </head>
    <body>
        <div class="header">
            <h1>♻️ Waste Management Analytics Dashboard</h1>
            <p>Real-time monitoring and statistics</p>
        </div>
        
        <div class="stats-grid">
            <div class="stat-card total">
                <h3>TOTAL DETECTIONS</h3>
                <div class="value" id="total">0</div>
            </div>
            <div class="stat-card bio">
                <h3>BIODEGRADABLE</h3>
                <div class="value" id="bio">0</div>
            </div>
            <div class="stat-card non-bio">
                <h3>NON-BIODEGRADABLE</h3>
                <div class="value" id="non-bio">0</div>
            </div>
            <div class="stat-card">
                <h3>UNKNOWN</h3>
                <div class="value" id="unknown">0</div>
            </div>
        </div>

        <!-- Recent Detections Section -->
        <div class="charts">
            <div class="chart-container">
                <h2>Recent Detections</h2>
                <div id="recent-detections" style="max-height: 300px; overflow-y: auto; padding: 10px; background: #0f0f23; border-radius: 10px;">
                    <p>Loading recent detections...</p>
                </div>
            </div>
            <div class="chart-container">
                <h2>Waste Distribution</h2>
                <canvas id="pieChart"></canvas>
            </div>
        </div>
        
        <div style="text-align: center; margin-top: 30px;">
            <button class="btn" onclick="resetStats()">Reset Statistics</button>
        </div>
        
        <script>

                document.getElementById('total').textContent = data.total;
                document.getElementById('bio').textContent = data.biodegradable;
                document.getElementById('non-bio').textContent = data.non_biodegradable;
                document.getElementById('unknown').textContent = data.unknown || 0;

                // Update recent detections
                await loadRecentDetections();

                // Update charts
                updateCharts(data);
            }

            async function loadRecentDetections() {
                try {
                    // This would load from a new API endpoint for recent detections
                    const res = await fetch('/recent_detections');
                    if (res.ok) {
                        const detections = await res.json();
                        displayRecentDetections(detections);
                    }
                } catch (e) {
                    console.log('Recent detections not available');
                }
            }

            function displayRecentDetections(detections) {
                const container = document.getElementById('recent-detections');
                if (!detections || detections.length === 0) {
                    container.innerHTML = '<p>No recent detections</p>';
                    return;
                }

                let html = '<div style="font-size: 12px;">';
                detections.slice(0, 10).forEach(detection => {
                    const time = new Date(detection.timestamp).toLocaleTimeString();
                    const type = detection.waste_type === 'biodegradable' ? '🟢' : detection.waste_type === 'non_biodegradable' ? '🔴' : '🟡';
                    html += `<div style="margin: 5px 0; padding: 5px; background: #1a1a2e; border-radius: 5px;">
                        ${time} - ${type} ${detection.object_label} (${detection.confidence.toFixed(2)})
                    </div>`;
                });
                html += '</div>';
                container.innerHTML = htmltById('bio-pct').textContent = data.percentage.biodegradable + '%';
                
                // Update charts
                updateCharts(data);
            }
            
            let pieChart, barChart;
            
            function updateCharts(data) {
                const ctx1 = document.getElementById('pieChart').getContext('2d');
                const ctx2 = document.getElementById('barChart').getContext('2d');
                
                if (pieChart) pieChart.destroy();
                if (barChart) barChart.destroy();
                
                pieChart = new Chart(ctx1, {
                    type: 'doughnut',
                    data: {
                        labels: ['Biodegradable', 'Non-Biodegradable'],
                        datasets: [{
                            data: [data.biodegradable, data.non_biodegradable],
                            backgroundColor: ['#00ff88', '#ff6b6b']
                        }]
                    }
                });
                
                barChart = new Chart(ctx2, {
                    type: 'bar',
                    data: {
                        labels: ['Biodegradable', 'Non-Biodegradable'],
                        datasets: [{
                            label: 'Count',
                            data: [data.biodegradable, data.non_biodegradable],
                            backgroundColor: ['#00ff88', '#ff6b6b']
                        }]
                    }
                });
            }
            
            async function resetStats() {
                await fetch('/stats/reset', {method: 'POST'});
                loadStats();
            }
            
            loadStats();
            setInterval(loadStats, 5000);
        </script>
    </body>
    </html>
    """
    return html

# ===============================
# MAIN
# ===============================
if __name__ == "__main__":
    # Create static folder
    os.makedirs("static/detections", exist_ok=True)
    
    print("=" * 50)
    print("🚀 Starting Waste Classification API...")
    print("=" * 50)
    print("Endpoints:")
    print("  - http://localhost:5000/        - API info")
    print("  - https://localhost:5000/dashboard - Analytics Dashboard")
    print("  - https://localhost:5000/stats    - Statistics")
    print("  - https://192.168.29.213:5000    - Mobile Camera (HTTPS)")
    print("  - https://localhost:5000/detect    - POST detection")
    print("=" * 50)
    print("\n🔐 HTTPS Enabled - Camera access now available!")
    print("   Note: You may see 'Not Secure' warning - this is normal for self-signed certs")
    print("   Click 'Advanced' and 'Proceed' on phone browser\n")
    
    # Use HTTPS with self-signed certificate
    if os.path.exists('cert.pem') and os.path.exists('key.pem'):
        ssl_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ssl_context.load_cert_chain('cert.pem', 'key.pem')
        app.run(debug=True, host="0.0.0.0", port=5000, ssl_context=ssl_context)
    else:
        print("⚠️  SSL certificates not found. Running without HTTPS.")
        app.run(debug=True, host="0.0.0.0", port=5000)

