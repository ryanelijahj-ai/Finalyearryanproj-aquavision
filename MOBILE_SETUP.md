# 📱 Mobile Camera Access Guide

## 📖 Introduction

In recent years, rapid urbanization and increased consumption have led to a significant rise in waste generation, making effective waste management a critical challenge. Manual waste segregation is time-consuming, error-prone, and often inefficient, leading to environmental pollution and health hazards. To address these issues, intelligent systems that can automatically identify and classify waste materials are becoming increasingly important. Advances in artificial intelligence and computer vision have opened new possibilities for automating waste classification with high accuracy and speed.

Deep learning-based object detection models, particularly YOLO (You Only Look Once), have proven to be highly effective for real-time applications due to their fast processing and reliable performance. YOLO can detect and classify objects in a single pass, making it suitable for live camera-based systems. In this project, a trained YOLO model is used to classify waste objects into biodegradable and non-biodegradable categories. The system supports both live webcam input and image upload, providing flexibility and ease of use for different scenarios.

Furthermore, integrating the detection system with Internet of Things (IoT) platforms enhances its practical usefulness. The proposed system connects with the Blynk cloud platform to send real-time classification results, enabling remote monitoring and smart decision-making. A simple graphical user interface developed using Tkinter allows users to interact with the system easily without technical complexity. By combining AI, computer vision, and IoT technologies, this project aims to provide an efficient, automated, and scalable solution for smart waste management.

**The mobile camera interface described below enables on-site waste detection with instant results, bringing intelligent waste classification directly to users' devices.**

## Quick Start

The waste detection mobile camera interface is now ready to use!

### Access URLs

1. **Mobile Camera Interface** (Recommended)
   ```
   http://localhost:5000/mobile
   or
   http://localhost:5000/static/mobile.html
   ```

2. **Analytics Dashboard**
   ```
   http://localhost:5000/dashboard
   ```

3. **API Health Check**
   ```
   http://localhost:5000/health
   ```

## 🎥 Using the Mobile Camera

### Steps:
1. Open the mobile camera URL on your phone or browser
2. Click **"Start Camera"** to request camera permission
3. Allow camera access when prompted
4. Click **"Capture"** to take a photo of waste
5. Click **"Analyze"** to detect waste types and confidence

### Features:
- ✅ Real-time camera preview with video mirroring
- ✅ Photo capture at full resolution
- ✅ Instant waste detection via YOLOv8 model
- ✅ Confidence scores for each detection
- ✅ Detection history with latency metrics
- ✅ Mobile-responsive dark theme
- ✅ Automatic camera cleanup on page exit

## 🔧 API Integration

### Detection Endpoint
**POST** `/api/detect` or `/detect`

#### Request (Base64 Image - Mobile Camera):
```json
{
  "image": "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQEA...",
  "conf": 0.4
}
```

#### Response:
```json
{
  "detections": [
    {
      "object_label": "plastic_bottle",
      "waste_type": "non_biodegradable",
      "confidence": 0.95,
      "bbox": [100, 150, 250, 400]
    }
  ],
  "statistics": {
    "total": 1,
    "biodegradable": 0,
    "non_biodegradable": 1,
    "unknown": 0
  },
  "image_url": "/static/detections/20260411_120000.jpg"
}
```

## 📊 Supported Waste Types

### Biodegradable (Green)
- Food waste
- Paper
- Cardboard
- Organic waste
- Fruit peels
- Vegetable waste

### Non-Biodegradable (Red)
- Plastic bottles
- Plastic bags
- Metal cans
- Glass bottles
- Plastic containers
- Aluminum cans
- Tin cans

## 🚀 System Requirements

- **Python**: 3.8+
- **Browser**: Modern browser with WebRTC support
- **Camera**: Device with camera access
- **Network**: Local network (localhost:5000)

## 📱 Mobile Phone Setup

### On iPhone:
1. Open Safari or Chrome
2. Navigate to `http://localhost:5000/mobile`
3. Allow camera permission
4. Use full-screen mode for better experience

### On Android:
1. Open Chrome or Firefox
2. Navigate to `http://localhost:5000/mobile`
3. Allow camera permission
4. Optionally add to home screen as PWA

### On Desktop:
1. Open any modern browser
2. Navigate to `http://localhost:5000/mobile`
3. Use USB camera or built-in webcam

## 🐛 Troubleshooting

### Camera Won't Open
- Check camera permissions in browser settings
- Ensure HTTPS (localhost is trusted)
- Try different browser

### Detection Not Working
- Verify Flask server is running
- Check `/health` endpoint
- Ensure `best.pt` model file exists
- Check browser console for errors (F12)

### Slow Performance
- Reduce image quality
- Move closer to waste items
- Ensure good lighting
- Check CPU usage

## 📝 Server Logs

Check terminal for:
- Camera permission requests
- Detection processing time
- Telegram notification status
- Error messages

## 🔗 Related Files

- `iot_dashboard.py` - Main Flask server
- `static/mobile.html` - Mobile camera UI
- `best.pt` - YOLO detection model
- `static/detections/` - Saved detection images

---

**Status**: ✅ Ready to use
**Server**: Running on http://localhost:5000
**Last Updated**: 2026-04-11
