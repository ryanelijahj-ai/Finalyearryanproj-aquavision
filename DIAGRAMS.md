# 🏗️ Waste Classification System - All Diagrams

## System Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        WASTE CLASSIFICATION SYSTEM                          │
└─────────────────────────────────────────────────────────────────────────────┘

                            ┌─────────────────────┐
                            │   USER INTERFACE    │
                            │   (app_enhanced.py) │
                            └──────────┬──────────┘
                                       │
           ┌───────────────────────────┼───────────────────────────┐
           │                           │                           │
           ▼                           ▼                           ▼
┌─────────────────────┐    ┌─────────────────────┐    ┌─────────────────────┐
│   WEBCAM INPUT     │    │   IMAGE UPLOAD      │    │   VIDEO/BATCH       │
│   (Real-time)      │    │   (Single Image)    │    │   (Multiple)        │
└─────────┬──────────┘    └──────────┬──────────┘    └──────────┬──────────┘
          │                            │                           │
          └────────────────────────────┼───────────────────────────┘
                                       │
                                       ▼
                        ┌──────────────────────────────┐
                        │      YOLO MODEL (best.pt)    │
                        │   Object Detection Engine    │
                        └──────────────┬───────────────┘
                                       │
                    ┌──────────────────┼──────────────────┐
                    │                  │                  │
                    ▼                  ▼                  ▼
        ┌───────────────────┐  ┌───────────────────┐  ┌───────────────────┐
        │  BIODEGRADABLE   │  │NON-BIODEGRADABLE  │  │   STATISTICS      │
│   (Bio Box)       │
        └───────────────────┘  └───────────────────┘  └───────────────────┘
                    │                  │                  │
                    └──────────────────┼──────────────────┘
                                       │
          ┌─────────────────────────────┼─────────────────────────────┐
          │                             │                             │
          ▼                             ▼                             ▼
┌─────────────────────┐    ┌─────────────────────┐    ┌─────────────────────┐
│   GUI DISPLAY      │    │  TELEGRAM BOT       │    │   CSV EXPORT        │
│   (Tkinter)        │    │  (Notifications)    │    │   (Reports)         │
└─────────────────────┘    └─────────────────────┘    └─────────────────────┘
```

---

## Training Pipeline Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        TRAINING PIPELINE (train_enhanced.py)                │
└─────────────────────────────────────────────────────────────────────────────┘

        ┌─────────────────┐
        │  Dataset (YAML) │
        │  - Train Images │
        │  - Val Images   │
        │  - Labels       │
        └────────┬────────┘
                 │
                 ▼
┌────────────────────────────────────────────────────────────────────────────┐
│                        DATA AUGMENTATION                                   │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐          │
│  │  MOSAIC  │ │  MIXUP   │ │ COPY/    │ │   HSV    │ │  FLIP/   │          │
│  │          │ │          │ │ PASTE    │ │ AUGMENT  │ │ ROTATE   │          │
│  └──────────┘ └──────────┘ └──────────┘ └──────────┘ └──────────┘          │
└────────────────────────────────────────────────────────────────────────────┘
                 │
                 ▼
        ┌─────────────────┐
        │ YOLOv8m Model  │
        │ (Medium)        │
        └────────┬────────┘
                 │
                 ▼
    ┌────────────────────────┐
    │   TRAINING EPOCHS     │
    │   - 150 Epochs        │
    │   - Early Stopping    │
    │   - AdamW Optimizer   │
    └────────┬───────────────┘
             │
             ▼
    ┌────────────────────────┐
    │   MODEL VALIDATION     │
    │   - mAP50-95           │
    │   - Precision/Recall  │
    └────────┬───────────────┘
             │
             ▼
    ┌────────────────────────┐
    │   MODEL EXPORT         │
    │   - best.pt            │
    │   - model.onnx         │
    └────────────────────────┘
```

---

## IoT Dashboard Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                     IoT DASHBOARD (iot_dashboard.py)                        │
└─────────────────────────────────────────────────────────────────────────────┘

                         ┌─────────────────────────┐
                         │    FLASK SERVER         │
                         │    Port: 5000           │
                         └────────────┬────────────┘
                                      │
      ┌───────────────────────────────┼───────────────────────────────┐
      │                               │                               │
      ▼                               ▼                               ▼
┌─────────────┐              ┌─────────────┐              ┌─────────────┐
│   /detect   │              │   /stats     │              │ /dashboard  │
│   (POST)    │              │   (GET)      │              │   (GET)     │
└──────┬──────┘              └──────┬──────┘              └──────┬──────┘
       │                            │                             │
       ▼                            ▼                             ▼
┌─────────────┐              ┌─────────────┐              ┌─────────────┐
│ YOLO Model  │              │   Stats     │              │   Web UI    │
│ Detection   │              │   Store     │              │   Charts    │
└──────┬──────┘              └──────┬──────┘              └──────┬──────┘
       │                            │                             │
       ▼                            │                             │
┌─────────────┐                     │                             │
│ Telegram    │                     │                             │
│ Notifications              ┌──────┴──────┐                      │
└─────────────┘              │  CSV File   │                      │
                             │  Storage    │                      │
                             └─────────────┘                      │
```

---

## Component Diagram

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              COMPONENTS                                      │
└─────────────────────────────────────────────────────────────────────────────┘

┌──────────────────┐      ┌──────────────────┐      ┌──────────────────┐
│   Input Layer   │      │  Processing      │      │   Output Layer   │
├──────────────────┤      ├──────────────────┤      ├──────────────────┤
│                  │      │                  │      │                  │
│  • Webcam        │ ───► │  • YOLO Model    │ ───► │  • GUI Display   │
│  • Image Files   │      │  • Detection     │      │  • Notifications │
│  • Video Files   │      │  • Statistics    │      │  • API Response  │
│  • REST API      │      │  • Classification│      │  • Dashboard     │
│                  │      │                  │      │  • CSV Export    │
└──────────────────┘      └──────────────────┘      └──────────────────┘
         │                         │                         │
         ▼                         ▼                         ▼
    [Camera/                   [CPU/GPU]                 [User/Cloud]
     Files]
```

---

## Data Flow Diagram

```
1. IMAGE INPUT
   ┌─────────┐
   │  Image  │ ────► Read Image ────► Preprocessing
   └─────────┘

2. DETECTION
   ┌─────────────┐
   │  YOLO       │ ───► Model Predict ───► Bounding Boxes
   │  best.pt    │ ───► Class Labels ───► Confidence Scores
   └─────────────┘

3. CLASSIFICATION
   ┌────────────────────┐
   │  Classification    │
   ├────────────────────┤
Biodegradable     │ ───► Bio Box ───► Stats +1
   │  Non-Biodegradable │ ───► Red Box ───► Stats +1
   └────────────────────┘

4. OUTPUT
   ┌─────────────────────────────────────────┐
   │  • Display on GUI                       │
   │  • Send Telegram Notification           │
   │  • Save to Statistics                   │
   │  • Export to CSV                        │
   │  • Return API Response                 │
   └─────────────────────────────────────────┘

---

## Workflow Diagram

```mermaid
flowchart TD
    A[User / Mobile Device] --> B[Open Application / Mobile Interface]
    B --> C[Choose Input Method]
    C --> C1[Webcam / Live Camera]
    C --> C2[Mobile Camera Capture]
    C --> C3[Image Upload]

    C1 --> D[Send Frame to Backend]
    C2 --> D
    C3 --> D

    D[YOLOv8 Object Detection] --> E[Waste Classification]
    E --> E1[Biodegradable]
    E --> E2[Non-Biodegradable]

    E --> F[Display Results]
    F --> F1[GUI Output]
    F --> F2[Mobile Dashboard]
    F --> F3[Bounding Boxes + Confidence]

    E --> G[IoT Integration]
    G --> G1[Blynk Cloud]
    G --> G2[Telegram Alerts]

    E --> H[Data Logging & Export]
    H --> H1[Statistics Storage]
    H --> H2[CSV Export]
```
```

---

## Technology Stack

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           TECHNOLOGY STACK                                  │
└─────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────┐
│                           FRONTEND                                           │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐       │
│  │   Tkinter   │  │ CustomTkinter│  │   Chart.js  │  │   HTML/CSS  │       │
│  │  (Python)   │  │  (Python)    │  │  (Dashboard)│  │  (Web UI)   │       │
│  └─────────────┘  └─────────────┘  └─────────────┘  └─────────────┘       │
└─────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────┐
│                           BACKEND                                            │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐       │
│  │   Python    │  │    Flask    │  │   OpenCV    │  │   NumPy     │       │
│  │   3.x       │  │   (API)     │  │  (Image)    │  │  (Array)    │       │
│  └─────────────┘  └─────────────┘  └─────────────┘  └─────────────┘       │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐       │
│  │   Pillow    │  │   SQLite    │  │  requests   │  │  matplotlib │       │
│  │ (Image I/O) │  │ (Storage)   │  │ (HTTP API)  │  │ (Charts)    │       │
│  └─────────────┘  └─────────────┘  └─────────────┘  └─────────────┘       │
└─────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────┐
│                           ML/AI                                              │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐       │
│  │   YOLOv8   │  │ Ultralytics │  │   PyTorch   │  │    ONNX     │       │
│  │  (Model)   │  │   (Framework)│  │  (Backend)  │  │  (Export)   │       │
│  └─────────────┘  └─────────────┘  └─────────────┘  └─────────────┘       │
└─────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────┐
│                           EXTERNAL SERVICES                                  │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐       │
│  │  Telegram   │  │   SMTP      │  │   Blynk    │  │   Slack /   │       │
│  │   Bot API   │  │ (Email)     │  │  (IoT)     │  │  Webhooks   │       │
│  └─────────────┘  └─────────────┘  └─────────────┘  └─────────────┘       │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Logical Flowchart (Mermaid)

```mermaid
graph TD
    %% Styling configurations
    classDef input fill:#e1f5fe,stroke:#01579b,stroke-width:2px;
    classDef process fill:#fff3e0,stroke:#e65100,stroke-width:2px;
    classDef logic fill:#f3e5f5,stroke:#4a148c,stroke-width:2px;
    classDef output fill:#e8f5e9,stroke:#1b5e20,stroke-width:2px;

    %% Input Layer
    subgraph Input ["1. Input Layer"]
        A[Webcam / Video File]:::input --> B[GUI - customtkinter]:::input
        C[HTTP POST Payload]:::input --> D[Flask REST API Gateway]:::input
    end

    %% Processing Layer
    subgraph Processing ["2. Deep Learning Inference Model"]
        B --> E[Image Array Preprocessing]:::process
        D --> E
        E --> F[YOLOv8m Tensor Logic]:::process
        F --> G{Confidence >= Threshold?}:::process
    end

    %% Classification Logic
    subgraph Classification ["3. Dictionary Mapping"]
        G -- Yes --> H[Extract Box Vectors & Class IDs]:::logic
        G -- No --> Z[Drop Frame]:::logic
        
        H --> I{Heuristic Evaluation}:::logic
        I -- Organic, Food, Paper --> J[Biodegradable Node]:::logic
        I -- Plastic, Glass, Metal --> K[Non-Biodegradable Node]:::logic
    end

    %% IoT integration and Storage
    subgraph IoT ["4. Telemetry & Hardware Outputs"]
        J --> M[(SQLite Database)]:::output
        K --> M
        
        J --> N[Blynk IoT Cloud]:::output
        K --> N
        N -.-> N1([Servo Motor Routing]):::output
        
        J --> O[Telegram API]:::output
        K --> O
        O -.-> O1([Admin Notifications]):::output
    end

    %% Analytics
    subgraph Dashboard ["5. Web Visualizations"]
        M --> P[Flask /stats API]:::output
        P --> Q[Chart.js Web Dashboard]:::output
    end
```
