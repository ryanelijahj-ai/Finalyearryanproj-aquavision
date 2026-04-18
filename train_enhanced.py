"""
Enhanced Training Script for Waste Classification
- Better hyperparameters
- Data augmentation
- Early stopping
- Training visualization
"""

from ultralytics import YOLO
import yaml
import os

# ===============================
# CONFIGURATION
# ===============================
DATA_CONFIG = "data.yaml"
MODEL_SIZE = "yolov8m.pt"  # Upgrade to medium model for better accuracy
EPOCHS = 150
IMAGE_SIZE = 640
BATCH_SIZE = 16
PATIENCE = 30  # Early stopping patience

# ===============================
# TRAINING PARAMETERS
# ===============================
def train_model():
    print("=" * 50)
    print("Starting Enhanced Training...")
    print("=" * 50)
    
    # Load model
    print(f"Loading {MODEL_SIZE} model...")
    model = YOLO(MODEL_SIZE)
    
    # Training with enhanced parameters
    results = model.train(
        # Data configuration
        data=DATA_CONFIG,
        
        # Training epochs
        epochs=EPOCHS,
        patience=PATIENCE,
        
        # Image settings
        imgsz=IMAGE_SIZE,
        
        # Batch size (adjust based on GPU memory)
        batch=BATCH_SIZE,
        
        # Device
        device="cpu",
        
        # Optimizer settings
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        
        # Data augmentation (key for better generalization)
        augment=True,
        mosaic=1.0,       # Mosaic augmentation
        mixup=0.15,       # Mixup augmentation
        copy_paste=0.1,  # Copy-paste augmentation
        hsv_h=0.015,     # Hue augmentation
        hsv_s=0.7,       # Saturation augmentation
        hsv_v=0.4,       # Value augmentation
        degrees=10.0,    # Rotation
        translate=0.1,   # Translation
        scale=0.5,       # Scale
        shear=2.0,       # Shear
        flipud=0.0,      # Flip vertical
        fliplr=0.5,      # Flip horizontal
        blur=0.01,       # Blur
        erf=0.0,
        exist_ok=True,  # Overwrite existing
        verbose=True,
        
        # Additional settings
        seed=42,         # Reproducibility
        rect=False,      # Rectangular training
        cos_lr=True,    # Cosine learning rate
        close_mosaic=10, # Disable mosaic in last epochs
        resume=False,
        
        # Loss weights
        box=7.5,
        cls=0.5,
        dfl=1.5,
    )
    
    print("=" * 50)
    print("Training Complete!")
    print("=" * 50)
    
    # Print best metrics
    if results:
        print(f"\nBest metrics:")
        print(f"  mAP50: {results.box.map50:.4f}")
        print(f"  mAP50-95: {results.box.map:.4f}")
        print(f"  Precision: {results.box.mp:.4f}")
        print(f"  Recall: {results.box.mr:.4f}")
    
    return results

# ===============================
# VALIDATE MODEL
# ===============================
def validate_model(model_path="best.pt"):
    print("Validating model...")
    model = YOLO(model_path)
    
    metrics = model.val(
        data=DATA_CONFIG,
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        device="cpu",
        verbose=True
    )
    
    print(f"\nValidation Results:")
    print(f"  mAP50: {metrics.box.map50:.4f}")
    print(f"  mAP50-95: {metrics.box.map:.4f}")
    print(f"  Precision: {metrics.box.mp:.4f}")
    print(f"  Recall: {metrics.box.mr:.4f}")
    
    return metrics

# ===============================
# EXPORT MODEL
# ===============================
def export_model(model_path="best.pt", format="onnx"):
    print(f"Exporting model to {format}...")
    model = YOLO(model_path)
    
    model.export(
        format=format,
        imgsz=IMAGE_SIZE,
        dynamic=False,
        simplify=True,
        opset=12
    )
    
    print(f"Model exported successfully!")

# ===============================
# MAIN
# ===============================
if __name__ == "__main__":
    # Train the model
    train_model()
    
    # Validate
    validate_model()
    
    # Export to ONNX for deployment
    export_model(format="onnx")
    
    print("\n✅ Training pipeline complete!")
    print("📁 Check 'runs/detect/train' for training results")
    print("📁 Best model saved as 'best.pt'")

