"""
FastAPI Backend for Brain Tumor Detection System.
Serves predictions and Grad-CAM visualizations.
"""

import os
import sys
import io
import base64
import json
import traceback
import numpy as np
from PIL import Image

import torch
import torch.nn.functional as F

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse

# Add project root to path
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from data.preprocess import get_val_transforms, DISPLAY_NAMES, IMG_SIZE
from models import HybridFusionModel
from backend.gradcam import GradCAM


# ─── App Configuration ────────────────────────────────────────────────────────
app = FastAPI(
    title="Brain Tumor Detection API",
    description="AI-powered brain tumor classification from MRI scans",
    version="1.0.0"
)

# CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve frontend static files
FRONTEND_DIR = os.path.join(ROOT_DIR, "frontend")
if os.path.exists(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

# Serve graphs
GRAPH_DIR = os.path.join(ROOT_DIR, "graphs")
if os.path.exists(GRAPH_DIR):
    app.mount("/graphs", StaticFiles(directory=GRAPH_DIR), name="graphs")


# ─── Model Loading ────────────────────────────────────────────────────────────
MODEL = None
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
GRAD_CAM = None
TRANSFORM = get_val_transforms(IMG_SIZE)

CLASS_NAMES = ['Glioma Tumor', 'Meningioma Tumor', 'No Tumor', 'Pituitary Tumor']
CLASS_DESCRIPTIONS = {
    'Glioma Tumor': 'Gliomas are tumors that arise from glial cells in the brain. They can be low-grade (slow-growing) or high-grade (aggressive). Common symptoms include headaches, seizures, and cognitive changes.',
    'Meningioma Tumor': 'Meningiomas develop from the meninges, the membranes surrounding the brain and spinal cord. Most are benign and slow-growing. Symptoms depend on location and size.',
    'No Tumor': 'No tumor detected in the MRI scan. The brain appears normal without any visible masses or abnormalities.',
    'Pituitary Tumor': 'Pituitary tumors (adenomas) develop in the pituitary gland at the base of the brain. They can affect hormone production and vision. Most are benign.'
}


def load_model():
    """Load the trained model."""
    global MODEL, GRAD_CAM

    model_path = os.path.join(ROOT_DIR, "saved_models", "HybridFusion_best.pth")

    # Try to load HybridFusion first, then fall back to other models
    model_paths = [
        ("HybridFusion", os.path.join(ROOT_DIR, "saved_models", "HybridFusion_best.pth")),
        ("AttentionCNN", os.path.join(ROOT_DIR, "saved_models", "AttentionCNN_best.pth")),
        ("ResidualCNN", os.path.join(ROOT_DIR, "saved_models", "ResidualCNN_best.pth")),
        ("SimpleCNN", os.path.join(ROOT_DIR, "saved_models", "SimpleCNN_best.pth")),
    ]

    for model_name, path in model_paths:
        if os.path.exists(path):
            print(f"[INFO] Loading model: {model_name} from {path}")
            try:
                if model_name == "HybridFusion":
                    MODEL = HybridFusionModel(num_classes=4)
                elif model_name == "AttentionCNN":
                    from models import AttentionCNN
                    MODEL = AttentionCNN(num_classes=4)
                elif model_name == "ResidualCNN":
                    from models import ResidualCNN
                    MODEL = ResidualCNN(num_classes=4)
                else:
                    from models import SimpleCNN
                    MODEL = SimpleCNN(num_classes=4)

                checkpoint = torch.load(path, map_location=DEVICE, weights_only=False)
                MODEL.load_state_dict(checkpoint['model_state_dict'])
                MODEL = MODEL.to(DEVICE)
                MODEL.eval()

                # Initialize Grad-CAM
                try:
                    GRAD_CAM = GradCAM(MODEL)
                except Exception as e:
                    print(f"[WARNING] Grad-CAM initialization failed: {e}")
                    GRAD_CAM = None

                print(f"[INFO] Model loaded successfully! (Val Acc: {checkpoint.get('val_acc', 'N/A')})")
                return True
            except Exception as e:
                print(f"[WARNING] Failed to load {model_name}: {e}")
                continue

    print("[WARNING] No trained model found. Running in demo mode.")
    print("[INFO] Train a model first: python train_model.py")
    return False


# ─── API Endpoints ────────────────────────────────────────────────────────────
@app.on_event("startup")
async def startup():
    load_model()


@app.get("/")
async def root():
    """Serve the frontend."""
    index_path = os.path.join(FRONTEND_DIR, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"message": "Brain Tumor Detection API", "status": "running"}


@app.get("/api/health")
async def health():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "model_loaded": MODEL is not None,
        "device": str(DEVICE),
        "gradcam_available": GRAD_CAM is not None
    }


@app.get("/api/classes")
async def get_classes():
    """Get class names and descriptions."""
    return {
        "classes": CLASS_NAMES,
        "descriptions": CLASS_DESCRIPTIONS
    }


@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    """
    Predict brain tumor class from MRI image.
    Returns prediction, confidence, probabilities, and Grad-CAM visualization.
    """
    if MODEL is None:
        raise HTTPException(
            status_code=503,
            detail="No trained model available. Please train a model first using: python train_model.py"
        )

    # Validate file type
    if not file.content_type or not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image (JPEG, PNG)")

    try:
        # Read and process image
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert('RGB')
        original_image = np.array(image)

        # Preprocess for model
        input_tensor = TRANSFORM(image).unsqueeze(0).to(DEVICE)

        # Get prediction
        with torch.no_grad():
            outputs = MODEL(input_tensor)
            probabilities = F.softmax(outputs, dim=1)[0]
            predicted_class = probabilities.argmax().item()
            confidence = probabilities[predicted_class].item()

        # Get all class probabilities
        class_probs = {}
        for i, name in enumerate(CLASS_NAMES):
            class_probs[name] = round(probabilities[i].item() * 100, 2)

        # Generate Grad-CAM
        gradcam_base64 = None
        if GRAD_CAM is not None:
            try:
                input_cam = TRANSFORM(image).unsqueeze(0).to(DEVICE)
                cam, _, _ = GRAD_CAM.generate(input_cam, target_class=predicted_class)

                # Resize original image
                original_resized = cv2.resize(original_image, (IMG_SIZE, IMG_SIZE))
                overlay, _ = GRAD_CAM.overlay_heatmap(original_resized, cam)

                # Convert to base64
                overlay_pil = Image.fromarray(overlay)
                buffer = io.BytesIO()
                overlay_pil.save(buffer, format='PNG')
                gradcam_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
            except Exception as e:
                print(f"[WARNING] Grad-CAM generation failed: {e}")
                traceback.print_exc()

        # Prepare response
        response = {
            "success": True,
            "prediction": CLASS_NAMES[predicted_class],
            "confidence": round(confidence * 100, 2),
            "class_probabilities": class_probs,
            "description": CLASS_DESCRIPTIONS[CLASS_NAMES[predicted_class]],
            "gradcam": gradcam_base64,
            "tumor_detected": predicted_class != 2  # 2 = No Tumor
        }

        return JSONResponse(content=response)

    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


@app.get("/api/graphs")
async def list_graphs():
    """List all available training graphs."""
    if not os.path.exists(GRAPH_DIR):
        return {"graphs": []}

    graphs = []
    for f in sorted(os.listdir(GRAPH_DIR)):
        if f.endswith('.png'):
            graphs.append({
                "name": f.replace('.png', '').replace('_', ' ').title(),
                "filename": f,
                "url": f"/graphs/{f}"
            })

    return {"graphs": graphs}


@app.get("/api/model-info")
async def model_info():
    """Get information about the loaded model."""
    if MODEL is None:
        return {"loaded": False, "message": "No model loaded"}

    total_params = sum(p.numel() for p in MODEL.parameters())
    trainable_params = sum(p.numel() for p in MODEL.parameters() if p.requires_grad)

    # Load eval results if available
    eval_results = {}
    for name in ['HybridFusion', 'AttentionCNN', 'ResidualCNN', 'SimpleCNN']:
        path = os.path.join(ROOT_DIR, "saved_models", f"{name}_eval_results.json")
        if os.path.exists(path):
            with open(path) as f:
                eval_results[name] = json.load(f)

    return {
        "loaded": True,
        "model_name": getattr(MODEL, 'model_name', MODEL.__class__.__name__),
        "total_parameters": f"{total_params:,}",
        "trainable_parameters": f"{trainable_params:,}",
        "device": str(DEVICE),
        "classes": CLASS_NAMES,
        "eval_results": eval_results
    }


# Import cv2 for Grad-CAM overlay
try:
    import cv2
except ImportError:
    print("[WARNING] OpenCV not installed. Grad-CAM overlay may not work.")
    cv2 = None


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.app:app", host="0.0.0.0", port=8000, reload=True)
