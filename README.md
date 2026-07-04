# 🧠 NeuroScan AI — Brain Tumor Detection System

An AI-powered full-stack brain tumor detection system that classifies MRI scans into **4 categories**: Glioma, Meningioma, No Tumor, and Pituitary tumors using a **hybrid fusion** of 5 deep learning architectures.

---

## 📁 Project Structure

```
MINI_PROJECT/
├── models/                      # Deep learning model architectures
│   ├── cnn.py                   # Simple CNN
│   ├── residual_cnn.py          # Residual CNN (ResNet-style)
│   ├── attention_cnn.py         # Attention CNN with CBAM
│   ├── transformer_encoder.py   # CNN + Transformer Encoder
│   ├── vit.py                   # Vision Transformer (ViT)
│   └── hybrid_fusion.py        # Hybrid Fusion Model (all 5 combined)
│
├── data/                        # Dataset handling
│   ├── download.py              # Automatic Kaggle dataset download
│   ├── preprocess.py            # Image transforms & augmentation
│   └── dataset.py               # PyTorch Dataset & DataLoaders
│
├── training/                    # Training utilities
│   ├── train.py                 # Trainer class with Adam optimizer
│   ├── evaluate.py              # Evaluation & metrics
│   └── visualize.py             # 8 types of training graphs
│
├── backend/                     # FastAPI REST API
│   ├── app.py                   # API server with prediction endpoint
│   └── gradcam.py               # Grad-CAM visualization
│
├── frontend/                    # Web UI (HTML/CSS/JS)
│   ├── index.html               # Main page
│   ├── style.css                # Dark theme styling
│   └── script.js                # Frontend logic
│
├── saved_models/                # Trained model checkpoints
├── graphs/                      # Training/evaluation graphs
├── dataset/                     # MRI dataset (auto-downloaded)
│
├── train_model.py               # Main training script
├── run_server.py               # Server launch script
└── requirements.txt             # Python dependencies
```

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the Model

```bash
# Train all models (recommended)
python train_model.py

# Train a specific model
python train_model.py --model SimpleCNN

# Custom training parameters
python train_model.py --model HybridFusion --epochs 50 --batch_size 16 --lr 0.0005
```

The dataset will be **automatically downloaded** from Kaggle on first run.

### 3. Start the Web Server

```bash
python run_server.py
```

Open **http://localhost:8000** in your browser.

---

## 🏗️ Model Architectures

| Model | Description |
|-------|-------------|
| **SimpleCNN** | 4-block CNN with batch normalization & dropout |
| **ResidualCNN** | ResNet-style with skip connections |
| **AttentionCNN** | CBAM (Channel + Spatial Attention) modules |
| **TransformerEncoder** | CNN backbone + Transformer Encoder with CLS token |
| **VisionTransformer** | Pure ViT with patch embedding & self-attention |
| **HybridFusion** | All 5 models with learnable attention-based fusion |

---

## 📊 8 Types of Graphs

1. **Training & Validation Loss** — Loss convergence over epochs
2. **Training & Validation Accuracy** — Accuracy progression
3. **Confusion Matrix** — Class-wise prediction heatmap
4. **Per-Class Accuracy** — Bar chart for each tumor class
5. **ROC Curves** — One-vs-Rest AUC for all classes
6. **Learning Rate Schedule** — LR decay visualization
7. **Precision, Recall & F1-Score** — Per-class metric comparison
8. **Prediction Distribution** — Actual vs Predicted class distribution

---

## 🔧 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Serve frontend |
| `/api/health` | GET | Health check & model status |
| `/api/predict` | POST | Upload MRI → Get prediction |
| `/api/graphs` | GET | List training graphs |
| `/api/classes` | GET | Get class names & descriptions |
| `/api/model-info` | GET | Model architecture details |

---

## 🩺 Grad-CAM

The system includes **Gradient-weighted Class Activation Mapping** to visualize which regions of the MRI scan the model focuses on for its prediction.

---

## ⚠️ Disclaimer

This system is for **research and educational purposes only**. It is NOT a substitute for professional medical diagnosis. Always consult a qualified healthcare provider.
