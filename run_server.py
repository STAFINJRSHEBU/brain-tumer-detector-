"""
Launch script for the Brain Tumor Detection web application.
Starts the FastAPI backend server.

Usage:
    python run_server.py
    python run_server.py --port 8000
"""

import os
import sys
import argparse

# Add project root to path
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT_DIR)


def main():
    parser = argparse.ArgumentParser(description='Brain Tumor Detection Server')
    parser.add_argument('--host', type=str, default='0.0.0.0', help='Host to bind')
    parser.add_argument('--port', type=int, default=8000, help='Port to listen on')
    parser.add_argument('--reload', action='store_true', default=True,
                       help='Enable auto-reload')
    args = parser.parse_args()

    print("=" * 60)
    print("  🧠 NeuroScan AI — Brain Tumor Detection System")
    print("=" * 60)
    print(f"  Server: http://localhost:{args.port}")
    print(f"  API Docs: http://localhost:{args.port}/docs")
    print("=" * 60)

    # Check for trained model
    model_dir = os.path.join(ROOT_DIR, "saved_models")
    if os.path.exists(model_dir) and any(f.endswith('.pth') for f in os.listdir(model_dir)):
        print("  ✅ Trained model found!")
    else:
        print("  ⚠️  No trained model found.")
        print("  Run 'python train_model.py' first to train a model.")
        print("  The UI will still load, but predictions won't work.")
    print("=" * 60 + "\n")

    import uvicorn
    uvicorn.run(
        "backend.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info"
    )


if __name__ == "__main__":
    main()
