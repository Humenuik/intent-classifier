#!/bin/bash
# Installation script for Intent Classifier with CUDA 12.9 support

echo "========================================="
echo "Intent Classifier Installation"
echo "========================================="
echo ""

echo "Step 1: Installing PyTorch with CUDA 12.9 support..."
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu129

if [ $? -ne 0 ]; then
    echo "ERROR: Failed to install PyTorch with CUDA support"
    exit 1
fi

echo ""
echo "Step 2: Installing remaining dependencies..."
pip install -r requirements.txt

if [ $? -ne 0 ]; then
    echo "ERROR: Failed to install requirements"
    exit 1
fi

echo ""
echo "========================================="
echo "Installation Complete!"
echo "========================================="
echo ""
echo "Verifying CUDA availability..."
python -c "import torch; print(f'CUDA Available: {torch.cuda.is_available()}'); print(f'CUDA Version: {torch.version.cuda}' if torch.cuda.is_available() else 'No CUDA')"

echo ""
echo "You can now run the classifier with:"
echo "python -m src.main --input data/data.csv"
echo ""
