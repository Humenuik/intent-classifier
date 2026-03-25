@echo off
REM Installation script for Intent Classifier with CUDA 12.9 support

echo =========================================
echo Intent Classifier Installation
echo =========================================
echo.

echo Step 1: Installing PyTorch with CUDA 12.9 support...
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu129

if %errorlevel% neq 0 (
    echo ERROR: Failed to install PyTorch with CUDA support
    pause
    exit /b %errorlevel%
)

echo.
echo Step 2: Installing remaining dependencies...
pip install -r requirements.txt

if %errorlevel% neq 0 (
    echo ERROR: Failed to install requirements
    pause
    exit /b %errorlevel%
)

echo.
echo =========================================
echo Installation Complete!
echo =========================================
echo.
echo Verifying CUDA availability...
python -c "import torch; print(f'CUDA Available: {torch.cuda.is_available()}'); print(f'CUDA Version: {torch.version.cuda}' if torch.cuda.is_available() else 'No CUDA')"

echo.
echo You can now run the classifier with:
echo python -m src.main --input data/data.csv
echo.
pause
