import importlib.util, sys

pkgs = ['torch', 'torchvision', 'yaml', 'seaborn', 'pandas', 'matplotlib',
        'scipy', 'requests', 'tqdm', 'tensorboard', 'psutil', 'PIL', 'cv2',
        'numpy', 'thop']
for p in pkgs:
    spec = importlib.util.find_spec(p)
    print(f"{p}: {'OK' if spec else 'MISSING'}")

# Try torch import
print("\n--- Torch Import Test ---")
try:
    import torch
    print(f"torch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA version: {torch.version.cuda}")
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("Running CPU-only mode")
except Exception as e:
    print(f"torch IMPORT ERROR: {e}")

print("\n--- CUDA System Check ---")
import subprocess
result = subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version,memory.total', '--format=csv,noheader'],
                       capture_output=True, text=True)
if result.returncode == 0:
    print(f"GPU found: {result.stdout.strip()}")
else:
    print("nvidia-smi not found or no GPU detected")
