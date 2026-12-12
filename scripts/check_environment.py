"""Check that the Python environment has everything the project needs.

Run from the project root:
    python scripts/check_environment.py
"""

import importlib
import sys
from pathlib import Path

# Packages the project needs, as (import name, display name) pairs.
REQUIRED_PACKAGES = [
    ("ultralytics", "Ultralytics (YOLO)"),
    ("torch", "PyTorch"),
    ("cv2", "OpenCV"),
    ("numpy", "NumPy"),
    ("yaml", "PyYAML"),
]

# Model weights expected in the models/ folder (not committed to git).
EXPECTED_WEIGHTS = Path("models") / "yolov8n.pt"


def check_packages() -> bool:
    """Try to import each required package and print its version.

    Returns True only if every package imports successfully.
    """
    all_ok = True
    for import_name, display_name in REQUIRED_PACKAGES:
        try:
            module = importlib.import_module(import_name)
            version = getattr(module, "__version__", "unknown version")
            print(f"[OK]      {display_name}: {version}")
        except ImportError as error:
            all_ok = False
            print(f"[MISSING] {display_name}: {error}")
    return all_ok


def check_gpu() -> None:
    """Report whether PyTorch can use a CUDA GPU. CPU-only is still valid."""
    try:
        import torch

        if torch.cuda.is_available():
            print(f"[INFO]    CUDA GPU available: {torch.cuda.get_device_name(0)}")
        else:
            print("[INFO]    No CUDA GPU detected; the project will run on CPU.")
    except ImportError:
        print("[INFO]    Skipped GPU check because PyTorch is not installed.")


def check_weights() -> bool:
    """Check that the YOLO weights file exists."""
    if EXPECTED_WEIGHTS.exists():
        size_mb = EXPECTED_WEIGHTS.stat().st_size / (1024 * 1024)
        print(f"[OK]      Model weights found: {EXPECTED_WEIGHTS} ({size_mb:.1f} MB)")
        return True
    print(f"[MISSING] Model weights not found at: {EXPECTED_WEIGHTS}")
    return False


def main() -> int:
    """Run all checks and return an exit code (0 = all good)."""
    print(f"Python executable: {sys.executable}")
    print(f"Python version:    {sys.version.split()[0]}")
    print("-" * 60)

    packages_ok = check_packages()
    check_gpu()
    weights_ok = check_weights()

    print("-" * 60)
    if packages_ok and weights_ok:
        print("Environment check PASSED.")
        return 0
    print("Environment check FAILED. Review the [MISSING] lines above.")
    return 1


if __name__ == "__main__":
    sys.exit(main())