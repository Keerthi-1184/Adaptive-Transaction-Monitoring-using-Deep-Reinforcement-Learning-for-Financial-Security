"""
Verification script to check if all dependencies are installed correctly
"""

import sys
import importlib

def check_package(package_name, import_name=None):
    """Check if a package is installed"""
    if import_name is None:
        import_name = package_name
    
    try:
        importlib.import_module(import_name)
        print(f"[OK] {package_name}")
        return True
    except ImportError:
        print(f"[MISSING] {package_name} - NOT INSTALLED")
        return False

def main():
    """Check all required packages"""
    print("=" * 60)
    print("Verifying Installation")
    print("=" * 60)
    print(f"\nPython Version: {sys.version.split()[0]}\n")
    
    packages = [
        ("Flask", "flask"),
        ("NumPy", "numpy"),
        ("Pandas", "pandas"),
        ("Scikit-learn", "sklearn"),
        ("Stable-Baselines3", "stable_baselines3"),
        ("Gymnasium", "gymnasium"),
        ("TensorFlow", "tensorflow"),
        ("PyTorch", "torch"),
        ("Matplotlib", "matplotlib"),
    ]
    
    results = []
    for name, import_name in packages:
        results.append(check_package(name, import_name))
    
    print("\n" + "=" * 60)
    if all(results):
        print("[SUCCESS] All packages installed successfully!")
        print("=" * 60)
        print("\nNext steps:")
        print("1. Train model: python train_drl_model.py")
        print("2. Run app: python app.py")
        return 0
    else:
        print("[WARNING] Some packages are missing")
        print("=" * 60)
        print("\nInstall missing packages:")
        print("pip install -r requirements.txt")
        return 1

if __name__ == "__main__":
    sys.exit(main())