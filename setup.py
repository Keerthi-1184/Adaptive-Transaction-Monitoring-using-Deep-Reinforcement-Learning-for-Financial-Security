"""
Setup script for Fraud Detection DRL Project
Installs dependencies and sets up the project structure
"""

import os
import subprocess
import sys


def check_python_version():
    """Check if Python version is 3.8+"""
    if sys.version_info < (3, 8):
        print("❌ Python 3.8 or higher is required")
        print(f"Current version: {sys.version}")
        return False
    print(f"✓ Python {sys.version.split()[0]} detected")
    return True


def install_requirements():
    """Install required packages"""
    print("\n[2/3] Installing dependencies...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--upgrade", "pip"])
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✓ Dependencies installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Error installing dependencies: {e}")
        return False


def create_directories():
    """Create necessary directories"""
    print("\n[3/3] Creating project directories...")
    directories = [
        "Models/trained_models",
        "Models/extracted",
        "logs",
        "src",
        "static/css",
        "static/js",
        "templates"
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"✓ Created {directory}/")
    
    return True


def main():
    """Main setup function"""
    print("=" * 60)
    print("Fraud Detection DRL Project Setup")
    print("=" * 60)
    
    # Check Python version
    print("\n[1/3] Checking Python version...")
    if not check_python_version():
        sys.exit(1)
    
    # Install requirements
    if not install_requirements():
        print("\n⚠️  Some dependencies failed to install. Please install manually:")
        print("   pip install -r requirements.txt")
    
    # Create directories
    if not create_directories():
        print("\n⚠️  Some directories could not be created")
    
    print("\n" + "=" * 60)
    print("Setup Complete!")
    print("=" * 60)
    print("\nNext steps:")
    print("1. Train the DRL model: python train_drl_model.py")
    print("2. Run the application: python app.py")
    print("3. Access dashboard: http://localhost:5000")
    print("\nFor more information, see README.md")


if __name__ == "__main__":
    main()