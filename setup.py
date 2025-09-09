#!/usr/bin/env python3
"""
Setup script for Data Agent project
"""

import subprocess
import sys
import os
from pathlib import Path

def install_requirements():
    """Install required packages"""
    print("Installing required packages...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✓ Requirements installed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Error installing requirements: {e}")
        return False

def create_env_file():
    """Create .env file from example if it doesn't exist"""
    env_file = Path(".env")
    example_file = Path(".env.example")
    
    if not env_file.exists() and example_file.exists():
        try:
            env_file.write_text(example_file.read_text())
            print("✓ Created .env file from example")
            print("  Please edit .env file and add your API keys!")
            return True
        except Exception as e:
            print(f"✗ Error creating .env file: {e}")
            return False
    elif env_file.exists():
        print("✓ .env file already exists")
        return True
    else:
        print("✗ No .env.example file found")
        return False

def create_data_directory():
    """Create data directory"""
    data_dir = Path("data")
    try:
        data_dir.mkdir(exist_ok=True)
        print("✓ Data directory created")
        return True
    except Exception as e:
        print(f"✗ Error creating data directory: {e}")
        return False

def check_python_version():
    """Check if Python version is 3.10+"""
    version = sys.version_info
    if version.major == 3 and version.minor >= 10:
        print(f"✓ Python {version.major}.{version.minor}.{version.micro} is compatible")
        return True
    else:
        print(f"✗ Python {version.major}.{version.minor}.{version.micro} is not compatible")
        print("  Please use Python 3.10 or higher")
        return False

def main():
    """Main setup function"""
    print("🚀 Setting up Data Agent project...\n")
    
    success = True
    
    # Check Python version
    if not check_python_version():
        success = False
    
    # Create directories
    if not create_data_directory():
        success = False
    
    # Install requirements
    if not install_requirements():
        success = False
    
    # Create .env file
    if not create_env_file():
        success = False
    
    print("\n" + "="*50)
    if success:
        print("🎉 Setup completed successfully!")
        print("\nNext steps:")
        print("1. Edit .env file and add your OpenAI or Anthropic API key")
        print("2. Run: python main.py")
        print("3. Start asking questions about your data!")
    else:
        print("❌ Setup completed with errors")
        print("Please resolve the issues above and try again")
    
    print("="*50)

if __name__ == "__main__":
    main()
