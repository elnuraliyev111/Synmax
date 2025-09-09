#!/usr/bin/env python3
"""
Quick Start Script for Data Agent
Automates the setup process and provides guided experience
"""

import subprocess
import sys
import os
from pathlib import Path

def print_header():
    """Print welcome header"""
    print("🚀 Data Agent - Quick Start Setup")
    print("=" * 50)
    print("This script will help you set up and run the Data Agent")
    print("=" * 50)

def check_python():
    """Check Python version"""
    version = sys.version_info
    print(f"🐍 Python version: {version.major}.{version.minor}.{version.micro}")
    
    if version.major == 3 and version.minor >= 10:
        print("✅ Python version is compatible")
        return True
    else:
        print("❌ Python 3.10+ required")
        return False

def install_requirements():
    """Install requirements with user confirmation"""
    print("\n📦 Installing required packages...")
    
    try:
        # Show what will be installed
        with open("requirements.txt", "r") as f:
            packages = f.read().strip().split('\n')
        
        print(f"Will install {len(packages)} packages:")
        for pkg in packages[:5]:  # Show first 5
            print(f"  • {pkg}")
        if len(packages) > 5:
            print(f"  • ... and {len(packages) - 5} more")
        
        response = input("\nProceed with installation? (y/n): ").lower()
        if response != 'y':
            print("⏭️ Skipping package installation")
            return False
        
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✅ Packages installed successfully!")
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install packages: {e}")
        return False
    except FileNotFoundError:
        print("❌ requirements.txt not found")
        return False

def setup_api_keys():
    """Guide user through API key setup"""
    print("\n🔑 Setting up API keys...")
    
    env_file = Path(".env")
    
    if env_file.exists():
        print("✅ .env file already exists")
        
        # Check if keys are set
        with open(env_file, "r") as f:
            content = f.read()
        
        has_openai = "OPENAI_API_KEY=" in content and "your_openai_api_key_here" not in content
        has_anthropic = "ANTHROPIC_API_KEY=" in content and "your_anthropic_api_key_here" not in content
        
        if has_openai or has_anthropic:
            print("✅ API keys appear to be configured")
            return True
        else:
            print("⚠️ API keys not configured in .env file")
    else:
        # Create .env from example
        example_file = Path(".env.example")
        if example_file.exists():
            env_file.write_text(example_file.read_text())
            print("✅ Created .env file from example")
        else:
            # Create basic .env file
            env_content = """# Data Agent API Keys
OPENAI_API_KEY=your_openai_api_key_here
ANTHROPIC_API_KEY=your_anthropic_api_key_here
"""
            env_file.write_text(env_content)
            print("✅ Created basic .env file")
    
    print("\n📝 Please edit the .env file and add your API keys:")
    print("  • Get OpenAI API key from: https://platform.openai.com/api-keys")
    print("  • Get Anthropic API key from: https://console.anthropic.com/")
    print("  • You need at least one API key to use the agent")
    
    input("\nPress Enter after you've added your API key(s)...")
    
    # Verify keys are set
    try:
        from dotenv import load_dotenv
        load_dotenv()
        
        openai_key = os.getenv("OPENAI_API_KEY", "")
        anthropic_key = os.getenv("ANTHROPIC_API_KEY", "")
        
        if (openai_key and openai_key != "your_openai_api_key_here") or \
           (anthropic_key and anthropic_key != "your_anthropic_api_key_here"):
            print("✅ API key(s) configured!")
            return True
        else:
            print("⚠️ No valid API keys found")
            return False
            
    except ImportError:
        print("⚠️ Cannot verify API keys (python-dotenv not installed)")
        return True  # Assume it's okay

def run_quick_test():
    """Run a quick test to verify everything works"""
    print("\n🧪 Running quick test...")
    
    try:
        # Test imports
        sys.path.append(str(Path("src")))
        
        from data_processor import DataProcessor
        from llm_interface import LLMInterface
        
        # Test data processor
        processor = DataProcessor()
        print("✅ Data processor initialized")
        
        # Test LLM interface
        openai_key = os.getenv("OPENAI_API_KEY")
        anthropic_key = os.getenv("ANTHROPIC_API_KEY")
        
        if openai_key or anthropic_key:
            llm = LLMInterface(openai_key=openai_key, anthropic_key=anthropic_key)
            print("✅ LLM interface initialized")
        else:
            print("⚠️ No API keys found - LLM interface not tested")
        
        print("✅ Quick test passed!")
        return True
        
    except Exception as e:
        print(f"❌ Quick test failed: {str(e)}")
        return False

def main():
    """Main quick start process"""
    print_header()
    
    # Check Python version
    if not check_python():
        print("\n❌ Setup failed: Incompatible Python version")
        return
    
    # Install requirements
    if not install_requirements():
        print("\n⚠️ Continuing without installing packages")
    
    # Setup API keys
    if not setup_api_keys():
        print("\n⚠️ Continuing without API keys (some features may not work)")
    
    # Run test
    if run_quick_test():
        print("\n🎉 Setup completed successfully!")
        
        print("\n🚀 You're ready to start using the Data Agent!")
        print("\nNext steps:")
        print("1. Run: python main.py")
        print("2. Ask questions about your data in natural language")
        print("3. The agent will automatically download a sample dataset or you can provide your own")
        
        print("\n📚 Example queries to try:")
        print("  • 'How many records are in the dataset?'")
        print("  • 'What correlations do you see between variables?'")
        print("  • 'Find outliers in the data'")
        print("  • 'What patterns can you identify?'")
        
        # Ask if user wants to start now
        response = input("\nStart the Data Agent now? (y/n): ").lower()
        if response == 'y':
            print("\n🚀 Starting Data Agent...")
            try:
                subprocess.run([sys.executable, "main.py"])
            except KeyboardInterrupt:
                print("\n👋 Thanks for using Data Agent!")
        else:
            print("\n👋 Run 'python main.py' when you're ready!")
    
    else:
        print("\n❌ Setup completed with issues")
        print("Please check the error messages above and try again")

if __name__ == "__main__":
    main()
