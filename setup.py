"""
Setup and validation script for TrustGraph-AI
Checks dependencies, environment variables, and creates necessary directories.
"""

import os
import sys
import subprocess
from pathlib import Path


def check_python_version() -> bool:
    """Check if Python version is 3.8 or higher."""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print(f"❌ Python 3.8+ required. Current version: {version.major}.{version.minor}")
        return False
    print(f"✅ Python version: {version.major}.{version.minor}.{version.micro}")
    return True


def check_dependencies() -> bool:
    """Check if required packages are installed."""
    required_packages = [
        ("langgraph", "langgraph"),
        ("langchain", "langchain"),
        ("langchain_openai", "langchain_openai"),
        ("langchain_community", "langchain_community"),
        ("chromadb", "chromadb"),
        ("tavily_python", "tavily"),
        ("python_dotenv", "dotenv")
    ]
    
    missing = []
    for package_name, import_name in required_packages:
        try:
            __import__(import_name)
            print(f"✅ {package_name} is installed")
        except ImportError:
            missing.append(package_name)
            print(f"❌ {package_name} is NOT installed")
    
    if missing:
        print(f"\n⚠️  Missing packages: {', '.join(missing)}")
        print("Run: pip install -r requirements.txt")
        return False
    return True


def check_env_file() -> bool:
    """Check if .env file exists and has required keys."""
    env_path = Path(".env")
    
    if not env_path.exists():
        print("⚠️  .env file not found")
        print("   Create a .env file with your API keys (see env.example)")
        return False
    
    print("✅ .env file exists")
    
    # Check for required keys
    from dotenv import load_dotenv
    load_dotenv()
    
    openai_key = os.getenv("OPENAI_API_KEY")
    tavily_key = os.getenv("TAVILY_API_KEY")
    
    if not openai_key or openai_key == "your_openai_api_key_here" or openai_key.strip() == "":
        print("❌ OPENAI_API_KEY not set or using placeholder")
        return False
    print("✅ OPENAI_API_KEY is set")
    
    if not tavily_key or tavily_key == "your_tavily_api_key_here":
        print("⚠️  TAVILY_API_KEY not set (web search will be limited)")
    else:
        print("✅ TAVILY_API_KEY is set")
    
    return True


def create_directories() -> None:
    """Create necessary directories if they don't exist."""
    directories = ["knowledge", "chroma_db"]
    
    for dir_name in directories:
        dir_path = Path(dir_name)
        if not dir_path.exists():
            dir_path.mkdir(parents=True, exist_ok=True)
            print(f"✅ Created directory: {dir_name}/")
        else:
            print(f"✅ Directory exists: {dir_name}/")


def main():
    """Run all setup checks."""
    print("=" * 60)
    print("TrustGraph-AI Setup Validation")
    print("=" * 60)
    print()
    
    all_checks_passed = True
    
    # Check Python version
    print("Checking Python version...")
    if not check_python_version():
        all_checks_passed = False
    print()
    
    # Check dependencies
    print("Checking dependencies...")
    if not check_dependencies():
        all_checks_passed = False
    print()
    
    # Create directories
    print("Creating directories...")
    create_directories()
    print()
    
    # Check environment
    print("Checking environment configuration...")
    env_ok = check_env_file()
    if not env_ok:
        all_checks_passed = False
    print()
    
    # Summary
    print("=" * 60)
    if all_checks_passed:
        print("✅ All checks passed! You're ready to run TrustGraph-AI.")
        print("   Run: python main.py")
    else:
        print("⚠️  Some checks failed. Please fix the issues above.")
    print("=" * 60)


if __name__ == "__main__":
    main()

