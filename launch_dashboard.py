"""
Simple launcher script for the Federated Learning Dashboard
"""

import subprocess
import sys
import webbrowser
import time
from pathlib import Path


def check_dependencies():
    """Check if required packages are installed"""
    required = ["streamlit", "torch", "matplotlib", "pandas"]
    missing = []
    
    for package in required:
        try:
            __import__(package)
        except ImportError:
            missing.append(package)
    
    if missing:
        print("❌ Missing dependencies:", ", ".join(missing))
        print("\n📦 Installing missing packages...")
        subprocess.check_call([sys.executable, "-m", "pip", "install"] + missing)
        print("✅ Dependencies installed!")
    else:
        print("✅ All dependencies are installed!")


def launch_dashboard():
    """Launch the Streamlit dashboard"""
    print("\n" + "="*60)
    print("🏥 Federated Learning Medical Image Compression Dashboard")
    print("="*60 + "\n")
    
    print("🚀 Starting dashboard server...")
    print("📍 URL: http://localhost:8501")
    print("⌨️  Press Ctrl+C to stop the server\n")
    
    # Launch Streamlit
    try:
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", "app.py",
            "--server.headless", "false"
        ])
    except KeyboardInterrupt:
        print("\n\n✅ Dashboard stopped successfully!")
    except Exception as e:
        print(f"\n❌ Error launching dashboard: {e}")
        print("\n💡 Try running manually:")
        print("   streamlit run app.py")


if __name__ == "__main__":
    print("🔍 Checking dependencies...")
    check_dependencies()
    
    print("\n" + "-"*60)
    launch_dashboard()
