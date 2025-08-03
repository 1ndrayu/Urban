#!/usr/bin/env python3
"""
Launcher script for the Urban Planning Neural Network Streamlit App
"""

import subprocess
import sys
import os

def main():
    """Launch the Streamlit app"""
    print("🏙️ Urban Planning Neural Network")
    print("=" * 40)
    print("Starting Streamlit app...")
    print("The app will open in your default web browser.")
    print("If it doesn't open automatically, go to: http://localhost:8501")
    print("\nPress Ctrl+C to stop the app.")
    print("=" * 40)
    
    try:
        # Run streamlit app
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", "app.py",
            "--server.port", "8501",
            "--server.address", "localhost"
        ])
    except KeyboardInterrupt:
        print("\n🛑 App stopped by user.")
    except Exception as e:
        print(f"❌ Error running app: {e}")
        print("Make sure you have installed all requirements:")
        print("pip install -r requirements.txt")

if __name__ == "__main__":
    main() 