#!/usr/bin/env python3
"""
Quick launcher for Human vs AI Pong gameplay
"""

import sys
import os
from pathlib import Path

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

def print_banner():
    """Print game banner"""
    print("""
🏓 HUMAN vs AI PONG 🏓
=====================

Challenge your trained AI agent to epic Pong matches!

Controls:
  W/S or ↑/↓ - Move paddle
  ESC        - Pause game
  F11        - Fullscreen
  R          - Restart match

AI Difficulties:
  🟢 Beginner     - Learning AI (100k training steps)
  🟡 Intermediate - Competent AI (500k training steps)  
  🔴 Expert       - Skilled AI (1M training steps)
  ⚫ Impossible   - Perfect algorithmic AI

Features:
  ✨ Real-time match statistics
  🏆 Tournament mode with achievements
  📊 Performance tracking and analysis
  🎬 Replay system for match review
  📈 Progressive difficulty unlocking
""")

def check_dependencies():
    """Check if required dependencies are installed"""
    missing = []
    
    try:
        import pygame
    except ImportError:
        missing.append("pygame")
    
    try:
        import torch
    except ImportError:
        missing.append("torch")
    
    try:
        import cv2
    except ImportError:
        missing.append("opencv-python")
    
    try:
        import numpy
    except ImportError:
        missing.append("numpy")
    
    return missing

def main():
    """Main launcher"""
    print_banner()
    
    # Check dependencies
    missing_deps = check_dependencies()
    
    if missing_deps:
        print(f"❌ Missing dependencies: {', '.join(missing_deps)}")
        print(f"\nPlease install required packages:")
        print(f"  pip install -r requirements.txt")
        print(f"\nOr install individually:")
        for dep in missing_deps:
            print(f"  pip install {dep}")
        return 1
    
    # Check for trained models
    models_dir = Path("models")
    if not models_dir.exists() or not list(models_dir.glob("*.pth")):
        print("⚠️  No trained AI models found!")
        print("\nTo get AI opponents:")
        print("1. Train your own: python train.py")
        print("2. Or download pre-trained models")
        print("\nYou can still play against the Perfect AI (no model required)")
        print()
    
    # Parse arguments
    args = sys.argv[1:]
    
    if "--help" in args or "-h" in args:
        print("Usage:")
        print("  python play.py [--fullscreen] [--difficulty LEVEL]")
        print("")
        print("Options:")
        print("  --fullscreen    Start in fullscreen mode")
        print("  --difficulty    AI difficulty (beginner/intermediate/expert/impossible)")
        return 0
    
    # Import and run game
    try:
        from human_vs_ai import main as game_main
        
        print("🚀 Starting Human vs AI Pong...")
        print("   Press ESC during gameplay to pause")
        print("   Good luck! 🎮\n")
        
        # Run the game
        return game_main()
        
    except KeyboardInterrupt:
        print("\n👋 Thanks for playing!")
        return 0
    except Exception as e:
        print(f"\n❌ Game failed to start: {e}")
        print("\nTroubleshooting:")
        print("1. Make sure all dependencies are installed")
        print("2. Check that pygame is properly configured")
        print("3. Try running: python src/human_vs_ai.py --help")
        return 1

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)