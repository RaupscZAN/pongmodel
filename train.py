#!/usr/bin/env python3
"""
Quick training launcher for Atari Pong DQN
Simplified entry point with helpful usage information
"""

import sys
import os
from pathlib import Path

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

def print_usage():
    """Print usage information"""
    print("""
🏓 Atari Pong DQN Training Launcher
=====================================

Quick start commands:
  python train.py                    # Start full training (1M timesteps)
  python train.py --test             # Quick test (10K timesteps)
  python train.py --dev              # Development training (100K timesteps)
  python train.py --fast             # Fast training (500K timesteps)
  
Advanced usage:
  python train.py --config PROFILE   # Use specific config profile
  python train.py --resume PATH      # Resume from checkpoint
  python train.py --cpu              # Force CPU training
  python train.py --gpu              # Force GPU training
  
Available profiles: default, test, development, fast, extended

Monitor training:
  - TensorBoard: http://localhost:6006 (launches automatically)
  - Real-time plots: Updates during training
  - Console output: Progress and statistics
  
Files created:
  - models/: Saved models and checkpoints
  - logs/: Training logs and TensorBoard data
  - videos/: Recorded gameplay (if enabled)
  - plots/: Training curve images
""")

def main():
    """Main launcher"""
    args = sys.argv[1:]
    
    # Handle help
    if '--help' in args or '-h' in args:
        print_usage()
        return 0
    
    # Check if dependencies are installed (unless bypassed)
    if '--no-deps-check' not in args:
        try:
            import torch
            import gymnasium
            import numpy
        except ImportError as e:
            print(f"""
❌ Missing dependencies! 

Please install required packages first:
  pip install -r requirements.txt

Missing: {e}

After installation, run this script again.
Or use --no-deps-check to skip this check.
""")
            return 1
    
    # Remove --no-deps-check from args before passing to train_pong
    if '--no-deps-check' in args:
        args.remove('--no-deps-check')
    
    # Parse simple arguments and convert to train_pong.py format
    train_args = []
    
    # Handle shortcut arguments
    if '--test' in args:
        train_args.extend(['--config', 'test'])
        args.remove('--test')
    elif '--dev' in args:
        train_args.extend(['--config', 'development'])
        args.remove('--dev')
    elif '--fast' in args:
        train_args.extend(['--config', 'fast'])
        args.remove('--fast')
    
    # Handle device selection
    if '--cpu' in args:
        train_args.extend(['--device', 'cpu'])
        args.remove('--cpu')
    elif '--gpu' in args:
        train_args.extend(['--device', 'cuda'])
        args.remove('--gpu')
    
    # Pass through remaining arguments
    train_args.extend(args)
    
    # Import and run main trainer
    try:
        from train_pong import main as train_main
        
        # Modify sys.argv for train_pong argument parser
        original_argv = sys.argv.copy()
        sys.argv = ['train.py'] + train_args
        
        print(f"🚀 Starting training with arguments: {train_args}")
        result = train_main()
        
        # Restore original argv
        sys.argv = original_argv
        
        return result
        
    except KeyboardInterrupt:
        print("\n⏹️  Training interrupted by user")
        return 0
    except Exception as e:
        print(f"\n❌ Training failed: {e}")
        return 1

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)