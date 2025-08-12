#!/usr/bin/env python3
"""
Installation and structure checker for DQN Pong Agent
Verifies that all components are properly configured
"""

import sys
import os
from pathlib import Path

def check_file_structure():
    """Check that all required files exist"""
    print("📁 Checking file structure...")
    
    required_files = [
        "src/config.py",
        "src/dqn_network.py", 
        "src/dqn_agent.py",
        "src/environment.py",
        "src/train_pong.py",
        "src/utils.py",
        "train.py",
        "evaluate.py",
        "requirements.txt",
        "train_config.yaml"
    ]
    
    missing_files = []
    for file_path in required_files:
        if not Path(file_path).exists():
            missing_files.append(file_path)
        else:
            print(f"  ✓ {file_path}")
    
    if missing_files:
        print(f"  ❌ Missing files:")
        for file_path in missing_files:
            print(f"     - {file_path}")
        return False
    
    print("  ✅ All required files present")
    return True

def check_dependencies():
    """Check that dependencies are installed"""
    print("\n📦 Checking dependencies...")
    
    required_packages = [
        ('torch', 'PyTorch'),
        ('gymnasium', 'Gymnasium'),
        ('numpy', 'NumPy'),
        ('matplotlib', 'Matplotlib'),
        ('cv2', 'OpenCV'),
        ('yaml', 'PyYAML'),
        ('ale_py', 'ALE-py')
    ]
    
    missing_packages = []
    for package, name in required_packages:
        try:
            __import__(package)
            print(f"  ✓ {name}")
        except ImportError:
            missing_packages.append(name)
            print(f"  ❌ {name} (missing)")
    
    if missing_packages:
        print(f"\n📥 To install missing dependencies, run:")
        print(f"  pip install -r requirements.txt")
        return False
    
    print("  ✅ All dependencies installed")
    return True

def check_import_structure():
    """Check that import structure works"""
    print("\n🔗 Checking import structure...")
    
    # Add src to path for testing
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
    
    try:
        # Test only basic config import (doesn't require heavy dependencies)
        print("  Testing config import...", end=" ")
        from config import Config
        print("✓")
        
        print("  ✅ Import structure working")
        return True
        
    except ImportError as e:
        print(f"❌ Import failed: {e}")
        print("  ❌ Import structure has issues")
        return False

def main():
    """Main checker function"""
    print("🏓 DQN Pong Agent Installation Checker")
    print("=" * 50)
    
    structure_ok = check_file_structure()
    dependencies_ok = check_dependencies() 
    imports_ok = check_import_structure()
    
    print("\n" + "=" * 50)
    print("📋 SUMMARY:")
    print(f"  File Structure: {'✅ OK' if structure_ok else '❌ Issues'}")
    print(f"  Dependencies:   {'✅ OK' if dependencies_ok else '❌ Missing'}")
    print(f"  Import System:  {'✅ OK' if imports_ok else '❌ Issues'}")
    
    if structure_ok and dependencies_ok and imports_ok:
        print("\n🎉 Everything looks good! Ready to train and evaluate agents.")
        print("\nQuick start:")
        print("  python train.py --test     # Quick test training")
        print("  python evaluate.py         # Evaluation tools")
        return 0
    else:
        print(f"\n⚠️  Issues found. Please fix the problems above before proceeding.")
        
        if not dependencies_ok:
            print("\n📥 Install dependencies with:")
            print("  pip install -r requirements.txt")
        
        return 1

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)