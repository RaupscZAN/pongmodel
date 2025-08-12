#!/usr/bin/env python3
"""
Simple test script for the diagnostic system structure
"""

import ast
import sys
from pathlib import Path

def test_diagnostic_structure():
    """Test that the diagnostic system has proper structure"""
    diagnostic_file = Path("diagnose_agent.py")
    
    if not diagnostic_file.exists():
        print("❌ diagnose_agent.py not found")
        return False
    
    try:
        with open(diagnostic_file, 'r') as f:
            content = f.read()
        
        # Parse the AST to check structure
        tree = ast.parse(content)
        
        classes = []
        functions = []
        
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                classes.append(node.name)
            elif isinstance(node, ast.FunctionDef) and node.name.startswith('_') == False:
                functions.append(node.name)
        
        print("🔍 DIAGNOSTIC SYSTEM STRUCTURE TEST")
        print("=" * 40)
        
        # Check for main class
        if "DQNDiagnostic" in classes:
            print("✅ DQNDiagnostic class found")
        else:
            print("❌ DQNDiagnostic class missing")
            return False
        
        # Check for key methods (look for method names in content)
        required_methods = [
            "model_inspection",
            "configuration_analysis", 
            "environment_testing",
            "agent_behavior_analysis",
            "training_data_inspection",
            "comparative_analysis",
            "network_architecture_validation",
            "generate_recommendations"
        ]
        
        missing_methods = []
        for method in required_methods:
            if method in content:
                print(f"✅ {method} method found")
            else:
                print(f"❌ {method} method missing")
                missing_methods.append(method)
        
        # Check for main function
        if "def main(" in content:
            print("✅ main function found")
        else:
            print("❌ main function missing")
            return False
        
        # Check file size (should be substantial)
        file_size = len(content)
        if file_size > 10000:  # At least 10KB
            print(f"✅ File size appropriate ({file_size:,} characters)")
        else:
            print(f"⚠️ File might be incomplete ({file_size:,} characters)")
        
        # Check for error handling
        if "try:" in content and "except" in content:
            print("✅ Error handling present")
        else:
            print("⚠️ Limited error handling detected")
        
        # Summary
        print("\nSUMMARY:")
        if not missing_methods:
            print("✅ All required diagnostic modules present")
            print("✅ Diagnostic system structure is complete")
            return True
        else:
            print(f"❌ Missing {len(missing_methods)} required methods")
            return False
            
    except SyntaxError as e:
        print(f"❌ Syntax error in diagnostic file: {e}")
        return False
    except Exception as e:
        print(f"❌ Error testing diagnostic structure: {e}")
        return False

def test_usage_examples():
    """Test usage examples and documentation"""
    diagnostic_file = Path("diagnose_agent.py")
    
    with open(diagnostic_file, 'r') as f:
        content = f.read()
    
    print("\n🔧 USAGE TEST")
    print("=" * 20)
    
    # Check for usage documentation
    if "Usage:" in content:
        print("✅ Usage documentation found")
    else:
        print("⚠️ No usage documentation")
    
    # Check for command line argument parsing
    if "argparse" in content:
        print("✅ Command line argument parsing present")
    else:
        print("❌ No command line argument parsing")
    
    # Check for model path parameter
    if "model_path" in content:
        print("✅ Model path parameter handling present")
    else:
        print("❌ No model path parameter")
    
    return True

if __name__ == "__main__":
    print("🧪 Testing Diagnostic System Structure\n")
    
    structure_ok = test_diagnostic_structure()
    usage_ok = test_usage_examples()
    
    if structure_ok and usage_ok:
        print("\n🎉 Diagnostic system structure test PASSED!")
        print("\nTo use the diagnostic system:")
        print("  python diagnose_agent.py models/final_model.pth")
        print("  python diagnose_agent.py models/best_model.pth --plots")
        sys.exit(0)
    else:
        print("\n❌ Diagnostic system structure test FAILED!")
        sys.exit(1)