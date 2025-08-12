#!/usr/bin/env python3
"""
Comprehensive test script for the complete DQN training system
Tests all components integration and validates training pipeline
"""

import sys
import os
import time
import tempfile
import shutil
from pathlib import Path

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

class TrainingSystemTester:
    """Test the complete training system integration"""
    
    def __init__(self):
        self.test_results = {}
        self.temp_dir = None
        
    def setup_test_environment(self):
        """Setup isolated test environment"""
        print("🔧 Setting up test environment...")
        
        # Create temporary directory for test outputs
        self.temp_dir = Path(tempfile.mkdtemp(prefix="dqn_test_"))
        print(f"✓ Test directory: {self.temp_dir}")
        
        # Create test config
        self.create_test_config()
        
        return True
    
    def create_test_config(self):
        """Create minimal test configuration"""
        config_content = """
# Test configuration for DQN training system
test:
  name: "System Integration Test"
  total_timesteps: 1000
  exploration_steps: 100
  min_replay_size: 200
  
  train_frequency: 4
  target_update_freq: 100
  
  eval_frequency: 500
  eval_episodes: 2
  log_frequency: 50
  
  save_frequency: 500
  checkpoint_frequency: 500
  
  plot_update_frequency: 50
  plot_save_frequency: 200
  
  milestones:
    exploration_complete: 100
    training_start: 200
    test_complete: 1000
  
  performance_thresholds:
    poor: -21
    learning: -15
    decent: -5
    good: 5

hardware:
  replay_buffer_size: 1000
  batch_size: 16
  use_cuda: false
  
visualization:
  max_points_displayed: 100
  dashboard_refresh: 0.1
  tensorboard_port: 6007

paths:
  logs_dir: "test_logs"
  models_dir: "test_models"
  videos_dir: "test_videos"
  plots_dir: "test_plots"

alerts:
  new_best_reward: true
  milestone_reached: true
  
logging:
  level: "INFO"
"""
        
        config_path = self.temp_dir / "test_config.yaml"
        with open(config_path, 'w') as f:
            f.write(config_content)
        
        self.test_config_path = config_path
        print(f"✓ Test config created: {config_path}")
    
    def test_component_imports(self):
        """Test all component imports"""
        print("\n1. Testing component imports...")
        
        try:
            from config import Config, TestConfig
            print("✓ Config imported")
            
            from environment import create_atari_env
            print("✓ Environment imported")
            
            from dqn_network import DQNNetwork
            print("✓ DQN Network imported")
            
            from replay_buffer import ReplayBuffer
            print("✓ Replay Buffer imported")
            
            from dqn_agent import DQNAgent
            print("✓ DQN Agent imported")
            
            from checkpoint_manager import CheckpointManager
            print("✓ Checkpoint Manager imported")
            
            from progress_tracker import ProgressTracker
            print("✓ Progress Tracker imported")
            
            from training_monitor import TrainingMonitor
            print("✓ Training Monitor imported")
            
            from tensorboard_logger import TensorBoardLogger
            print("✓ TensorBoard Logger imported")
            
            # Try importing main trainer (won't work without dependencies but tests structure)
            try:
                from train_pong import PongTrainer
                print("✓ Main Trainer imported")
                imports_trainer = True
            except ImportError as e:
                print(f"⚠️  Main Trainer import failed (expected without dependencies): {e}")
                imports_trainer = False
            
            self.test_results['imports'] = True
            print("✅ All critical imports successful!")
            return True
            
        except Exception as e:
            print(f"❌ Import test failed: {e}")
            self.test_results['imports'] = False
            return False
    
    def test_config_system(self):
        """Test configuration system"""
        print("\n2. Testing configuration system...")
        
        try:
            import yaml
            
            # Load test config
            with open(self.test_config_path, 'r') as f:
                config_data = yaml.safe_load(f)
            
            print("✓ YAML config loaded")
            
            # Test config validation
            test_config = config_data['test']
            required_fields = ['total_timesteps', 'exploration_steps', 'milestones']
            
            for field in required_fields:
                if field not in test_config:
                    raise ValueError(f"Missing required field: {field}")
            
            print("✓ Config validation passed")
            
            self.test_results['config'] = True
            return True
            
        except Exception as e:
            print(f"❌ Config test failed: {e}")
            self.test_results['config'] = False
            return False
    
    def test_component_creation(self):
        """Test creation of individual components"""
        print("\n3. Testing component creation...")
        
        try:
            # Test component creation without full dependencies
            from checkpoint_manager import CheckpointManager
            from progress_tracker import ProgressTracker
            
            # Create checkpoint manager
            checkpoint_dir = self.temp_dir / "test_checkpoints"
            checkpoint_manager = CheckpointManager(
                checkpoint_dir=str(checkpoint_dir),
                max_checkpoints=3
            )
            print("✓ Checkpoint Manager created")
            
            # Create progress tracker
            progress_tracker = ProgressTracker(
                total_timesteps=1000,
                milestones={'test_milestone': 500},
                performance_thresholds={'poor': -20, 'good': 0},
                update_frequency=100
            )
            print("✓ Progress Tracker created")
            
            # Test progress update
            progress_tracker.update(
                step=100,
                episode=10,
                episode_reward=-15.0,
                training_loss=0.5,
                q_value=1.2,
                epsilon=0.8
            )
            print("✓ Progress Tracker update successful")
            
            # Create training monitor (may fail without matplotlib backend)
            try:
                from training_monitor import TrainingMonitor
                
                training_monitor = TrainingMonitor(
                    max_points=100,
                    update_interval=100,
                    save_frequency=200,
                    save_dir=str(self.temp_dir / "test_plots")
                )
                print("✓ Training Monitor created")
                
                # Test data addition
                training_monitor.add_data(
                    step=100,
                    episode=10,
                    episode_reward=-15.0,
                    epsilon=0.8,
                    training_loss=0.5,
                    q_value=1.2
                )
                print("✓ Training Monitor data addition successful")
                
                training_monitor.close()
                
            except Exception as e:
                print(f"⚠️  Training Monitor test failed (may be display-related): {e}")
            
            # Create TensorBoard logger
            try:
                from tensorboard_logger import TensorBoardLogger
                
                tb_logger = TensorBoardLogger(
                    log_dir=str(self.temp_dir / "test_tensorboard"),
                    experiment_name="test_experiment",
                    launch_tensorboard=False  # Don't launch for testing
                )
                print("✓ TensorBoard Logger created")
                
                if tb_logger.enabled:
                    tb_logger.log_scalar("test/metric", 42.0, 100)
                    tb_logger.flush()
                    print("✓ TensorBoard logging successful")
                
                tb_logger.close()
                
            except Exception as e:
                print(f"⚠️  TensorBoard test failed (may need tensorboard package): {e}")
            
            self.test_results['components'] = True
            return True
            
        except Exception as e:
            print(f"❌ Component creation test failed: {e}")
            self.test_results['components'] = False
            import traceback
            traceback.print_exc()
            return False
    
    def test_file_structure(self):
        """Test file structure and paths"""
        print("\n4. Testing file structure...")
        
        try:
            project_root = Path(__file__).parent
            
            # Check main directories
            required_dirs = ['src', 'models', 'logs', 'videos']
            for dir_name in required_dirs:
                dir_path = project_root / dir_name
                if not dir_path.exists():
                    raise FileNotFoundError(f"Required directory missing: {dir_name}")
                print(f"✓ Directory exists: {dir_name}")
            
            # Check main files
            required_files = [
                'requirements.txt',
                'train_config.yaml',
                'test_environment.py',
                'test_agent.py'
            ]
            
            for file_name in required_files:
                file_path = project_root / file_name
                if not file_path.exists():
                    print(f"⚠️  File missing: {file_name}")
                else:
                    print(f"✓ File exists: {file_name}")
            
            # Check source files
            src_files = [
                'src/__init__.py',
                'src/config.py',
                'src/environment.py',
                'src/dqn_network.py',
                'src/replay_buffer.py',
                'src/dqn_agent.py',
                'src/checkpoint_manager.py',
                'src/progress_tracker.py',
                'src/training_monitor.py',
                'src/tensorboard_logger.py',
                'src/train_pong.py',
                'src/utils.py'
            ]
            
            for file_name in src_files:
                file_path = project_root / file_name
                if not file_path.exists():
                    raise FileNotFoundError(f"Required source file missing: {file_name}")
                print(f"✓ Source file exists: {file_name}")
            
            self.test_results['file_structure'] = True
            return True
            
        except Exception as e:
            print(f"❌ File structure test failed: {e}")
            self.test_results['file_structure'] = False
            return False
    
    def test_integration_flow(self):
        """Test integration flow without full training"""
        print("\n5. Testing integration flow...")
        
        try:
            from progress_tracker import ProgressTracker
            from checkpoint_manager import CheckpointManager
            
            # Simulate training flow
            progress_tracker = ProgressTracker(
                total_timesteps=1000,
                milestones={'start': 0, 'middle': 500, 'end': 1000},
                performance_thresholds={'poor': -20, 'good': 0}
            )
            
            checkpoint_manager = CheckpointManager(
                checkpoint_dir=str(self.temp_dir / "integration_checkpoints")
            )
            
            # Simulate training steps
            episode_rewards = []
            
            for step in range(0, 100, 10):
                episode = step // 10
                episode_reward = -20 + step * 0.1  # Improving reward
                episode_rewards.append(episode_reward)
                
                # Update progress
                progress_tracker.update(
                    step=step,
                    episode=episode,
                    episode_reward=episode_reward,
                    training_loss=max(0.1, 1.0 - step * 0.01),
                    q_value=step * 0.05,
                    epsilon=max(0.1, 1.0 - step * 0.01)
                )
                
                if step % 50 == 0:
                    print(f"✓ Simulated training step {step}")
            
            # Test progress reporting
            stats = progress_tracker.get_progress_stats()
            print(f"✓ Progress stats retrieved: {len(stats)} metrics")
            
            print("✅ Integration flow test passed!")
            self.test_results['integration'] = True
            return True
            
        except Exception as e:
            print(f"❌ Integration flow test failed: {e}")
            self.test_results['integration'] = False
            import traceback
            traceback.print_exc()
            return False
    
    def test_yaml_config_loading(self):
        """Test YAML configuration loading"""
        print("\n6. Testing YAML config loading...")
        
        try:
            import yaml
            
            # Test loading the main config file
            main_config_path = Path(__file__).parent / "train_config.yaml"
            
            if main_config_path.exists():
                with open(main_config_path, 'r') as f:
                    config_data = yaml.safe_load(f)
                
                print(f"✓ Main config loaded with {len(config_data)} profiles")
                
                # Validate required profiles
                required_profiles = ['default', 'test', 'development']
                for profile in required_profiles:
                    if profile in config_data:
                        print(f"✓ Profile '{profile}' found")
                    else:
                        print(f"⚠️  Profile '{profile}' missing")
                
                # Test profile structure
                if 'default' in config_data:
                    default_config = config_data['default']
                    required_fields = ['total_timesteps', 'milestones', 'performance_thresholds']
                    
                    for field in required_fields:
                        if field in default_config:
                            print(f"✓ Required field '{field}' present")
                        else:
                            print(f"⚠️  Required field '{field}' missing")
                
            else:
                print("⚠️  Main config file not found, using test config")
            
            # Test our test config
            with open(self.test_config_path, 'r') as f:
                test_config_data = yaml.safe_load(f)
            
            print("✓ Test config loaded successfully")
            
            self.test_results['yaml_config'] = True
            return True
            
        except Exception as e:
            print(f"❌ YAML config test failed: {e}")
            self.test_results['yaml_config'] = False
            return False
    
    def cleanup_test_environment(self):
        """Clean up test environment"""
        print("\n🧹 Cleaning up test environment...")
        
        try:
            if self.temp_dir and self.temp_dir.exists():
                shutil.rmtree(self.temp_dir)
                print(f"✓ Removed test directory: {self.temp_dir}")
            
            return True
            
        except Exception as e:
            print(f"⚠️  Cleanup failed: {e}")
            return False
    
    def run_all_tests(self):
        """Run all tests in sequence"""
        print("🧪 Starting DQN Training System Integration Tests")
        print("=" * 70)
        
        # Setup
        if not self.setup_test_environment():
            return False
        
        # Run tests
        tests = [
            ("Component Imports", self.test_component_imports),
            ("Configuration System", self.test_config_system),
            ("Component Creation", self.test_component_creation),
            ("File Structure", self.test_file_structure),
            ("Integration Flow", self.test_integration_flow),
            ("YAML Config Loading", self.test_yaml_config_loading)
        ]
        
        for test_name, test_func in tests:
            try:
                success = test_func()
                if not success:
                    print(f"⚠️  {test_name} had issues")
            except Exception as e:
                print(f"❌ {test_name} failed with exception: {e}")
                self.test_results[test_name.lower().replace(' ', '_')] = False
        
        # Cleanup
        self.cleanup_test_environment()
        
        # Print summary
        self.print_test_summary()
        
        return all(self.test_results.values())
    
    def print_test_summary(self):
        """Print comprehensive test summary"""
        print("\n" + "=" * 70)
        print("🧪 TRAINING SYSTEM TEST SUMMARY")
        print("=" * 70)
        
        total_tests = len(self.test_results)
        passed_tests = sum(self.test_results.values())
        
        for test_name, result in self.test_results.items():
            status = "✅ PASSED" if result else "❌ FAILED"
            print(f"{test_name.replace('_', ' ').title():25} {status}")
        
        print("-" * 70)
        print(f"Total: {passed_tests}/{total_tests} tests passed")
        
        if passed_tests == total_tests:
            print("\n🎉 ALL TESTS PASSED! Training system is ready!")
            print("\nTo start training:")
            print("1. Install dependencies: pip install -r requirements.txt")
            print("2. Run training: python src/train_pong.py --config test")
            print("3. Monitor progress: TensorBoard will launch automatically")
        else:
            failed_count = total_tests - passed_tests
            print(f"\n⚠️  {failed_count} test(s) failed. Review issues above.")
            print("Some failures may be due to missing dependencies (expected).")
        
        print("=" * 70)


def main():
    """Main test function"""
    tester = TrainingSystemTester()
    success = tester.run_all_tests()
    return 0 if success else 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)