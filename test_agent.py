#!/usr/bin/env python3

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

import torch
import numpy as np
import time
from pathlib import Path

# Import our components
from config import Config, TestConfig
from environment import create_atari_env
from dqn_network import DQNNetwork, create_dqn_network, print_network_summary
from replay_buffer import ReplayBuffer
from dqn_agent import DQNAgent
from utils import monitor_memory_usage, log_memory_usage, PerformanceTracker, evaluate_agent

class AgentTester:
    def __init__(self, use_test_config=True):
        """
        Initialize agent tester
        
        Args:
            use_test_config: Use test configuration for faster testing
        """
        self.config = TestConfig if use_test_config else Config
        self.device = self.config.get_device()
        
        print(f"🤖 DQN Agent Comprehensive Test Suite")
        print(f"Using {'Test' if use_test_config else 'Full'} Configuration")
        print(f"Device: {self.device}")
        print("=" * 60)
    
    def test_network_creation(self):
        """Test DQN network creation and functionality"""
        print("\n1. Testing DQN Network...")
        
        try:
            # Create network
            network = create_dqn_network(
                input_shape=self.config.INPUT_SHAPE,
                n_actions=self.config.N_ACTIONS,
                device=self.device
            )
            
            # Print network summary
            print_network_summary(network, self.config.INPUT_SHAPE)
            
            # Test forward pass
            batch_size = 4
            dummy_input = torch.randint(0, 256, (batch_size, *self.config.INPUT_SHAPE), 
                                       dtype=torch.float32, device=self.device)
            
            output = network(dummy_input)
            
            print(f"✓ Network created successfully")
            print(f"✓ Output shape: {output.shape}")
            print(f"✓ Output device: {output.device}")
            
            # Test action selection
            single_state = dummy_input[0]
            action = network.get_action(single_state, epsilon=0.5)
            q_values = network.get_q_values(single_state)
            
            print(f"✓ Action selection: {action}")
            print(f"✓ Q-values: {q_values}")
            
            return True, network
            
        except Exception as e:
            print(f"✗ Network test failed: {e}")
            import traceback
            traceback.print_exc()
            return False, None
    
    def test_replay_buffer(self):
        """Test replay buffer functionality"""
        print("\n2. Testing Replay Buffer...")
        
        try:
            buffer = ReplayBuffer(
                capacity=1000,
                batch_size=32,
                device=self.device
            )
            
            # Add sample transitions
            print("Adding sample transitions...")
            for i in range(200):
                state = np.random.randint(0, 256, self.config.INPUT_SHAPE, dtype=np.uint8)
                action = np.random.randint(0, self.config.N_ACTIONS)
                reward = np.random.uniform(-1, 1)
                next_state = np.random.randint(0, 256, self.config.INPUT_SHAPE, dtype=np.uint8)
                done = np.random.random() < 0.1
                
                buffer.push(state, action, reward, next_state, done)
            
            print(f"✓ Added {len(buffer)} transitions")
            
            # Test sampling
            if buffer.can_sample():
                states, actions, rewards, next_states, dones = buffer.sample(16)
                
                print(f"✓ Batch sampling successful")
                print(f"  States: {states.shape}, device: {states.device}")
                print(f"  Actions: {actions.shape}, device: {actions.device}")
                print(f"  Rewards: {rewards.shape}, device: {rewards.device}")
                print(f"  Next states: {next_states.shape}, device: {next_states.device}")
                print(f"  Dones: {dones.shape}, device: {dones.device}")
            
            # Print statistics
            buffer.print_statistics()
            
            return True, buffer
            
        except Exception as e:
            print(f"✗ Replay buffer test failed: {e}")
            import traceback
            traceback.print_exc()
            return False, None
    
    def test_environment(self):
        """Test environment functionality"""
        print("\n3. Testing Environment...")
        
        try:
            env = create_atari_env(self.config.ENV_NAME)
            
            print(f"✓ Environment created: {self.config.ENV_NAME}")
            print(f"✓ Action space: {env.action_space}")
            print(f"✓ Observation space: {env.observation_space}")
            
            # Test environment interaction
            obs, info = env.reset()
            print(f"✓ Environment reset: obs shape {obs.shape}")
            
            # Take a few random actions
            for i in range(10):
                action = env.action_space.sample()
                obs, reward, done, truncated, info = env.step(action)
                
                if done or truncated:
                    obs, info = env.reset()
                    print(f"✓ Episode ended at step {i}, reset successful")
                    break
            
            env.close()
            print(f"✓ Environment test completed")
            
            return True, env
            
        except Exception as e:
            print(f"✗ Environment test failed: {e}")
            import traceback
            traceback.print_exc()
            return False, None
    
    def test_agent_creation(self):
        """Test DQN agent creation and basic functionality"""
        print("\n4. Testing DQN Agent Creation...")
        
        try:
            agent = DQNAgent(
                input_shape=self.config.INPUT_SHAPE,
                n_actions=self.config.N_ACTIONS,
                learning_rate=self.config.LEARNING_RATE,
                batch_size=self.config.BATCH_SIZE,
                gamma=self.config.GAMMA,
                epsilon_start=self.config.EPSILON_START,
                epsilon_end=self.config.EPSILON_END,
                epsilon_decay_steps=self.config.EPSILON_DECAY_STEPS,
                target_update_freq=self.config.TARGET_UPDATE_FREQ,
                memory_size=1000,  # Smaller for testing
                min_replay_size=100,  # Smaller for testing
                device=self.device
            )
            
            print(f"✓ Agent created successfully")
            agent.print_statistics()
            
            # Test action selection
            dummy_state = np.random.randint(0, 256, self.config.INPUT_SHAPE, dtype=np.uint8)
            
            # Test exploration
            action_explore = agent.select_action(dummy_state, training=True)
            print(f"✓ Action selection (exploration): {action_explore}")
            
            # Test exploitation
            action_exploit = agent.select_action(dummy_state, training=False)
            print(f"✓ Action selection (exploitation): {action_exploit}")
            
            return True, agent
            
        except Exception as e:
            print(f"✗ Agent creation test failed: {e}")
            import traceback
            traceback.print_exc()
            return False, None
    
    def test_training_loop(self, agent):
        """Test training loop functionality"""
        print("\n5. Testing Training Loop...")
        
        try:
            # Fill replay buffer with random transitions
            print("Filling replay buffer...")
            for i in range(150):
                state = np.random.randint(0, 256, self.config.INPUT_SHAPE, dtype=np.uint8)
                action = np.random.randint(0, self.config.N_ACTIONS)
                reward = np.random.uniform(-1, 1)
                next_state = np.random.randint(0, 256, self.config.INPUT_SHAPE, dtype=np.uint8)
                done = np.random.random() < 0.1
                
                agent.store_transition(state, action, reward, next_state, done)
            
            print(f"✓ Buffer filled with {len(agent.memory)} transitions")
            
            if not agent.can_train():
                print("✗ Agent cannot start training")
                return False
            
            # Perform several training steps
            print("Testing training steps...")
            training_stats = []
            
            for step in range(10):
                stats = agent.train_step()
                training_stats.append(stats)
                
                if step % 3 == 0:
                    print(f"  Step {step}: Loss = {stats['loss']:.4f}, "
                          f"Q-value = {stats['q_value_mean']:.3f}, "
                          f"Epsilon = {stats['epsilon']:.4f}")
            
            print(f"✓ Training loop test completed")
            agent.print_statistics()
            
            # Test model saving/loading
            test_model_path = Path("test_model.pth")
            agent.save_model(test_model_path)
            
            # Create new agent and load model
            agent2 = DQNAgent(
                input_shape=self.config.INPUT_SHAPE,
                n_actions=self.config.N_ACTIONS,
                device=self.device
            )
            agent2.load_model(test_model_path)
            
            print(f"✓ Model save/load test completed")
            
            # Clean up test file
            if test_model_path.exists():
                test_model_path.unlink()
                if test_model_path.with_suffix('.json').exists():
                    test_model_path.with_suffix('.json').unlink()
            
            return True
            
        except Exception as e:
            print(f"✗ Training loop test failed: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def test_integration(self):
        """Test integration between agent and environment"""
        print("\n6. Testing Agent-Environment Integration...")
        
        try:
            # Create environment and agent
            env = create_atari_env(self.config.ENV_NAME, render_mode=None)
            agent = DQNAgent(
                input_shape=self.config.INPUT_SHAPE,
                n_actions=self.config.N_ACTIONS,
                memory_size=1000,
                min_replay_size=50,
                device=self.device
            )
            
            # Run a short episode
            obs, info = env.reset()
            total_reward = 0
            steps = 0
            
            print("Running integration test episode...")
            
            for step in range(100):
                # Agent selects action
                action = agent.select_action(obs, training=True)
                
                # Environment step
                next_obs, reward, done, truncated, info = env.step(action)
                
                # Store transition
                agent.store_transition(obs, action, reward, next_obs, done or truncated)
                
                obs = next_obs
                total_reward += reward
                steps += 1
                
                # Try training if buffer has enough samples
                if agent.can_train() and step % 4 == 0:  # Train every 4 steps
                    stats = agent.train_step()
                
                if done or truncated:
                    print(f"Episode completed: {steps} steps, reward = {total_reward:.1f}")
                    obs, info = env.reset()
                    total_reward = 0
                    steps = 0
            
            env.close()
            
            print(f"✓ Integration test completed")
            print(f"✓ Buffer size: {len(agent.memory)}")
            print(f"✓ Training steps: {agent.training_step}")
            
            return True
            
        except Exception as e:
            print(f"✗ Integration test failed: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def test_memory_usage(self):
        """Test memory usage and performance"""
        print("\n7. Testing Memory Usage...")
        
        try:
            # Monitor initial memory
            initial_memory = monitor_memory_usage()
            print(f"Initial memory: {initial_memory['rss_mb']:.1f} MB")
            
            # Create components and monitor memory
            print("Creating large replay buffer...")
            buffer = ReplayBuffer(capacity=10000, device=self.device)
            
            after_buffer = monitor_memory_usage()
            print(f"After buffer creation: {after_buffer['rss_mb']:.1f} MB "
                  f"(+{after_buffer['rss_mb'] - initial_memory['rss_mb']:.1f} MB)")
            
            # Fill buffer
            print("Filling buffer with transitions...")
            for i in range(5000):
                state = np.random.randint(0, 256, self.config.INPUT_SHAPE, dtype=np.uint8)
                action = np.random.randint(0, self.config.N_ACTIONS)
                reward = np.random.uniform(-1, 1)
                next_state = np.random.randint(0, 256, self.config.INPUT_SHAPE, dtype=np.uint8)
                done = np.random.random() < 0.1
                
                buffer.push(state, action, reward, next_state, done)
                
                if i % 1000 == 0:
                    current_memory = monitor_memory_usage()
                    print(f"  {i} transitions: {current_memory['rss_mb']:.1f} MB")
            
            final_memory = monitor_memory_usage()
            print(f"Final memory: {final_memory['rss_mb']:.1f} MB "
                  f"(+{final_memory['rss_mb'] - initial_memory['rss_mb']:.1f} MB)")
            
            # Test performance
            print("Testing sampling performance...")
            start_time = time.time()
            
            for i in range(100):
                batch = buffer.sample(32)
            
            end_time = time.time()
            sampling_time = end_time - start_time
            
            print(f"✓ 100 batch samples took {sampling_time:.3f}s ({100/sampling_time:.1f} samples/s)")
            
            buffer.print_memory_usage()
            
            return True
            
        except Exception as e:
            print(f"✗ Memory usage test failed: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def run_all_tests(self):
        """Run all tests in sequence"""
        print(f"🚀 Running DQN Agent Test Suite")
        self.config.print_config()
        print()
        
        # Track test results
        test_results = {}
        
        # Test 1: Network creation
        success, network = self.test_network_creation()
        test_results['network'] = success
        
        # Test 2: Replay buffer
        success, buffer = self.test_replay_buffer()
        test_results['buffer'] = success
        
        # Test 3: Environment
        success, env = self.test_environment()
        test_results['environment'] = success
        
        # Test 4: Agent creation
        success, agent = self.test_agent_creation()
        test_results['agent'] = success
        
        # Test 5: Training loop (if agent created successfully)
        if test_results['agent']:
            success = self.test_training_loop(agent)
            test_results['training'] = success
        
        # Test 6: Integration
        success = self.test_integration()
        test_results['integration'] = success
        
        # Test 7: Memory usage
        success = self.test_memory_usage()
        test_results['memory'] = success
        
        # Print summary
        self.print_test_summary(test_results)
        
        return all(test_results.values())
    
    def print_test_summary(self, results):
        """Print test summary"""
        print("\n" + "=" * 60)
        print("🧪 TEST SUMMARY")
        print("=" * 60)
        
        total_tests = len(results)
        passed_tests = sum(results.values())
        
        for test_name, result in results.items():
            status = "✅ PASSED" if result else "❌ FAILED"
            print(f"{test_name.capitalize():15} {status}")
        
        print("-" * 60)
        print(f"Total: {passed_tests}/{total_tests} tests passed")
        
        if passed_tests == total_tests:
            print("\n🎉 ALL TESTS PASSED! DQN Agent is ready for training.")
        else:
            print(f"\n⚠️  {total_tests - passed_tests} test(s) failed. Review issues above.")
        
        print("=" * 60)


def main():
    """Main test function"""
    import argparse
    
    parser = argparse.ArgumentParser(description="DQN Agent Test Suite")
    parser.add_argument("--full-config", action="store_true", 
                       help="Use full configuration instead of test configuration")
    parser.add_argument("--test", choices=["all", "network", "buffer", "agent", "integration", "memory"],
                       default="all", help="Run specific test")
    
    args = parser.parse_args()
    
    # Create tester
    tester = AgentTester(use_test_config=not args.full_config)
    
    # Run tests
    if args.test == "all":
        success = tester.run_all_tests()
    else:
        # Run specific test
        test_methods = {
            "network": tester.test_network_creation,
            "buffer": tester.test_replay_buffer, 
            "agent": tester.test_agent_creation,
            "integration": tester.test_integration,
            "memory": tester.test_memory_usage
        }
        
        if args.test in test_methods:
            success = test_methods[args.test]()
            if isinstance(success, tuple):
                success = success[0]
        else:
            print(f"Unknown test: {args.test}")
            return False
    
    return success


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)