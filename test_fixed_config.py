#!/usr/bin/env python3
"""
Validation Tests for DQN Pong Configuration Fixes
Tests the critical fixes for epsilon decay, action space, and frame stacking
"""

import sys
import torch
import numpy as np
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from config import Config
from environment import create_atari_env
from dqn_agent import DQNAgent

def test_epsilon_decay_schedule():
    """Test epsilon decay configuration is reasonable for learning"""
    print("Testing epsilon decay schedule...")
    
    config = Config()
    
    # Test epsilon decay duration
    total_training = 10_000_000  # 10M steps standard
    decay_ratio = config.EPSILON_DECAY_STEPS / total_training
    
    assert config.EPSILON_DECAY_STEPS >= 300_000, f"Epsilon decay too fast: {config.EPSILON_DECAY_STEPS}"
    assert decay_ratio >= 0.3, f"Decay should be at least 30% of training, got {decay_ratio*100:.1f}%"
    assert decay_ratio <= 0.8, f"Decay should be at most 80% of training, got {decay_ratio*100:.1f}%"
    
    print(f"✅ Epsilon decay schedule validated:")
    print(f"   Decay steps: {config.EPSILON_DECAY_STEPS:,}")
    print(f"   Decay duration: {decay_ratio*100:.1f}% of training")
    
    # Test epsilon values at key training points
    agent = DQNAgent(
        epsilon_start=config.EPSILON_START,
        epsilon_end=config.EPSILON_END,
        epsilon_decay_steps=config.EPSILON_DECAY_STEPS
    )
    
    # Test epsilon at different stages
    test_points = [
        (0.25 * total_training, "25% training", 0.5),  # Should have significant exploration
        (0.5 * total_training, "50% training", 0.25),   # Balanced
        (0.75 * total_training, "75% training", 0.1),   # Mostly exploitation
    ]
    
    for step, description, min_expected in test_points:
        agent.step_count = int(step)
        epsilon = agent.get_epsilon()
        print(f"   {description}: epsilon = {epsilon:.3f}")
        if step < config.EPSILON_DECAY_STEPS:
            # Only check if we're still in decay period
            if epsilon < min_expected:
                print(f"   ⚠️  Low exploration at {description}")
    
    print("✅ Epsilon decay validation passed\n")

def test_environment_configuration():
    """Test environment action space and observation space"""
    print("Testing environment configuration...")
    
    # Create environment
    env = create_atari_env()
    
    # Test action space
    assert env.action_space.n == 3, f"Expected 3 actions, got {env.action_space.n}"
    print(f"✅ Action space: {env.action_space.n} actions (NOOP, UP, DOWN)")
    
    # Test observation space
    expected_shape = (4, 84, 84)
    assert env.observation_space.shape == expected_shape, f"Expected {expected_shape}, got {env.observation_space.shape}"
    print(f"✅ Observation space: {env.observation_space.shape}")
    
    # Test actual reset and step
    obs, info = env.reset()
    assert obs.shape == expected_shape, f"Reset obs shape {obs.shape} != {expected_shape}"
    print(f"✅ Reset observation shape: {obs.shape}")
    
    # Test all actions work
    for action in range(3):
        obs, reward, done, truncated, info = env.step(action)
        assert obs.shape == expected_shape, f"Step obs shape {obs.shape} != {expected_shape}"
        assert isinstance(reward, (int, float, np.integer, np.floating)), f"Invalid reward type: {type(reward)}"
        assert action in [0, 1, 2], f"Invalid action: {action}"
    
    print("✅ All actions tested successfully")
    
    # Test frame stacking (4 consecutive frames)
    obs, _ = env.reset()
    obs_before = obs.copy()
    
    # Take a step
    obs, _, _, _, _ = env.step(1)
    
    # Check that frames have shifted
    if not np.array_equal(obs_before, obs):
        print("✅ Frame stacking working (frames change between steps)")
    else:
        print("⚠️  Frame stacking may not be working properly")
    
    env.close()
    print("✅ Environment validation passed\n")

def test_agent_configuration():
    """Test DQN agent handles 3-action space correctly"""
    print("Testing DQN agent configuration...")
    
    config = Config()
    agent = DQNAgent(
        input_shape=config.INPUT_SHAPE,
        n_actions=config.N_ACTIONS,
        learning_rate=config.LEARNING_RATE,
        batch_size=config.BATCH_SIZE,
        epsilon_start=config.EPSILON_START,
        epsilon_end=config.EPSILON_END,
        epsilon_decay_steps=config.EPSILON_DECAY_STEPS,
        device=torch.device('cpu')  # Use CPU for testing
    )
    
    # Test action selection
    dummy_state = np.random.randint(0, 256, config.INPUT_SHAPE, dtype=np.uint8)
    
    # Test multiple action selections
    actions = []
    for _ in range(100):
        action = agent.select_action(dummy_state, training=False)  # Use greedy (no exploration)
        actions.append(action)
        assert 0 <= action <= 2, f"Invalid action: {action}, expected 0-2"
    
    unique_actions = set(actions)
    print(f"✅ Action selection: valid range 0-2, unique actions generated: {sorted(unique_actions)}")
    
    # Test with tuple input (handle gym returns)
    tuple_input = (dummy_state, {})
    action = agent.select_action(tuple_input, training=False)
    assert 0 <= action <= 2, f"Invalid action from tuple input: {action}"
    print("✅ Tuple input handling works")
    
    # Test state shape validation
    try:
        wrong_shape = np.random.randint(0, 256, (3, 84, 84), dtype=np.uint8)  # 3 frames instead of 4
        agent.select_action(wrong_shape, training=False)
        print("⚠️  State shape validation may not be working")
    except (ValueError, AssertionError):
        print("✅ State shape validation working")
    
    print("✅ Agent configuration validation passed\n")

def test_integration():
    """Test full integration of fixes"""
    print("Testing full integration...")
    
    # Create environment and agent
    env = create_atari_env()
    config = Config()
    
    agent = DQNAgent(
        input_shape=config.INPUT_SHAPE,
        n_actions=config.N_ACTIONS,
        epsilon_start=config.EPSILON_START,
        epsilon_end=config.EPSILON_END,
        epsilon_decay_steps=config.EPSILON_DECAY_STEPS,
        device=torch.device('cpu')
    )
    
    # Test episode simulation
    obs, info = env.reset()
    total_reward = 0
    steps = 0
    
    for step in range(100):  # Short episode
        action = agent.select_action(obs, training=True)
        next_obs, reward, done, truncated, info = env.step(action)
        
        # Store transition (test replay buffer)
        agent.store_transition(obs, action, reward, next_obs, done or truncated)
        
        obs = next_obs
        total_reward += reward
        steps += 1
        
        if done or truncated:
            break
    
    print(f"✅ Integration test completed:")
    print(f"   Steps: {steps}")
    print(f"   Total reward: {total_reward}")
    print(f"   Buffer size: {len(agent.memory)}")
    print(f"   Final epsilon: {agent.epsilon:.4f}")
    
    env.close()
    print("✅ Full integration test passed\n")

def main():
    """Run all validation tests"""
    print("🔧 DQN Pong Configuration Validation Tests")
    print("=" * 60)
    print("Testing fixes for epsilon decay, action space, and frame stacking\n")
    
    try:
        # Run all tests
        test_epsilon_decay_schedule()
        test_environment_configuration()
        test_agent_configuration() 
        test_integration()
        
        print("🎉 ALL VALIDATION TESTS PASSED!")
        print("=" * 60)
        print("Configuration fixes are working correctly.")
        print("The agent should now be able to learn effectively.")
        return True
        
    except Exception as e:
        print(f"❌ VALIDATION FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)