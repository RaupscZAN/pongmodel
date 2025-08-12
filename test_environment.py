#!/usr/bin/env python3

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from environment import create_atari_env, test_environment
import matplotlib.pyplot as plt
import numpy as np

def visualize_preprocessing():
    print("Visualizing frame preprocessing...")
    
    try:
        env = create_atari_env(render_mode=None)
        obs, _ = env.reset()
        
        # Take a few random steps to get different frames
        for _ in range(10):
            action = env.action_space.sample()
            obs, _, done, truncated, _ = env.step(action)
            if done or truncated:
                obs, _ = env.reset()
        
        # Display the stacked frames
        fig, axes = plt.subplots(1, 4, figsize=(16, 4))
        fig.suptitle('Preprocessed Frame Stack (4 consecutive frames)')
        
        for i in range(4):
            axes[i].imshow(obs[i], cmap='gray')
            axes[i].set_title(f'Frame {i+1}')
            axes[i].axis('off')
        
        plt.tight_layout()
        plt.savefig('frame_preprocessing_visualization.png', dpi=150, bbox_inches='tight')
        print("✓ Frame visualization saved as 'frame_preprocessing_visualization.png'")
        
        env.close()
        return True
        
    except Exception as e:
        print(f"✗ Visualization failed: {e}")
        return False

def run_random_agent_demo():
    print("\nRunning random agent demonstration...")
    
    try:
        env = create_atari_env()
        obs, _ = env.reset()
        
        episode_rewards = []
        current_episode_reward = 0
        episodes_completed = 0
        step_count = 0
        
        print("Running random agent for 100 steps...")
        
        for step in range(100):
            # Sample random action
            action = env.action_space.sample()
            obs, reward, done, truncated, info = env.step(action)
            current_episode_reward += reward
            step_count += 1
            
            # Print progress every 25 steps
            if step % 25 == 0:
                print(f"Step {step}: Current episode reward = {current_episode_reward}")
            
            # Handle episode termination
            if done or truncated:
                episodes_completed += 1
                episode_rewards.append(current_episode_reward)
                print(f"Episode {episodes_completed} completed after {step_count} steps")
                print(f"Episode reward: {current_episode_reward}")
                
                # Reset for new episode
                obs, _ = env.reset()
                current_episode_reward = 0
                step_count = 0
        
        # Add final episode if not completed
        if current_episode_reward != 0:
            episode_rewards.append(current_episode_reward)
            episodes_completed += 1
        
        print(f"\n📊 Random Agent Statistics:")
        print(f"Episodes completed: {episodes_completed}")
        if episode_rewards:
            print(f"Average reward per episode: {np.mean(episode_rewards):.2f}")
            print(f"Best episode reward: {np.max(episode_rewards):.2f}")
            print(f"Worst episode reward: {np.min(episode_rewards):.2f}")
        
        env.close()
        return True
        
    except Exception as e:
        print(f"✗ Random agent demo failed: {e}")
        return False

def main():
    print("🏓 Atari Pong Environment Test Suite")
    print("=" * 50)
    
    # Run comprehensive environment test
    print("\n1. Testing environment setup...")
    env_test_passed = test_environment()
    
    if not env_test_passed:
        print("\n❌ Basic environment test failed. Please fix issues before proceeding.")
        return False
    
    # Run random agent demonstration  
    print("\n2. Running random agent demonstration...")
    demo_passed = run_random_agent_demo()
    
    # Create frame visualization
    print("\n3. Creating frame preprocessing visualization...")
    viz_passed = visualize_preprocessing()
    
    # Summary
    print("\n" + "=" * 50)
    print("📋 Test Summary:")
    print(f"✓ Environment Setup: {'PASSED' if env_test_passed else 'FAILED'}")
    print(f"✓ Random Agent Demo: {'PASSED' if demo_passed else 'FAILED'}")
    print(f"✓ Frame Visualization: {'PASSED' if viz_passed else 'FAILED'}")
    
    if all([env_test_passed, demo_passed, viz_passed]):
        print("\n🎉 All tests passed! Environment is ready for DQN training.")
        return True
    else:
        print("\n❌ Some tests failed. Please review the output above.")
        return False

if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)