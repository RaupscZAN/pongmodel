import gymnasium as gym
import numpy as np
import cv2
from collections import deque
from gymnasium.spaces import Box
import ale_py

class AtariPreprocessor(gym.Wrapper):
    def __init__(self, env, frame_skip=4, frame_stack=4, resize_shape=(84, 84)):
        super().__init__(env)
        self.frame_skip = frame_skip
        self.frame_stack = frame_stack
        self.resize_shape = resize_shape
        self.frames = deque(maxlen=frame_stack)
        
        # Update observation space for stacked grayscale frames
        self.observation_space = Box(
            low=0, high=255, 
            shape=(frame_stack, resize_shape[0], resize_shape[1]), 
            dtype=np.uint8
        )
    
    def _preprocess_frame(self, frame):
        # Convert RGB to grayscale
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        # Resize to 84x84
        resized_frame = cv2.resize(gray_frame, self.resize_shape, interpolation=cv2.INTER_AREA)
        return resized_frame
    
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        # Initialize frame stack with first frame
        processed_frame = self._preprocess_frame(obs)
        for _ in range(self.frame_stack):
            self.frames.append(processed_frame)
        return np.array(list(self.frames)), info
    
    def step(self, action):
        total_reward = 0
        done = False
        truncated = False
        info = {}
        
        # Frame skipping - repeat action for frame_skip steps
        for _ in range(self.frame_skip):
            obs, reward, done, truncated, info = self.env.step(action)
            total_reward += reward
            if done or truncated:
                break
        
        # Preprocess the frame and add to stack
        processed_frame = self._preprocess_frame(obs)
        self.frames.append(processed_frame)
        
        # Clip rewards to -1, 0, +1
        clipped_reward = np.clip(total_reward, -1, 1)
        
        return np.array(list(self.frames)), clipped_reward, done, truncated, info


class RewardClippingWrapper(gym.RewardWrapper):
    def reward(self, reward):
        return np.clip(reward, -1, 1)


class ActionSpaceWrapper(gym.ActionWrapper):
    """
    Maps Atari's 6-action space to Pong's 3 meaningful actions
    Pong-v5 has actions: [NOOP, FIRE, RIGHT, LEFT, RIGHTFIRE, LEFTFIRE] 
    We map to: [NOOP, UP, DOWN]
    """
    def __init__(self, env):
        super().__init__(env)
        # Original Pong has 6 actions, we reduce to 3
        self.action_mapping = {
            0: 0,  # NOOP -> NOOP
            1: 2,  # UP -> RIGHT (paddle up)  
            2: 3   # DOWN -> LEFT (paddle down)
        }
        # Update action space to reflect 3 actions
        self.action_space = gym.spaces.Discrete(3)
        
    def action(self, action):
        """Map agent's 3 actions to environment's original action space"""
        return self.action_mapping[action]


def create_atari_env(env_name="ALE/Pong-v5", render_mode=None):
    try:
        # Create base environment
        env = gym.make(env_name, render_mode=render_mode)
        
        # Apply action space mapping (6 actions -> 3 actions)
        env = ActionSpaceWrapper(env)
        
        # Apply preprocessing wrappers
        env = AtariPreprocessor(env)
        
        return env
        
    except Exception as e:
        print(f"Error creating environment: {e}")
        print("Make sure you have installed the required dependencies and ROMs.")
        print("Try running: pip install 'gymnasium[atari]' ale-py")
        print("For ROM installation on Windows:")
        print("1. AutoROM should install automatically with ale-py")
        print("2. If issues persist, try: python -m ale_py.roms.download_roms")
        raise


def test_environment():
    print("Testing Atari Pong environment setup...")
    
    try:
        # Create environment
        env = create_atari_env()
        print(f"✓ Environment created successfully")
        print(f"✓ Action space: {env.action_space}")
        print(f"✓ Observation space: {env.observation_space}")
        
        # Reset environment
        obs, info = env.reset()
        print(f"✓ Environment reset successful")
        print(f"✓ Observation shape: {obs.shape}")
        print(f"✓ Observation dtype: {obs.dtype}")
        
        # Take random actions
        print("\nTesting random actions...")
        total_reward = 0
        for step in range(100):
            action = env.action_space.sample()
            obs, reward, done, truncated, info = env.step(action)
            total_reward += reward
            
            if step % 20 == 0:
                print(f"Step {step}: reward={reward}, total_reward={total_reward}")
            
            if done or truncated:
                print(f"Episode ended at step {step}")
                obs, info = env.reset()
                total_reward = 0
        
        print("✓ Random action testing completed successfully")
        
        # Test frame preprocessing
        print(f"\nFrame preprocessing verification:")
        print(f"✓ Frame stack size: {obs.shape[0]} frames")
        print(f"✓ Frame dimensions: {obs.shape[1]}x{obs.shape[2]}")
        print(f"✓ Pixel value range: {obs.min()} to {obs.max()}")
        
        # Validate expected shapes
        assert obs.shape == (4, 84, 84), f"Expected (4, 84, 84), got {obs.shape}"
        print("✓ Frame stacking validation passed: 4 frames of 84x84")
        
        env.close()
        print("✓ Environment closed successfully")
        return True
        
    except Exception as e:
        print(f"✗ Environment test failed: {e}")
        return False


if __name__ == "__main__":
    # Test ROM installation and environment setup
    print("Atari Pong DQN Environment Setup")
    print("=" * 40)
    
    # Install ROMs if needed (Windows-specific)
    try:
        import ale_py.roms
        print("✓ ALE ROMs available")
    except Exception as e:
        print(f"Installing ROMs: {e}")
        try:
            import subprocess
            subprocess.run(["python", "-m", "ale_py.roms.download_roms"], check=True)
            print("✓ ROMs installed successfully")
        except Exception as rom_error:
            print(f"✗ ROM installation failed: {rom_error}")
            print("Please install ROMs manually or check internet connection")
    
    # Test environment
    success = test_environment()
    if success:
        print("\n🎉 Environment setup completed successfully!")
        print("Ready for DQN implementation.")
    else:
        print("\n❌ Environment setup failed.")
        print("Please check dependencies and ROM installation.")