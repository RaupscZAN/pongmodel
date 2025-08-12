import os
import json
import pickle
import logging
import numpy as np
import matplotlib.pyplot as plt
import torch
import cv2
from pathlib import Path
from datetime import datetime
import psutil
import time
from collections import deque
import gymnasium as gym

def setup_logging(log_file_path, level=logging.INFO):
    """
    Setup logging configuration
    
    Args:
        log_file_path: Path to log file
        level: Logging level
    """
    # Create log directory if it doesn't exist
    log_file_path = Path(log_file_path)
    log_file_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Setup logging format
    log_format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    
    # Configure logging
    logging.basicConfig(
        level=level,
        format=log_format,
        handlers=[
            logging.FileHandler(log_file_path),
            logging.StreamHandler()  # Also log to console
        ]
    )
    
    return logging.getLogger(__name__)


def save_checkpoint(agent, filepath, episode=None, total_reward=None, additional_info=None):
    """
    Save training checkpoint with metadata
    
    Args:
        agent: DQN agent instance
        filepath: Path to save checkpoint
        episode: Current episode number
        total_reward: Total reward achieved
        additional_info: Dictionary of additional information
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    checkpoint_data = {
        'timestamp': datetime.now().isoformat(),
        'episode': episode,
        'total_reward': total_reward,
        'additional_info': additional_info or {}
    }
    
    # Save model using agent's save method
    agent.save_model(filepath)
    
    # Save metadata separately
    metadata_path = filepath.with_suffix('.json')
    with open(metadata_path, 'w') as f:
        json.dump(checkpoint_data, f, indent=2)
    
    print(f"Checkpoint saved: {filepath}")


def load_checkpoint(agent, filepath):
    """
    Load training checkpoint
    
    Args:
        agent: DQN agent instance
        filepath: Path to load checkpoint from
    
    Returns:
        Dictionary with checkpoint metadata
    """
    filepath = Path(filepath)
    
    # Load model using agent's load method
    agent.load_model(filepath)
    
    # Load metadata if available
    metadata_path = filepath.with_suffix('.json')
    if metadata_path.exists():
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        return metadata
    
    return {}


def plot_training_curves(stats, save_path=None, show=True):
    """
    Plot training curves (loss, rewards, epsilon)
    
    Args:
        stats: Dictionary with training statistics
        save_path: Path to save plot
        show: Whether to display plot
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('DQN Training Progress', fontsize=16)
    
    # Loss curve
    if 'losses' in stats and stats['losses']:
        axes[0, 0].plot(stats['losses'])
        axes[0, 0].set_title('Training Loss')
        axes[0, 0].set_xlabel('Training Step')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].grid(True)
    
    # Q-values curve
    if 'q_values' in stats and stats['q_values']:
        axes[0, 1].plot(stats['q_values'])
        axes[0, 1].set_title('Average Q-Values')
        axes[0, 1].set_xlabel('Training Step')
        axes[0, 1].set_ylabel('Q-Value')
        axes[0, 1].grid(True)
    
    # Epsilon curve
    if 'epsilon_values' in stats and stats['epsilon_values']:
        axes[1, 0].plot(stats['epsilon_values'])
        axes[1, 0].set_title('Epsilon (Exploration Rate)')
        axes[1, 0].set_xlabel('Training Step')
        axes[1, 0].set_ylabel('Epsilon')
        axes[1, 0].grid(True)
    
    # Rewards curve
    if 'episode_rewards' in stats and stats['episode_rewards']:
        rewards = stats['episode_rewards']
        # Plot both raw rewards and moving average
        axes[1, 1].plot(rewards, alpha=0.3, label='Raw')
        if len(rewards) > 10:
            window = min(100, len(rewards) // 10)
            moving_avg = np.convolve(rewards, np.ones(window)/window, mode='valid')
            axes[1, 1].plot(range(window-1, len(rewards)), moving_avg, label=f'MA({window})')
        axes[1, 1].set_title('Episode Rewards')
        axes[1, 1].set_xlabel('Episode')
        axes[1, 1].set_ylabel('Reward')
        axes[1, 1].legend()
        axes[1, 1].grid(True)
    
    plt.tight_layout()
    
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Training curves saved to {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def create_video_recorder(env, video_path, fps=30):
    """
    Create video recorder for environment
    
    Args:
        env: Gymnasium environment
        video_path: Path to save video
        fps: Frames per second
    
    Returns:
        Video recorder instance
    """
    try:
        from gymnasium.wrappers import RecordVideo
        
        video_path = Path(video_path)
        video_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Wrap environment with video recorder
        env = RecordVideo(
            env,
            video_folder=str(video_path.parent),
            name_prefix=video_path.stem,
            episode_trigger=lambda x: True,  # Record all episodes
            video_length=0  # Record entire episode
        )
        
        return env
        
    except ImportError:
        print("Warning: Cannot create video recorder. Install additional dependencies for video recording.")
        return env


def monitor_memory_usage():
    """
    Monitor current memory usage
    
    Returns:
        Dictionary with memory statistics
    """
    process = psutil.Process(os.getpid())
    memory_info = process.memory_info()
    
    stats = {
        'rss_mb': memory_info.rss / (1024 ** 2),  # Resident Set Size
        'vms_mb': memory_info.vms / (1024 ** 2),  # Virtual Memory Size
        'percent': process.memory_percent(),
        'available_gb': psutil.virtual_memory().available / (1024 ** 3)
    }
    
    return stats


def log_memory_usage(logger=None):
    """
    Log current memory usage
    
    Args:
        logger: Logger instance (optional)
    """
    stats = monitor_memory_usage()
    
    message = f"Memory - RSS: {stats['rss_mb']:.1f}MB, VMS: {stats['vms_mb']:.1f}MB, " \
              f"Usage: {stats['percent']:.1f}%, Available: {stats['available_gb']:.1f}GB"
    
    if logger:
        logger.info(message)
    else:
        print(message)


class PerformanceTracker:
    """Track training performance metrics"""
    
    def __init__(self, window_size=100):
        self.window_size = window_size
        self.episode_rewards = deque(maxlen=window_size)
        self.episode_lengths = deque(maxlen=window_size)
        self.training_losses = deque(maxlen=window_size)
        self.q_values = deque(maxlen=window_size)
        
        self.total_episodes = 0
        self.total_steps = 0
        self.start_time = time.time()
    
    def add_episode(self, reward, length):
        """Add episode statistics"""
        self.episode_rewards.append(reward)
        self.episode_lengths.append(length)
        self.total_episodes += 1
        self.total_steps += length
    
    def add_training_stats(self, loss, q_value):
        """Add training statistics"""
        self.training_losses.append(loss)
        self.q_values.append(q_value)
    
    def get_stats(self):
        """Get current statistics"""
        elapsed_time = time.time() - self.start_time
        
        stats = {
            'total_episodes': self.total_episodes,
            'total_steps': self.total_steps,
            'elapsed_time': elapsed_time,
            'steps_per_second': self.total_steps / max(elapsed_time, 1)
        }
        
        if self.episode_rewards:
            stats.update({
                'avg_reward': np.mean(self.episode_rewards),
                'std_reward': np.std(self.episode_rewards),
                'min_reward': np.min(self.episode_rewards),
                'max_reward': np.max(self.episode_rewards),
                'recent_avg_reward': np.mean(list(self.episode_rewards)[-10:]) if len(self.episode_rewards) >= 10 else np.mean(self.episode_rewards)
            })
        
        if self.episode_lengths:
            stats.update({
                'avg_episode_length': np.mean(self.episode_lengths),
                'std_episode_length': np.std(self.episode_lengths)
            })
        
        if self.training_losses:
            stats.update({
                'avg_loss': np.mean(self.training_losses),
                'recent_loss': list(self.training_losses)[-1] if self.training_losses else 0
            })
        
        if self.q_values:
            stats.update({
                'avg_q_value': np.mean(self.q_values),
                'recent_q_value': list(self.q_values)[-1] if self.q_values else 0
            })
        
        return stats
    
    def print_stats(self):
        """Print current statistics"""
        stats = self.get_stats()
        
        print(f"\n{'='*50}")
        print(f"Performance Statistics")
        print(f"{'='*50}")
        print(f"Episodes: {stats['total_episodes']:,}")
        print(f"Steps: {stats['total_steps']:,}")
        print(f"Time: {stats['elapsed_time']:.1f}s ({stats['steps_per_second']:.1f} steps/s)")
        
        if 'avg_reward' in stats:
            print(f"\nRewards:")
            print(f"  Average: {stats['avg_reward']:.2f} ± {stats['std_reward']:.2f}")
            print(f"  Range: [{stats['min_reward']:.1f}, {stats['max_reward']:.1f}]")
            print(f"  Recent (10): {stats['recent_avg_reward']:.2f}")
        
        if 'avg_episode_length' in stats:
            print(f"\nEpisode Length:")
            print(f"  Average: {stats['avg_episode_length']:.1f} ± {stats['std_episode_length']:.1f}")
        
        if 'avg_loss' in stats:
            print(f"\nTraining:")
            print(f"  Loss: {stats['avg_loss']:.4f} (recent: {stats['recent_loss']:.4f})")
            print(f"  Q-Value: {stats['avg_q_value']:.3f} (recent: {stats['recent_q_value']:.3f})")
        
        print(f"{'='*50}")


def preprocess_state_for_display(state):
    """
    Preprocess state for display/debugging
    
    Args:
        state: State tensor or array (4, 84, 84)
    
    Returns:
        Preprocessed image for display
    """
    if isinstance(state, torch.Tensor):
        state = state.cpu().numpy()
    
    # Take the most recent frame
    frame = state[-1] if len(state.shape) == 3 else state
    
    # Normalize to 0-255 if needed
    if frame.max() <= 1.0:
        frame = (frame * 255).astype(np.uint8)
    
    return frame


def evaluate_agent(agent, env, n_episodes=10, render=False, video_path=None):
    """
    Evaluate agent performance
    
    Args:
        agent: DQN agent
        env: Environment
        n_episodes: Number of episodes to evaluate
        render: Whether to render environment
        video_path: Path to save video (optional)
    
    Returns:
        Dictionary with evaluation results
    """
    if video_path:
        env = create_video_recorder(env, video_path)
    
    episode_rewards = []
    episode_lengths = []
    
    for episode in range(n_episodes):
        obs, _ = env.reset()
        total_reward = 0
        steps = 0
        done = False
        truncated = False
        
        while not (done or truncated):
            action = agent.select_action(obs, training=False)  # No exploration
            obs, reward, done, truncated, _ = env.step(action)
            total_reward += reward
            steps += 1
            
            if render:
                env.render()
        
        episode_rewards.append(total_reward)
        episode_lengths.append(steps)
        
        print(f"Eval Episode {episode + 1}: Reward = {total_reward:.1f}, Length = {steps}")
    
    results = {
        'mean_reward': np.mean(episode_rewards),
        'std_reward': np.std(episode_rewards),
        'min_reward': np.min(episode_rewards),
        'max_reward': np.max(episode_rewards),
        'mean_length': np.mean(episode_lengths),
        'episode_rewards': episode_rewards,
        'episode_lengths': episode_lengths
    }
    
    print(f"\nEvaluation Results ({n_episodes} episodes):")
    print(f"Mean Reward: {results['mean_reward']:.2f} ± {results['std_reward']:.2f}")
    print(f"Reward Range: [{results['min_reward']:.1f}, {results['max_reward']:.1f}]")
    print(f"Mean Length: {results['mean_length']:.1f}")
    
    return results


def test_utilities():
    """Test utility functions"""
    print("Testing utility functions...")
    
    try:
        # Test memory monitoring
        memory_stats = monitor_memory_usage()
        print(f"✓ Memory monitoring: {memory_stats['rss_mb']:.1f} MB")
        
        # Test performance tracker
        tracker = PerformanceTracker(window_size=10)
        for i in range(5):
            tracker.add_episode(reward=i-2, length=100+i*10)
            tracker.add_training_stats(loss=0.1/(i+1), q_value=i*0.5)
        
        tracker.print_stats()
        print("✓ Performance tracker working")
        
        # Test plotting (without showing)
        dummy_stats = {
            'losses': [1.0, 0.8, 0.6, 0.4, 0.2],
            'q_values': [0.1, 0.2, 0.3, 0.4, 0.5],
            'epsilon_values': [1.0, 0.8, 0.6, 0.4, 0.2],
            'episode_rewards': [-20, -15, -10, -5, 0, 5, 10]
        }
        
        plot_training_curves(dummy_stats, show=False)
        print("✓ Plotting functions working")
        
        print("✓ All utility functions tested successfully!")
        return True
        
    except Exception as e:
        print(f"✗ Utility functions test failed: {e}")
        return False


if __name__ == "__main__":
    print("🛠️ Utilities Implementation Test")
    print("=" * 50)
    
    success = test_utilities()
    
    if success:
        print("\n🎉 Utilities implementation completed successfully!")
    else:
        print("\n❌ Utilities implementation has issues.")