import numpy as np
import random
from collections import deque
import torch
import psutil
import os

class ReplayBuffer:
    def __init__(self, capacity=100000, batch_size=32, device='cpu'):
        """
        Experience Replay Buffer for DQN
        
        Args:
            capacity: Maximum number of transitions to store
            batch_size: Size of batches for sampling
            device: torch device for tensor operations
        """
        self.capacity = capacity
        self.batch_size = batch_size
        self.device = device
        self.position = 0
        self.size = 0
        
        # Memory-efficient storage using circular buffers
        # Store states as uint8 to save memory (convert to float during sampling)
        self.states = np.zeros((capacity, 4, 84, 84), dtype=np.uint8)
        self.actions = np.zeros(capacity, dtype=np.int32)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_states = np.zeros((capacity, 4, 84, 84), dtype=np.uint8)
        self.dones = np.zeros(capacity, dtype=np.bool_)
        
        print(f"Replay Buffer initialized with capacity: {capacity:,}")
        self.print_memory_usage()
    
    def push(self, state, action, reward, next_state, done):
        """Add a transition to the buffer"""
        # Convert numpy arrays to proper format if needed
        if isinstance(state, torch.Tensor):
            state = state.cpu().numpy()
        if isinstance(next_state, torch.Tensor):
            next_state = next_state.cpu().numpy()
        
        # Ensure states are in uint8 format for memory efficiency
        if state.dtype != np.uint8:
            state = np.clip(state, 0, 255).astype(np.uint8)
        if next_state.dtype != np.uint8:
            next_state = np.clip(next_state, 0, 255).astype(np.uint8)
        
        # Store transition
        self.states[self.position] = state
        self.actions[self.position] = action
        self.rewards[self.position] = reward
        self.next_states[self.position] = next_state
        self.dones[self.position] = done
        
        # Update position (circular buffer)
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
    
    def sample(self, batch_size=None):
        """Sample a batch of transitions"""
        if batch_size is None:
            batch_size = self.batch_size
            
        if self.size < batch_size:
            raise ValueError(f"Not enough samples in buffer. Need {batch_size}, have {self.size}")
        
        # Sample random indices
        indices = np.random.choice(self.size, batch_size, replace=False)
        
        # Get samples and convert to float tensors for training
        states = torch.FloatTensor(self.states[indices]).to(self.device)
        actions = torch.LongTensor(self.actions[indices]).to(self.device)
        rewards = torch.FloatTensor(self.rewards[indices]).to(self.device)
        next_states = torch.FloatTensor(self.next_states[indices]).to(self.device)
        dones = torch.BoolTensor(self.dones[indices]).to(self.device)
        
        return states, actions, rewards, next_states, dones
    
    def can_sample(self, batch_size=None):
        """Check if buffer has enough samples for a batch"""
        if batch_size is None:
            batch_size = self.batch_size
        return self.size >= batch_size
    
    def __len__(self):
        """Return current size of buffer"""
        return self.size
    
    def is_full(self):
        """Check if buffer is at capacity"""
        return self.size >= self.capacity
    
    def get_statistics(self):
        """Get buffer statistics"""
        stats = {
            'size': self.size,
            'capacity': self.capacity,
            'usage_percent': (self.size / self.capacity) * 100,
            'position': self.position,
            'is_full': self.is_full(),
            'can_sample': self.can_sample(),
            'memory_usage_mb': self.get_memory_usage_mb()
        }
        
        if self.size > 0:
            stats.update({
                'avg_reward': np.mean(self.rewards[:self.size]),
                'reward_std': np.std(self.rewards[:self.size]),
                'min_reward': np.min(self.rewards[:self.size]),
                'max_reward': np.max(self.rewards[:self.size]),
                'done_percentage': np.mean(self.dones[:self.size]) * 100
            })
        
        return stats
    
    def get_memory_usage_mb(self):
        """Calculate memory usage of buffer in MB"""
        states_size = self.states.nbytes
        actions_size = self.actions.nbytes
        rewards_size = self.rewards.nbytes
        next_states_size = self.next_states.nbytes
        dones_size = self.dones.nbytes
        
        total_bytes = states_size + actions_size + rewards_size + next_states_size + dones_size
        return total_bytes / (1024 ** 2)  # Convert to MB
    
    def print_memory_usage(self):
        """Print detailed memory usage information"""
        print("\n" + "=" * 50)
        print("Replay Buffer Memory Usage")
        print("=" * 50)
        
        states_mb = self.states.nbytes / (1024 ** 2)
        actions_mb = self.actions.nbytes / (1024 ** 2)
        rewards_mb = self.rewards.nbytes / (1024 ** 2)
        next_states_mb = self.next_states.nbytes / (1024 ** 2)
        dones_mb = self.dones.nbytes / (1024 ** 2)
        total_mb = self.get_memory_usage_mb()
        
        print(f"States: {states_mb:.1f} MB")
        print(f"Actions: {actions_mb:.1f} MB") 
        print(f"Rewards: {rewards_mb:.1f} MB")
        print(f"Next States: {next_states_mb:.1f} MB")
        print(f"Dones: {dones_mb:.1f} MB")
        print("-" * 30)
        print(f"Total Buffer: {total_mb:.1f} MB")
        
        # System memory info
        process = psutil.Process(os.getpid())
        system_memory_mb = process.memory_info().rss / (1024 ** 2)
        available_memory_gb = psutil.virtual_memory().available / (1024 ** 3)
        
        print(f"Process Memory: {system_memory_mb:.1f} MB")
        print(f"Available System Memory: {available_memory_gb:.1f} GB")
        print("=" * 50)
    
    def print_statistics(self):
        """Print buffer statistics"""
        stats = self.get_statistics()
        
        print("\n" + "=" * 50)
        print("Replay Buffer Statistics")
        print("=" * 50)
        print(f"Size: {stats['size']:,} / {stats['capacity']:,}")
        print(f"Usage: {stats['usage_percent']:.1f}%")
        print(f"Position: {stats['position']}")
        print(f"Is Full: {stats['is_full']}")
        print(f"Can Sample: {stats['can_sample']}")
        print(f"Memory Usage: {stats['memory_usage_mb']:.1f} MB")
        
        if 'avg_reward' in stats:
            print("\nReward Statistics:")
            print(f"Average: {stats['avg_reward']:.3f}")
            print(f"Std Dev: {stats['reward_std']:.3f}")
            print(f"Min: {stats['min_reward']:.3f}")
            print(f"Max: {stats['max_reward']:.3f}")
            print(f"Done Episodes: {stats['done_percentage']:.1f}%")
        
        print("=" * 50)
    
    def clear(self):
        """Clear the buffer"""
        self.position = 0
        self.size = 0
        self.states.fill(0)
        self.actions.fill(0)
        self.rewards.fill(0)
        self.next_states.fill(0)
        self.dones.fill(0)
        print("Replay buffer cleared")


def test_replay_buffer():
    """Test replay buffer functionality"""
    print("Testing Replay Buffer...")
    
    try:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        buffer = ReplayBuffer(capacity=1000, batch_size=32, device=device)
        print("✓ Buffer created successfully")
        
        # Test adding transitions
        print("Adding sample transitions...")
        for i in range(100):
            state = np.random.randint(0, 256, (4, 84, 84), dtype=np.uint8)
            action = np.random.randint(0, 3)
            reward = np.random.uniform(-1, 1)
            next_state = np.random.randint(0, 256, (4, 84, 84), dtype=np.uint8)
            done = np.random.random() < 0.1
            
            buffer.push(state, action, reward, next_state, done)
        
        print(f"✓ Added {len(buffer)} transitions")
        
        # Test sampling
        if buffer.can_sample():
            batch = buffer.sample(16)
            states, actions, rewards, next_states, dones = batch
            
            print(f"✓ Sampled batch successfully:")
            print(f"  States shape: {states.shape}")
            print(f"  Actions shape: {actions.shape}")
            print(f"  Rewards shape: {rewards.shape}")
            print(f"  Next states shape: {next_states.shape}")
            print(f"  Dones shape: {dones.shape}")
            print(f"  States dtype: {states.dtype}")
            print(f"  Device: {states.device}")
        
        # Test statistics
        buffer.print_statistics()
        
        # Test memory usage
        buffer.print_memory_usage()
        
        print("✓ All replay buffer tests passed!")
        return True
        
    except Exception as e:
        print(f"✗ Replay buffer test failed: {e}")
        return False


def estimate_memory_requirements():
    """Estimate memory requirements for different buffer sizes"""
    print("\n" + "=" * 60)
    print("Memory Requirements Estimation")
    print("=" * 60)
    
    capacities = [10000, 50000, 100000, 200000, 500000, 1000000]
    
    print(f"{'Capacity':>10} {'States (MB)':>12} {'Total (MB)':>12} {'Total (GB)':>12}")
    print("-" * 60)
    
    for capacity in capacities:
        # Calculate sizes
        states_bytes = capacity * 4 * 84 * 84 * 1  # uint8
        actions_bytes = capacity * 4  # int32
        rewards_bytes = capacity * 4  # float32
        next_states_bytes = capacity * 4 * 84 * 84 * 1  # uint8
        dones_bytes = capacity * 1  # bool
        
        total_bytes = states_bytes + actions_bytes + rewards_bytes + next_states_bytes + dones_bytes
        
        states_mb = states_bytes / (1024 ** 2)
        total_mb = total_bytes / (1024 ** 2)
        total_gb = total_bytes / (1024 ** 3)
        
        print(f"{capacity:>10,} {states_mb:>11.1f} {total_mb:>11.1f} {total_gb:>11.2f}")
    
    print("=" * 60)
    print("Note: States and next_states stored as uint8 for memory efficiency")
    print("Converted to float32 during sampling for training")


if __name__ == "__main__":
    print("🗄️ Experience Replay Buffer Implementation Test")
    print("=" * 60)
    
    # Estimate memory requirements
    estimate_memory_requirements()
    
    # Test functionality
    success = test_replay_buffer()
    
    if success:
        print("\n🎉 Replay Buffer implementation completed successfully!")
    else:
        print("\n❌ Replay Buffer implementation has issues.")