import os
import json
import pickle
import shutil
import torch
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional

class CheckpointManager:
    """
    Comprehensive checkpoint management for DQN training
    Handles saving/loading of complete training state including:
    - Agent networks and optimizer state
    - Replay buffer contents
    - Training statistics and history
    - Random number generator states
    - Configuration and metadata
    """
    
    def __init__(self, 
                 checkpoint_dir: str = "checkpoints",
                 max_checkpoints: int = 5,
                 compress_buffer: bool = True):
        """
        Initialize checkpoint manager
        
        Args:
            checkpoint_dir: Directory to store checkpoints
            max_checkpoints: Maximum number of checkpoints to keep
            compress_buffer: Whether to compress replay buffer data
        """
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        self.max_checkpoints = max_checkpoints
        self.compress_buffer = compress_buffer
        
        # Track checkpoint metadata
        self.metadata_file = self.checkpoint_dir / "metadata.json"
        self.metadata = self._load_metadata()
        
        print(f"✓ Checkpoint manager initialized: {self.checkpoint_dir}")
        print(f"✓ Max checkpoints: {max_checkpoints}")
        print(f"✓ Buffer compression: {compress_buffer}")
    
    def _load_metadata(self) -> Dict:
        """Load checkpoint metadata"""
        if self.metadata_file.exists():
            with open(self.metadata_file, 'r') as f:
                return json.load(f)
        return {
            "checkpoints": [],
            "best_reward": float('-inf'),
            "best_checkpoint": None
        }
    
    def _save_metadata(self):
        """Save checkpoint metadata"""
        with open(self.metadata_file, 'w') as f:
            json.dump(self.metadata, f, indent=2)
    
    def _get_checkpoint_path(self, step: int, checkpoint_type: str = "regular") -> Path:
        """Get path for checkpoint file"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"checkpoint_{checkpoint_type}_{step:08d}_{timestamp}.pkl"
        return self.checkpoint_dir / filename
    
    def save_checkpoint(self, 
                       agent,
                       step: int,
                       episode: int,
                       training_stats: Dict,
                       episode_rewards: list,
                       additional_data: Optional[Dict] = None,
                       is_best: bool = False) -> Path:
        """
        Save complete training checkpoint
        
        Args:
            agent: DQN agent instance
            step: Current training step
            episode: Current episode number
            training_stats: Training statistics dictionary
            episode_rewards: List of episode rewards
            additional_data: Additional data to save
            is_best: Whether this is the best model so far
        
        Returns:
            Path to saved checkpoint
        """
        print(f"\n💾 Saving checkpoint at step {step:,}...")
        
        checkpoint_type = "best" if is_best else "regular"
        checkpoint_path = self._get_checkpoint_path(step, checkpoint_type)
        
        # Prepare checkpoint data
        checkpoint_data = {
            'metadata': {
                'step': step,
                'episode': episode,
                'timestamp': datetime.now().isoformat(),
                'checkpoint_type': checkpoint_type,
                'version': '1.0'
            },
            
            # Agent state
            'agent': {
                'q_network_state_dict': agent.q_network.state_dict(),
                'target_network_state_dict': agent.target_network.state_dict(),
                'optimizer_state_dict': agent.optimizer.state_dict(),
                'step_count': agent.step_count,
                'training_step': agent.training_step,
                'epsilon': agent.epsilon,
                'training_stats': agent.training_stats
            },
            
            # Training progress
            'training': {
                'episode_rewards': episode_rewards,
                'training_stats': training_stats,
                'performance_metrics': self._calculate_performance_metrics(episode_rewards)
            },
            
            # Random states for reproducibility
            'random_states': {
                'numpy': np.random.get_state(),
                'torch': torch.get_rng_state(),
                'python': None  # Python's random state if needed
            },
            
            # System information
            'system': {
                'device': str(agent.device),
                'pytorch_version': torch.__version__,
                'cuda_available': torch.cuda.is_available(),
                'cuda_version': torch.version.cuda if torch.cuda.is_available() else None
            }
        }
        
        # Add replay buffer if not too large
        buffer_size_mb = agent.memory.get_memory_usage_mb()
        if buffer_size_mb < 1000:  # Only save if < 1GB
            if self.compress_buffer:
                checkpoint_data['replay_buffer'] = self._compress_buffer_data(agent.memory)
            else:
                checkpoint_data['replay_buffer'] = {
                    'states': agent.memory.states[:agent.memory.size],
                    'actions': agent.memory.actions[:agent.memory.size],
                    'rewards': agent.memory.rewards[:agent.memory.size],
                    'next_states': agent.memory.next_states[:agent.memory.size],
                    'dones': agent.memory.dones[:agent.memory.size],
                    'size': agent.memory.size,
                    'position': agent.memory.position
                }
            print(f"✓ Replay buffer saved ({buffer_size_mb:.1f} MB)")
        else:
            checkpoint_data['replay_buffer'] = None
            print(f"⚠️  Replay buffer too large ({buffer_size_mb:.1f} MB), skipping")
        
        # Add additional data
        if additional_data:
            checkpoint_data['additional'] = additional_data
        
        # Save checkpoint
        try:
            with open(checkpoint_path, 'wb') as f:
                pickle.dump(checkpoint_data, f)
            
            checkpoint_size_mb = checkpoint_path.stat().st_size / (1024 ** 2)
            print(f"✓ Checkpoint saved: {checkpoint_path.name} ({checkpoint_size_mb:.1f} MB)")
            
            # Update metadata
            checkpoint_info = {
                'path': str(checkpoint_path),
                'step': step,
                'episode': episode,
                'timestamp': checkpoint_data['metadata']['timestamp'],
                'size_mb': checkpoint_size_mb,
                'type': checkpoint_type,
                'avg_reward': np.mean(episode_rewards[-100:]) if episode_rewards else 0
            }
            
            self.metadata['checkpoints'].append(checkpoint_info)
            
            # Update best checkpoint if this is better
            if is_best or (episode_rewards and np.mean(episode_rewards[-100:]) > self.metadata['best_reward']):
                self.metadata['best_reward'] = np.mean(episode_rewards[-100:]) if episode_rewards else 0
                self.metadata['best_checkpoint'] = str(checkpoint_path)
                print(f"🏆 New best checkpoint! Average reward: {self.metadata['best_reward']:.2f}")
            
            # Clean up old checkpoints
            self._cleanup_old_checkpoints()
            
            self._save_metadata()
            
            return checkpoint_path
            
        except Exception as e:
            print(f"❌ Failed to save checkpoint: {e}")
            raise
    
    def load_checkpoint(self, checkpoint_path: Optional[str] = None) -> Dict:
        """
        Load checkpoint data
        
        Args:
            checkpoint_path: Path to checkpoint file. If None, loads latest checkpoint
        
        Returns:
            Checkpoint data dictionary
        """
        if checkpoint_path is None:
            checkpoint_path = self.get_latest_checkpoint()
            if checkpoint_path is None:
                raise FileNotFoundError("No checkpoints found")
        
        checkpoint_path = Path(checkpoint_path)
        
        print(f"📂 Loading checkpoint: {checkpoint_path.name}")
        
        try:
            with open(checkpoint_path, 'rb') as f:
                checkpoint_data = pickle.load(f)
            
            print(f"✓ Checkpoint loaded from step {checkpoint_data['metadata']['step']:,}")
            return checkpoint_data
            
        except Exception as e:
            print(f"❌ Failed to load checkpoint: {e}")
            raise
    
    def restore_training_state(self, agent, checkpoint_data: Dict) -> Dict:
        """
        Restore complete training state from checkpoint
        
        Args:
            agent: DQN agent instance to restore
            checkpoint_data: Checkpoint data dictionary
        
        Returns:
            Restored training metadata
        """
        print("🔄 Restoring training state...")
        
        # Restore agent state
        agent_data = checkpoint_data['agent']
        agent.q_network.load_state_dict(agent_data['q_network_state_dict'])
        agent.target_network.load_state_dict(agent_data['target_network_state_dict'])
        agent.optimizer.load_state_dict(agent_data['optimizer_state_dict'])
        
        agent.step_count = agent_data['step_count']
        agent.training_step = agent_data['training_step']
        agent.epsilon = agent_data['epsilon']
        agent.training_stats = agent_data['training_stats']
        
        # Restore replay buffer if available
        if checkpoint_data.get('replay_buffer') is not None:
            print("🗄️  Restoring replay buffer...")
            buffer_data = checkpoint_data['replay_buffer']
            
            if 'compressed_data' in buffer_data:  # Compressed buffer
                self._restore_compressed_buffer(agent.memory, buffer_data)
            else:  # Uncompressed buffer
                size = buffer_data['size']
                agent.memory.states[:size] = buffer_data['states']
                agent.memory.actions[:size] = buffer_data['actions']
                agent.memory.rewards[:size] = buffer_data['rewards']
                agent.memory.next_states[:size] = buffer_data['next_states']
                agent.memory.dones[:size] = buffer_data['dones']
                agent.memory.size = size
                agent.memory.position = buffer_data['position']
            
            print(f"✓ Replay buffer restored ({agent.memory.size:,} transitions)")
        else:
            print("⚠️  No replay buffer data in checkpoint")
        
        # Restore random states
        if 'random_states' in checkpoint_data:
            random_states = checkpoint_data['random_states']
            if random_states['numpy'] is not None:
                np.random.set_state(random_states['numpy'])
            if random_states['torch'] is not None:
                torch.set_rng_state(random_states['torch'])
        
        print("✅ Training state restored successfully")
        
        return checkpoint_data['metadata']
    
    def get_latest_checkpoint(self) -> Optional[str]:
        """Get path to latest checkpoint"""
        if not self.metadata['checkpoints']:
            return None
        
        # Sort by step and return latest
        latest = max(self.metadata['checkpoints'], key=lambda x: x['step'])
        return latest['path']
    
    def get_best_checkpoint(self) -> Optional[str]:
        """Get path to best checkpoint"""
        return self.metadata.get('best_checkpoint')
    
    def list_checkpoints(self) -> list:
        """List all available checkpoints"""
        return self.metadata['checkpoints']
    
    def _calculate_performance_metrics(self, episode_rewards: list) -> Dict:
        """Calculate performance metrics from episode rewards"""
        if not episode_rewards:
            return {}
        
        recent_rewards = episode_rewards[-100:]  # Last 100 episodes
        
        return {
            'total_episodes': len(episode_rewards),
            'avg_reward_all': np.mean(episode_rewards),
            'avg_reward_recent': np.mean(recent_rewards),
            'std_reward_recent': np.std(recent_rewards),
            'min_reward_recent': np.min(recent_rewards),
            'max_reward_recent': np.max(recent_rewards),
            'best_reward_ever': np.max(episode_rewards)
        }
    
    def _compress_buffer_data(self, replay_buffer) -> Dict:
        """Compress replay buffer data for storage"""
        # Simple compression - could be enhanced with actual compression algorithms
        return {
            'compressed_data': {
                'states': replay_buffer.states[:replay_buffer.size],
                'actions': replay_buffer.actions[:replay_buffer.size],
                'rewards': replay_buffer.rewards[:replay_buffer.size],
                'next_states': replay_buffer.next_states[:replay_buffer.size],
                'dones': replay_buffer.dones[:replay_buffer.size],
            },
            'size': replay_buffer.size,
            'position': replay_buffer.position,
            'compression_method': 'none'  # Could implement gzip, lz4, etc.
        }
    
    def _restore_compressed_buffer(self, replay_buffer, buffer_data: Dict):
        """Restore compressed replay buffer data"""
        compressed_data = buffer_data['compressed_data']
        size = buffer_data['size']
        
        replay_buffer.states[:size] = compressed_data['states']
        replay_buffer.actions[:size] = compressed_data['actions']
        replay_buffer.rewards[:size] = compressed_data['rewards']
        replay_buffer.next_states[:size] = compressed_data['next_states']
        replay_buffer.dones[:size] = compressed_data['dones']
        replay_buffer.size = size
        replay_buffer.position = buffer_data['position']
    
    def _cleanup_old_checkpoints(self):
        """Remove old checkpoints to save disk space"""
        if len(self.metadata['checkpoints']) <= self.max_checkpoints:
            return
        
        # Sort by step (ascending) and remove oldest
        sorted_checkpoints = sorted(self.metadata['checkpoints'], key=lambda x: x['step'])
        
        # Keep the best checkpoint and recent ones
        to_remove = []
        best_checkpoint_path = self.metadata.get('best_checkpoint')
        
        for checkpoint in sorted_checkpoints[:-self.max_checkpoints]:
            # Don't remove the best checkpoint
            if checkpoint['path'] != best_checkpoint_path:
                to_remove.append(checkpoint)
        
        # Remove old checkpoint files and metadata
        for checkpoint in to_remove:
            checkpoint_path = Path(checkpoint['path'])
            if checkpoint_path.exists():
                checkpoint_path.unlink()
                print(f"🗑️  Removed old checkpoint: {checkpoint_path.name}")
            
            self.metadata['checkpoints'].remove(checkpoint)
    
    def get_checkpoint_summary(self) -> Dict:
        """Get summary of all checkpoints"""
        if not self.metadata['checkpoints']:
            return {"message": "No checkpoints available"}
        
        checkpoints = self.metadata['checkpoints']
        total_size_mb = sum(cp['size_mb'] for cp in checkpoints)
        
        return {
            'total_checkpoints': len(checkpoints),
            'total_size_mb': total_size_mb,
            'best_reward': self.metadata['best_reward'],
            'best_checkpoint': self.metadata.get('best_checkpoint'),
            'latest_checkpoint': self.get_latest_checkpoint(),
            'oldest_step': min(cp['step'] for cp in checkpoints),
            'newest_step': max(cp['step'] for cp in checkpoints)
        }
    
    def print_checkpoint_summary(self):
        """Print checkpoint summary"""
        summary = self.get_checkpoint_summary()
        
        print("\n" + "=" * 60)
        print("📁 CHECKPOINT SUMMARY")
        print("=" * 60)
        
        if "message" in summary:
            print(summary["message"])
        else:
            print(f"Total Checkpoints: {summary['total_checkpoints']}")
            print(f"Total Size: {summary['total_size_mb']:.1f} MB")
            print(f"Step Range: {summary['oldest_step']:,} - {summary['newest_step']:,}")
            print(f"Best Reward: {summary['best_reward']:.2f}")
            
            if summary['best_checkpoint']:
                best_name = Path(summary['best_checkpoint']).name
                print(f"Best Checkpoint: {best_name}")
            
            if summary['latest_checkpoint']:
                latest_name = Path(summary['latest_checkpoint']).name
                print(f"Latest Checkpoint: {latest_name}")
        
        print("=" * 60)


def test_checkpoint_manager():
    """Test checkpoint manager functionality"""
    print("Testing Checkpoint Manager...")
    
    try:
        # Create test checkpoint manager
        manager = CheckpointManager(
            checkpoint_dir="test_checkpoints",
            max_checkpoints=3,
            compress_buffer=True
        )
        
        # Mock agent and data for testing
        class MockAgent:
            def __init__(self):
                self.device = torch.device('cpu')
                self.q_network = torch.nn.Linear(4, 3)
                self.target_network = torch.nn.Linear(4, 3)
                self.optimizer = torch.optim.Adam(self.q_network.parameters())
                self.step_count = 1000
                self.training_step = 250
                self.epsilon = 0.5
                self.training_stats = {'losses': [0.1, 0.2, 0.15]}
                
                # Mock memory
                class MockMemory:
                    def __init__(self):
                        self.states = torch.zeros(100, 4, 84, 84, dtype=torch.uint8)
                        self.actions = torch.zeros(100, dtype=torch.int32)
                        self.rewards = torch.zeros(100, dtype=torch.float32)
                        self.next_states = torch.zeros(100, 4, 84, 84, dtype=torch.uint8)
                        self.dones = torch.zeros(100, dtype=torch.bool)
                        self.size = 50
                        self.position = 25
                    
                    def get_memory_usage_mb(self):
                        return 10.0  # 10 MB
                
                self.memory = MockMemory()
        
        agent = MockAgent()
        
        # Test saving checkpoint
        episode_rewards = [-20, -15, -10, -5, 0, 5, 10]
        training_stats = {'avg_loss': 0.15, 'avg_q_value': 2.5}
        
        checkpoint_path = manager.save_checkpoint(
            agent=agent,
            step=1000,
            episode=100,
            training_stats=training_stats,
            episode_rewards=episode_rewards,
            additional_data={'test_data': 'test_value'}
        )
        
        print(f"✓ Checkpoint saved to: {checkpoint_path}")
        
        # Test loading checkpoint
        checkpoint_data = manager.load_checkpoint(str(checkpoint_path))
        print("✓ Checkpoint loaded successfully")
        
        # Test restoring state
        new_agent = MockAgent()
        metadata = manager.restore_training_state(new_agent, checkpoint_data)
        print(f"✓ Training state restored from step {metadata['step']}")
        
        # Test checkpoint summary
        manager.print_checkpoint_summary()
        
        # Cleanup test files
        import shutil
        shutil.rmtree("test_checkpoints")
        print("✓ Test cleanup completed")
        
        print("✅ Checkpoint manager test passed!")
        return True
        
    except Exception as e:
        print(f"❌ Checkpoint manager test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    print("💾 Checkpoint Manager Implementation Test")
    print("=" * 60)
    
    success = test_checkpoint_manager()
    
    if success:
        print("\n🎉 Checkpoint Manager implementation completed successfully!")
    else:
        print("\n❌ Checkpoint Manager implementation has issues.")