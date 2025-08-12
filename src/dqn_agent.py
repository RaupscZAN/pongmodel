import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import random
import copy
try:
    from .dqn_network import DQNNetwork
    from .replay_buffer import ReplayBuffer
except ImportError:
    from dqn_network import DQNNetwork
    from replay_buffer import ReplayBuffer

class DQNAgent:
    def __init__(self, 
                 input_shape=(4, 84, 84),
                 n_actions=3,
                 learning_rate=1e-4,
                 batch_size=32,
                 gamma=0.99,
                 epsilon_start=1.0,
                 epsilon_end=0.01,
                 epsilon_decay_steps=100000,
                 target_update_freq=1000,
                 memory_size=100000,
                 min_replay_size=50000,
                 device=None):
        """
        Double DQN Agent for Atari Pong
        
        Args:
            input_shape: Shape of input states (channels, height, width)
            n_actions: Number of possible actions
            learning_rate: Learning rate for optimizer
            batch_size: Batch size for training
            gamma: Discount factor
            epsilon_start: Initial exploration rate
            epsilon_end: Final exploration rate
            epsilon_decay_steps: Steps over which to decay epsilon
            target_update_freq: Frequency of target network updates
            memory_size: Size of replay buffer
            min_replay_size: Minimum buffer size before training
            device: torch device
        """
        
        # Device setup
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device
        
        print(f"DQN Agent using device: {self.device}")
        
        # Environment parameters
        self.input_shape = input_shape
        self.n_actions = n_actions
        
        # Learning parameters
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.gamma = gamma
        self.target_update_freq = target_update_freq
        self.min_replay_size = min_replay_size
        
        # Epsilon (exploration) parameters
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay_steps = epsilon_decay_steps
        self.epsilon = epsilon_start
        self.epsilon_decay_rate = (epsilon_start - epsilon_end) / epsilon_decay_steps
        
        # Training counters
        self.step_count = 0
        self.training_step = 0
        
        # Neural networks
        self.q_network = DQNNetwork(input_shape, n_actions).to(self.device)
        self.target_network = DQNNetwork(input_shape, n_actions).to(self.device)
        
        # Initialize target network with same weights as main network
        self.update_target_network(soft_update=False)
        
        # Optimizer with gradient clipping
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=learning_rate)
        
        # Loss function
        self.loss_fn = nn.MSELoss()
        
        # Experience replay buffer
        self.memory = ReplayBuffer(capacity=memory_size, batch_size=batch_size, device=self.device)
        
        # Training statistics
        self.training_stats = {
            'losses': [],
            'q_values': [],
            'rewards': [],
            'epsilon_values': [],
            'target_updates': 0
        }
        
        print(f"DQN Agent initialized with {sum(p.numel() for p in self.q_network.parameters()):,} parameters")
    
    def get_epsilon(self):
        """Get current epsilon value"""
        return max(self.epsilon_end, self.epsilon_start - self.step_count * self.epsilon_decay_rate)
    
    def select_action(self, state, training=True):
        """
        Select action using epsilon-greedy policy
        
        Args:
            state: Current state (4, 84, 84) or tuple containing state
            training: Whether in training mode (affects epsilon)
        
        Returns:
            Selected action (0, 1, or 2 for 3-action Pong)
        """
        # Handle gym tuple returns
        if isinstance(state, tuple):
            state = state[0]
        
        if training:
            current_epsilon = self.get_epsilon()
        else:
            current_epsilon = 0.01  # Small epsilon for evaluation
        
        if random.random() < current_epsilon:
            # Random action (exploration)
            action = random.randint(0, self.n_actions - 1)
        else:
            # Greedy action (exploitation)
            with torch.no_grad():
                if isinstance(state, np.ndarray):
                    state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
                elif len(state.shape) == 3:
                    state = state.unsqueeze(0)
                
                # Verify input shape
                expected_shape = (1, *self.input_shape)
                if state.shape != expected_shape:
                    raise ValueError(f"Expected state shape {expected_shape}, got {state.shape}")
                
                q_values = self.q_network(state)
                action = q_values.argmax(1).item()
        
        # Validate action is within expected range
        assert 0 <= action < self.n_actions, f"Invalid action {action}, expected 0-{self.n_actions-1}"
        
        if training:
            self.step_count += 1
            self.epsilon = current_epsilon
        
        return action
    
    def store_transition(self, state, action, reward, next_state, done):
        """Store transition in replay buffer"""
        self.memory.push(state, action, reward, next_state, done)
    
    def can_train(self):
        """Check if agent can start training"""
        return len(self.memory) >= self.min_replay_size
    
    def train_step(self):
        """
        Perform one training step using Double DQN
        
        Returns:
            Dictionary with training statistics
        """
        if not self.can_train():
            return None
        
        # Sample batch from replay buffer
        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)
        
        # Current Q values
        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        
        # Double DQN: Use main network to select actions, target network to evaluate
        with torch.no_grad():
            # Select best actions using main network
            next_actions = self.q_network(next_states).argmax(1)
            # Evaluate actions using target network
            next_q_values = self.target_network(next_states).gather(1, next_actions.unsqueeze(1)).squeeze(1)
            
            # Compute target Q values
            target_q_values = rewards + (self.gamma * next_q_values * (~dones))
        
        # Compute loss
        loss = self.loss_fn(current_q_values, target_q_values)
        
        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), max_norm=1.0)
        
        self.optimizer.step()
        
        # Update target network
        self.training_step += 1
        if self.training_step % self.target_update_freq == 0:
            self.update_target_network()
            self.training_stats['target_updates'] += 1
        
        # Store training statistics
        stats = {
            'loss': loss.item(),
            'q_value_mean': current_q_values.mean().item(),
            'q_value_std': current_q_values.std().item(),
            'reward_mean': rewards.mean().item(),
            'epsilon': self.epsilon,
            'training_step': self.training_step,
            'buffer_size': len(self.memory)
        }
        
        # Update running statistics
        self.training_stats['losses'].append(stats['loss'])
        self.training_stats['q_values'].append(stats['q_value_mean'])
        self.training_stats['rewards'].append(stats['reward_mean'])
        self.training_stats['epsilon_values'].append(stats['epsilon'])
        
        return stats
    
    def update_target_network(self, soft_update=False, tau=0.005):
        """
        Update target network
        
        Args:
            soft_update: Whether to use soft update (polyak averaging)
            tau: Soft update parameter
        """
        if soft_update:
            # Soft update: θ_target = τ*θ_local + (1-τ)*θ_target
            for target_param, local_param in zip(self.target_network.parameters(), 
                                                 self.q_network.parameters()):
                target_param.data.copy_(tau * local_param.data + (1.0 - tau) * target_param.data)
        else:
            # Hard update: copy weights directly
            self.target_network.load_state_dict(self.q_network.state_dict())
    
    def save_model(self, filepath):
        """Save model and training state"""
        checkpoint = {
            'q_network_state_dict': self.q_network.state_dict(),
            'target_network_state_dict': self.target_network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'step_count': self.step_count,
            'training_step': self.training_step,
            'epsilon': self.epsilon,
            'training_stats': self.training_stats,
            'config': {
                'input_shape': self.input_shape,
                'n_actions': self.n_actions,
                'learning_rate': self.learning_rate,
                'batch_size': self.batch_size,
                'gamma': self.gamma,
                'epsilon_start': self.epsilon_start,
                'epsilon_end': self.epsilon_end,
                'epsilon_decay_steps': self.epsilon_decay_steps,
                'target_update_freq': self.target_update_freq
            }
        }
        
        torch.save(checkpoint, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath):
        """Load model and training state"""
        checkpoint = torch.load(filepath, map_location=self.device)
        
        self.q_network.load_state_dict(checkpoint['q_network_state_dict'])
        self.target_network.load_state_dict(checkpoint['target_network_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        self.step_count = checkpoint['step_count']
        self.training_step = checkpoint['training_step']
        self.epsilon = checkpoint['epsilon']
        self.training_stats = checkpoint['training_stats']
        
        print(f"Model loaded from {filepath}")
        print(f"Resuming from step {self.step_count}, training step {self.training_step}")
    
    def get_statistics(self):
        """Get comprehensive agent statistics"""
        stats = {
            'step_count': self.step_count,
            'training_step': self.training_step,
            'epsilon': self.epsilon,
            'buffer_size': len(self.memory),
            'buffer_full': self.memory.is_full(),
            'can_train': self.can_train(),
            'target_updates': self.training_stats['target_updates']
        }
        
        # Add recent training statistics if available
        if self.training_stats['losses']:
            recent_losses = self.training_stats['losses'][-100:]  # Last 100 losses
            recent_q_values = self.training_stats['q_values'][-100:]
            
            stats.update({
                'recent_loss_mean': np.mean(recent_losses),
                'recent_loss_std': np.std(recent_losses),
                'recent_q_value_mean': np.mean(recent_q_values),
                'recent_q_value_std': np.std(recent_q_values)
            })
        
        return stats
    
    def print_statistics(self):
        """Print agent statistics"""
        stats = self.get_statistics()
        
        print("\n" + "=" * 50)
        print("DQN Agent Statistics")
        print("=" * 50)
        print(f"Total Steps: {stats['step_count']:,}")
        print(f"Training Steps: {stats['training_step']:,}")
        print(f"Current Epsilon: {stats['epsilon']:.4f}")
        print(f"Buffer Size: {stats['buffer_size']:,}")
        print(f"Buffer Full: {stats['buffer_full']}")
        print(f"Can Train: {stats['can_train']}")
        print(f"Target Updates: {stats['target_updates']}")
        
        if 'recent_loss_mean' in stats:
            print("\nRecent Training Performance:")
            print(f"Loss (mean±std): {stats['recent_loss_mean']:.4f}±{stats['recent_loss_std']:.4f}")
            print(f"Q-Values (mean±std): {stats['recent_q_value_mean']:.3f}±{stats['recent_q_value_std']:.3f}")
        
        print("=" * 50)


def test_dqn_agent():
    """Test DQN agent functionality"""
    print("Testing DQN Agent...")
    
    try:
        # Create agent
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        agent = DQNAgent(
            input_shape=(4, 84, 84),
            n_actions=3,
            learning_rate=1e-4,
            batch_size=16,  # Smaller batch for testing
            memory_size=1000,  # Smaller buffer for testing
            min_replay_size=100,  # Smaller minimum for testing
            device=device
        )
        print("✓ Agent created successfully")
        
        # Test action selection
        dummy_state = np.random.randint(0, 256, (4, 84, 84), dtype=np.uint8)
        
        # Test exploration
        action = agent.select_action(dummy_state, training=True)
        print(f"✓ Action selection (training): {action}")
        
        # Test exploitation
        action = agent.select_action(dummy_state, training=False)
        print(f"✓ Action selection (evaluation): {action}")
        
        # Test transition storage
        next_state = np.random.randint(0, 256, (4, 84, 84), dtype=np.uint8)
        agent.store_transition(dummy_state, action, 1.0, next_state, False)
        print("✓ Transition storage successful")
        
        # Add more transitions to reach minimum replay size
        print("Adding transitions to buffer...")
        for i in range(150):
            state = np.random.randint(0, 256, (4, 84, 84), dtype=np.uint8)
            action = np.random.randint(0, 3)
            reward = np.random.uniform(-1, 1)
            next_state = np.random.randint(0, 256, (4, 84, 84), dtype=np.uint8)
            done = np.random.random() < 0.1
            
            agent.store_transition(state, action, reward, next_state, done)
        
        print(f"✓ Buffer filled with {len(agent.memory)} transitions")
        
        # Test training step
        if agent.can_train():
            stats = agent.train_step()
            print("✓ Training step successful")
            print(f"  Loss: {stats['loss']:.4f}")
            print(f"  Q-value mean: {stats['q_value_mean']:.3f}")
            print(f"  Epsilon: {stats['epsilon']:.4f}")
        
        # Test statistics
        agent.print_statistics()
        
        print("✓ All DQN agent tests passed!")
        return True
        
    except Exception as e:
        print(f"✗ DQN agent test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    print("🤖 DQN Agent Implementation Test")
    print("=" * 50)
    
    success = test_dqn_agent()
    
    if success:
        print("\n🎉 DQN Agent implementation completed successfully!")
    else:
        print("\n❌ DQN Agent implementation has issues.")