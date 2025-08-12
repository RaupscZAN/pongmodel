import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class DQNNetwork(nn.Module):
    def __init__(self, input_shape=(4, 84, 84), n_actions=3):
        super(DQNNetwork, self).__init__()
        
        self.input_shape = input_shape
        self.n_actions = n_actions
        
        # CNN layers for feature extraction
        self.conv1 = nn.Conv2d(input_shape[0], 32, kernel_size=8, stride=4, padding=0)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=0)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=0)
        
        # Calculate the size of flattened features
        conv_out_size = self._get_conv_out_size(input_shape)
        
        # Fully connected layers
        self.fc1 = nn.Linear(conv_out_size, 512)
        self.fc2 = nn.Linear(512, n_actions)
        
        # Initialize weights
        self._initialize_weights()
    
    def _get_conv_out_size(self, shape):
        """Calculate the output size after conv layers"""
        with torch.no_grad():
            x = torch.zeros(1, *shape)
            x = self.conv1(x)
            x = self.conv2(x)
            x = self.conv3(x)
            return int(np.prod(x.size()))
    
    def _initialize_weights(self):
        """Initialize network weights using Xavier/Glorot initialization"""
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.constant_(module.bias, 0)
    
    def forward(self, x):
        """Forward pass through the network"""
        # Ensure input is float and in correct range
        if x.dtype != torch.float32:
            x = x.float()
        
        # Normalize pixel values to [0, 1] if they're in [0, 255]
        if x.max() > 1.0:
            x = x / 255.0
        
        # Conv layers with ReLU activation
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        
        # Flatten for fully connected layers
        x = x.view(x.size(0), -1)
        
        # Fully connected layers
        x = F.relu(self.fc1(x))
        q_values = self.fc2(x)
        
        return q_values
    
    def get_action(self, state, epsilon=0.0):
        """Get action using epsilon-greedy policy"""
        if np.random.random() < epsilon:
            return np.random.randint(0, self.n_actions)
        
        with torch.no_grad():
            if isinstance(state, np.ndarray):
                state = torch.FloatTensor(state).unsqueeze(0)
            elif len(state.shape) == 3:
                state = state.unsqueeze(0)
            
            q_values = self.forward(state)
            action = q_values.argmax(dim=1).item()
            
        return action
    
    def get_q_values(self, state):
        """Get Q-values for given state"""
        with torch.no_grad():
            if isinstance(state, np.ndarray):
                state = torch.FloatTensor(state).unsqueeze(0)
            elif len(state.shape) == 3:
                state = state.unsqueeze(0)
                
            q_values = self.forward(state)
            return q_values.squeeze().cpu().numpy()


def create_dqn_network(input_shape=(4, 84, 84), n_actions=3, device='cpu'):
    """Factory function to create DQN network"""
    network = DQNNetwork(input_shape, n_actions)
    network = network.to(device)
    return network


def print_network_summary(network, input_shape=(4, 84, 84)):
    """Print detailed network architecture summary"""
    print("=" * 60)
    print("DQN Network Architecture Summary")
    print("=" * 60)
    
    print(f"Input Shape: {input_shape}")
    print(f"Number of Actions: {network.n_actions}")
    print()
    
    # Create dummy input to get layer outputs
    dummy_input = torch.zeros(1, *input_shape)
    
    print("Layer Details:")
    print("-" * 60)
    
    with torch.no_grad():
        x = dummy_input
        print(f"Input: {list(x.shape)}")
        
        x = network.conv1(x)
        print(f"Conv1 (32 filters, 8x8, stride=4): {list(x.shape)}")
        x = F.relu(x)
        
        x = network.conv2(x)
        print(f"Conv2 (64 filters, 4x4, stride=2): {list(x.shape)}")
        x = F.relu(x)
        
        x = network.conv3(x)
        print(f"Conv3 (64 filters, 3x3, stride=1): {list(x.shape)}")
        x = F.relu(x)
        
        x = x.view(x.size(0), -1)
        print(f"Flattened: {list(x.shape)}")
        
        x = network.fc1(x)
        print(f"FC1 (512 units): {list(x.shape)}")
        x = F.relu(x)
        
        x = network.fc2(x)
        print(f"FC2 (output): {list(x.shape)}")
    
    print()
    
    # Count parameters
    total_params = sum(p.numel() for p in network.parameters())
    trainable_params = sum(p.numel() for p in network.parameters() if p.requires_grad)
    
    print("Parameter Count:")
    print("-" * 60)
    print(f"Total Parameters: {total_params:,}")
    print(f"Trainable Parameters: {trainable_params:,}")
    
    # Memory estimation
    param_size = total_params * 4 / (1024 ** 2)  # 4 bytes per float32, convert to MB
    print(f"Estimated Model Size: {param_size:.2f} MB")
    
    print("=" * 60)


def test_network_functionality():
    """Test basic network functionality"""
    print("Testing DQN Network Functionality...")
    
    try:
        # Create network
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        network = create_dqn_network(device=device)
        print(f"✓ Network created successfully on {device}")
        
        # Test forward pass
        batch_size = 4
        dummy_input = torch.randint(0, 256, (batch_size, 4, 84, 84), dtype=torch.float32)
        dummy_input = dummy_input.to(device)
        
        output = network(dummy_input)
        print(f"✓ Forward pass successful: {list(output.shape)}")
        
        # Test action selection
        single_state = dummy_input[0]
        action = network.get_action(single_state, epsilon=0.1)
        print(f"✓ Action selection successful: action = {action}")
        
        # Test Q-value extraction
        q_values = network.get_q_values(single_state)
        print(f"✓ Q-values extraction successful: {q_values}")
        
        # Test gradient computation
        target = torch.randint(0, 3, (batch_size,), dtype=torch.long).to(device)
        loss_fn = nn.CrossEntropyLoss()
        loss = loss_fn(output, target)
        loss.backward()
        print(f"✓ Gradient computation successful: loss = {loss.item():.4f}")
        
        print("✓ All network functionality tests passed!")
        return True
        
    except Exception as e:
        print(f"✗ Network functionality test failed: {e}")
        return False


if __name__ == "__main__":
    # Test network creation and functionality
    print("🧠 DQN Network Implementation Test")
    print("=" * 50)
    
    # Create and test network
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    network = create_dqn_network(device=device)
    print_network_summary(network)
    
    success = test_network_functionality()
    
    if success:
        print("\n🎉 DQN Network implementation completed successfully!")
    else:
        print("\n❌ DQN Network implementation has issues.")