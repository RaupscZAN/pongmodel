import os
import numpy as np
import torch
import subprocess
import threading
import time
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional, Union
import socket

try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_AVAILABLE = True
except ImportError:
    print("Warning: TensorBoard not available. Install with: pip install tensorboard")
    TENSORBOARD_AVAILABLE = False


class TensorBoardLogger:
    """
    Comprehensive TensorBoard integration for DQN training
    Logs scalars, histograms, images, and custom metrics
    """
    
    def __init__(self, 
                 log_dir: str = "logs/tensorboard",
                 experiment_name: str = None,
                 launch_tensorboard: bool = False,
                 port: int = 6006):
        """
        Initialize TensorBoard logger
        
        Args:
            log_dir: Directory for TensorBoard logs
            experiment_name: Name for this experiment
            launch_tensorboard: Auto-launch TensorBoard server
            port: Port for TensorBoard server
        """
        if not TENSORBOARD_AVAILABLE:
            print("⚠️  TensorBoard not available. Logging disabled.")
            self.enabled = False
            return
        
        self.enabled = True
        self.port = port
        
        # Setup log directory with timestamp
        if experiment_name is None:
            experiment_name = f"pong_dqn_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        self.log_dir = Path(log_dir) / experiment_name
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize TensorBoard writer
        self.writer = SummaryWriter(log_dir=str(self.log_dir))
        
        # Tracking variables
        self.step_count = 0
        self.episode_count = 0
        self.last_histogram_step = 0
        self.histogram_frequency = 1000  # Log histograms every N steps
        
        # Performance tracking
        self.episode_rewards = []
        self.episode_lengths = []
        self.win_rate_window = 100  # Calculate win rate over last N episodes
        
        print(f"📊 TensorBoard Logger initialized")
        print(f"   Log directory: {self.log_dir}")
        print(f"   Experiment: {experiment_name}")
        
        # Launch TensorBoard server if requested
        if launch_tensorboard:
            self.launch_tensorboard_server()
    
    def log_scalar(self, tag: str, value: float, step: Optional[int] = None):
        """Log scalar value"""
        if not self.enabled:
            return
        
        if step is None:
            step = self.step_count
        
        self.writer.add_scalar(tag, value, step)
    
    def log_scalars(self, tag: str, value_dict: Dict[str, float], step: Optional[int] = None):
        """Log multiple scalars with same tag"""
        if not self.enabled:
            return
        
        if step is None:
            step = self.step_count
        
        self.writer.add_scalars(tag, value_dict, step)
    
    def log_histogram(self, tag: str, values: Union[torch.Tensor, np.ndarray], step: Optional[int] = None):
        """Log histogram of values"""
        if not self.enabled:
            return
        
        if step is None:
            step = self.step_count
        
        if isinstance(values, np.ndarray):
            values = torch.from_numpy(values)
        
        self.writer.add_histogram(tag, values, step)
    
    def log_image(self, tag: str, img: Union[torch.Tensor, np.ndarray], step: Optional[int] = None):
        """Log image"""
        if not self.enabled:
            return
        
        if step is None:
            step = self.step_count
        
        # Ensure image is in correct format (C, H, W) and range [0, 1]
        if isinstance(img, np.ndarray):
            img = torch.from_numpy(img)
        
        if img.max() > 1.0:
            img = img / 255.0
        
        # Handle different input formats
        if len(img.shape) == 2:  # (H, W) -> (1, H, W)
            img = img.unsqueeze(0)
        elif len(img.shape) == 3 and img.shape[0] > 3:  # Likely (H, W, C) -> (C, H, W)
            img = img.permute(2, 0, 1)
        
        self.writer.add_image(tag, img, step)
    
    def log_training_step(self, 
                         step: int,
                         training_loss: float,
                         q_values: torch.Tensor,
                         epsilon: float,
                         learning_rate: float = None):
        """Log training step metrics"""
        if not self.enabled:
            return
        
        self.step_count = step
        
        # Basic training metrics
        self.log_scalar("Training/Loss", training_loss, step)
        self.log_scalar("Training/Epsilon", epsilon, step)
        
        if learning_rate is not None:
            self.log_scalar("Training/LearningRate", learning_rate, step)
        
        # Q-value statistics
        if q_values is not None and len(q_values) > 0:
            q_values_np = q_values.detach().cpu().numpy()
            self.log_scalar("QValues/Mean", np.mean(q_values_np), step)
            self.log_scalar("QValues/Std", np.std(q_values_np), step)
            self.log_scalar("QValues/Max", np.max(q_values_np), step)
            self.log_scalar("QValues/Min", np.min(q_values_np), step)
            
            # Log histogram periodically
            if step - self.last_histogram_step >= self.histogram_frequency:
                self.log_histogram("QValues/Distribution", q_values, step)
                self.last_histogram_step = step
    
    def log_episode(self, 
                   episode: int,
                   episode_reward: float,
                   episode_length: int,
                   step: int,
                   won: bool = None):
        """Log episode completion metrics"""
        if not self.enabled:
            return
        
        self.episode_count = episode
        self.episode_rewards.append(episode_reward)
        self.episode_lengths.append(episode_length)
        
        # Basic episode metrics
        self.log_scalar("Episode/Reward", episode_reward, step)
        self.log_scalar("Episode/Length", episode_length, step)
        
        # Moving averages
        if len(self.episode_rewards) >= 10:
            recent_rewards = self.episode_rewards[-100:]  # Last 100 episodes
            self.log_scalar("Episode/RewardMA100", np.mean(recent_rewards), step)
            self.log_scalar("Episode/RewardStd100", np.std(recent_rewards), step)
            
            # Performance percentiles
            self.log_scalar("Episode/Reward75th", np.percentile(recent_rewards, 75), step)
            self.log_scalar("Episode/Reward25th", np.percentile(recent_rewards, 25), step)
        
        # Win rate tracking (if applicable)
        if won is not None:
            recent_episodes = min(len(self.episode_rewards), self.win_rate_window)
            if hasattr(self, 'wins'):
                self.wins.append(won)
                if len(self.wins) > self.win_rate_window:
                    self.wins.pop(0)
            else:
                self.wins = [won]
            
            win_rate = sum(self.wins) / len(self.wins)
            self.log_scalar("Episode/WinRate", win_rate, step)
        
        # Episode length statistics
        if len(self.episode_lengths) >= 10:
            recent_lengths = self.episode_lengths[-100:]
            self.log_scalar("Episode/LengthMA100", np.mean(recent_lengths), step)
    
    def log_network_weights(self, network: torch.nn.Module, step: int, prefix: str = "Network"):
        """Log network weight histograms"""
        if not self.enabled:
            return
        
        for name, param in network.named_parameters():
            if param.requires_grad:
                # Log weight distributions
                self.log_histogram(f"{prefix}/Weights/{name}", param.data, step)
                
                # Log gradient distributions (if available)
                if param.grad is not None:
                    self.log_histogram(f"{prefix}/Gradients/{name}", param.grad, step)
                    
                    # Log gradient norms
                    grad_norm = torch.norm(param.grad)
                    self.log_scalar(f"{prefix}/GradNorms/{name}", grad_norm, step)
    
    def log_replay_buffer_stats(self, 
                               buffer_size: int,
                               buffer_capacity: int,
                               step: int):
        """Log replay buffer statistics"""
        if not self.enabled:
            return
        
        self.log_scalar("ReplayBuffer/Size", buffer_size, step)
        self.log_scalar("ReplayBuffer/Usage", buffer_size / buffer_capacity, step)
    
    def log_system_metrics(self, step: int):
        """Log system performance metrics"""
        if not self.enabled:
            return
        
        try:
            import psutil
            
            # Memory usage
            process = psutil.Process(os.getpid())
            memory_mb = process.memory_info().rss / (1024 ** 2)
            self.log_scalar("System/MemoryMB", memory_mb, step)
            
            # CPU usage
            cpu_percent = process.cpu_percent()
            self.log_scalar("System/CPUPercent", cpu_percent, step)
            
            # System memory
            system_memory = psutil.virtual_memory()
            self.log_scalar("System/MemoryUsagePercent", system_memory.percent, step)
            
            # GPU metrics (if available)
            if torch.cuda.is_available():
                gpu_memory = torch.cuda.memory_allocated() / (1024 ** 2)  # MB
                self.log_scalar("System/GPUMemoryMB", gpu_memory, step)
                
                gpu_utilization = torch.cuda.utilization()
                if gpu_utilization is not None:
                    self.log_scalar("System/GPUUtilization", gpu_utilization, step)
        
        except Exception as e:
            # Silently ignore system monitoring errors
            pass
    
    def log_game_frames(self, 
                       original_frame: np.ndarray,
                       preprocessed_frames: np.ndarray,
                       step: int):
        """Log game frames for visualization"""
        if not self.enabled:
            return
        
        try:
            # Log original frame
            if original_frame is not None:
                self.log_image("GameFrames/Original", original_frame, step)
            
            # Log preprocessed frames (stack of 4)
            if preprocessed_frames is not None:
                # Log the most recent frame
                recent_frame = preprocessed_frames[-1] if len(preprocessed_frames.shape) == 3 else preprocessed_frames
                self.log_image("GameFrames/Preprocessed", recent_frame, step)
                
                # Create montage of all 4 frames
                if len(preprocessed_frames.shape) == 3 and preprocessed_frames.shape[0] == 4:
                    frames = preprocessed_frames.cpu().numpy() if isinstance(preprocessed_frames, torch.Tensor) else preprocessed_frames
                    
                    # Create 2x2 grid
                    h, w = frames.shape[1], frames.shape[2]
                    montage = np.zeros((h*2, w*2))
                    montage[0:h, 0:w] = frames[0]
                    montage[0:h, w:2*w] = frames[1]
                    montage[h:2*h, 0:w] = frames[2]
                    montage[h:2*h, w:2*w] = frames[3]
                    
                    self.log_image("GameFrames/StackMontage", montage, step)
        
        except Exception as e:
            print(f"Warning: Failed to log game frames: {e}")
    
    def log_hyperparameters(self, hparams: Dict[str, Any], metrics: Dict[str, float] = None):
        """Log hyperparameters and results"""
        if not self.enabled:
            return
        
        if metrics is None:
            metrics = {}
        
        self.writer.add_hparams(hparams, metrics)
    
    def log_custom_metric(self, name: str, value: float, step: int):
        """Log custom metric"""
        if not self.enabled:
            return
        
        self.log_scalar(f"Custom/{name}", value, step)
    
    def launch_tensorboard_server(self):
        """Launch TensorBoard server in background"""
        if not self.enabled:
            return
        
        def run_tensorboard():
            try:
                # Check if port is available
                if self._is_port_in_use(self.port):
                    print(f"⚠️  Port {self.port} already in use. TensorBoard may already be running.")
                    return
                
                # Launch TensorBoard
                cmd = [
                    "tensorboard",
                    "--logdir", str(self.log_dir.parent),
                    "--port", str(self.port),
                    "--host", "localhost",
                    "--reload_interval", "30"
                ]
                
                print(f"🚀 Launching TensorBoard server...")
                print(f"   Command: {' '.join(cmd)}")
                print(f"   URL: http://localhost:{self.port}")
                
                process = subprocess.Popen(
                    cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL
                )
                
                # Give it time to start
                time.sleep(3)
                
                if process.poll() is None:  # Still running
                    print(f"✅ TensorBoard server started on http://localhost:{self.port}")
                else:
                    print(f"❌ Failed to start TensorBoard server")
                    
            except FileNotFoundError:
                print("❌ TensorBoard not found. Install with: pip install tensorboard")
            except Exception as e:
                print(f"❌ Failed to launch TensorBoard: {e}")
        
        # Run in background thread
        thread = threading.Thread(target=run_tensorboard, daemon=True)
        thread.start()
    
    def _is_port_in_use(self, port: int) -> bool:
        """Check if port is already in use"""
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            return s.connect_ex(('localhost', port)) == 0
    
    def flush(self):
        """Flush pending logs"""
        if not self.enabled:
            return
        
        self.writer.flush()
    
    def close(self):
        """Close TensorBoard writer"""
        if not self.enabled:
            return
        
        self.writer.close()
        print("📊 TensorBoard logger closed")
    
    def get_log_dir(self) -> str:
        """Get log directory path"""
        return str(self.log_dir) if self.enabled else ""


def test_tensorboard_logger():
    """Test TensorBoard logger functionality"""
    print("Testing TensorBoard Logger...")
    
    try:
        # Create logger (don't launch server for testing)
        logger = TensorBoardLogger(
            log_dir="test_tensorboard_logs",
            experiment_name="test_experiment",
            launch_tensorboard=False
        )
        
        if not logger.enabled:
            print("⚠️  TensorBoard not available, skipping test")
            return True
        
        print("✓ TensorBoard logger created")
        
        # Test scalar logging
        for i in range(50):
            step = i * 100
            
            # Training metrics
            logger.log_training_step(
                step=step,
                training_loss=1.0 - i * 0.015,
                q_values=torch.randn(32) + i * 0.1,
                epsilon=max(0.01, 1.0 - i * 0.02),
                learning_rate=1e-4
            )
            
            # Episode metrics (every few steps)
            if i % 5 == 0:
                episode = i // 5
                episode_reward = -20 + i * 0.6 + np.random.normal(0, 2)
                episode_length = 100 + np.random.randint(-20, 20)
                won = episode_reward > 0
                
                logger.log_episode(
                    episode=episode,
                    episode_reward=episode_reward,
                    episode_length=episode_length,
                    step=step,
                    won=won
                )
            
            # System metrics (every 10 steps)
            if i % 10 == 0:
                logger.log_system_metrics(step)
            
            # Replay buffer stats
            logger.log_replay_buffer_stats(
                buffer_size=min(50000, step * 2),
                buffer_capacity=100000,
                step=step
            )
        
        # Test network weights logging
        dummy_network = torch.nn.Sequential(
            torch.nn.Linear(84*84*4, 512),
            torch.nn.ReLU(),
            torch.nn.Linear(512, 3)
        )
        
        # Add some fake gradients
        for param in dummy_network.parameters():
            param.grad = torch.randn_like(param) * 0.01
        
        logger.log_network_weights(dummy_network, step=5000)
        
        # Test custom metrics
        logger.log_custom_metric("TestMetric", 42.0, 1000)
        
        # Test hyperparameters
        hparams = {
            "learning_rate": 1e-4,
            "batch_size": 32,
            "gamma": 0.99
        }
        metrics = {
            "best_reward": 15.5,
            "final_win_rate": 0.85
        }
        logger.log_hyperparameters(hparams, metrics)
        
        # Test image logging
        dummy_frame = np.random.randint(0, 256, (84, 84), dtype=np.uint8)
        dummy_stack = np.random.randint(0, 256, (4, 84, 84), dtype=np.uint8)
        
        logger.log_game_frames(
            original_frame=dummy_frame,
            preprocessed_frames=dummy_stack,
            step=1000
        )
        
        # Flush and close
        logger.flush()
        logger.close()
        
        # Cleanup test files
        import shutil
        if Path("test_tensorboard_logs").exists():
            shutil.rmtree("test_tensorboard_logs")
        
        print("✅ TensorBoard logger test completed successfully!")
        return True
        
    except Exception as e:
        print(f"❌ TensorBoard logger test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    print("📊 TensorBoard Logger Implementation Test")
    print("=" * 60)
    
    success = test_tensorboard_logger()
    
    if success:
        print("\n🎉 TensorBoard Logger implementation completed successfully!")
    else:
        print("\n❌ TensorBoard Logger implementation has issues.")