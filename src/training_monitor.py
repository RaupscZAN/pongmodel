import matplotlib.pyplot as plt
import matplotlib.animation as animation
import numpy as np
from collections import deque
import threading
import time
from pathlib import Path
from datetime import datetime
import queue
import warnings

# Suppress matplotlib warnings
warnings.filterwarnings('ignore', category=UserWarning)

class TrainingMonitor:
    """
    Real-time training visualization dashboard
    Creates live plots of training progress with 4 subplots:
    1. Episode rewards with moving average
    2. Epsilon decay progression
    3. Training loss over time
    4. Q-value evolution
    """
    
    def __init__(self, 
                 max_points: int = 1000,
                 update_interval: int = 1000,  # milliseconds
                 save_frequency: int = 10000,
                 save_dir: str = "plots"):
        """
        Initialize training monitor
        
        Args:
            max_points: Maximum points to display on plots
            update_interval: Update interval in milliseconds
            save_frequency: Save plots every N updates
            save_dir: Directory to save plot images
        """
        self.max_points = max_points
        self.update_interval = update_interval
        self.save_frequency = save_frequency
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        # Data storage
        self.episode_rewards = deque(maxlen=max_points)
        self.reward_steps = deque(maxlen=max_points)
        self.epsilon_values = deque(maxlen=max_points)
        self.epsilon_steps = deque(maxlen=max_points)
        self.loss_values = deque(maxlen=max_points)
        self.loss_steps = deque(maxlen=max_points)
        self.q_values = deque(maxlen=max_points)
        self.q_value_steps = deque(maxlen=max_points)
        
        # Moving averages
        self.reward_ma_window = 100
        self.loss_ma_window = 50
        
        # Milestone markers
        self.milestones = {}  # {step: name}
        self.milestone_colors = ['red', 'orange', 'purple', 'brown', 'pink']
        
        # Thread-safe data queue
        self.data_queue = queue.Queue()
        self.is_running = False
        self.update_count = 0
        
        # Initialize plots
        self._setup_plots()
        
        print(f"📈 Training Monitor initialized")
        print(f"   Max points: {max_points}")
        print(f"   Update interval: {update_interval}ms")
        print(f"   Save directory: {save_dir}")
    
    def _setup_plots(self):
        """Setup matplotlib figure and subplots"""
        # Use non-blocking backend
        plt.ion()
        
        # Create figure and subplots
        self.fig, self.axes = plt.subplots(2, 2, figsize=(15, 10))
        self.fig.suptitle('DQN Training Monitor - Real-time Dashboard', fontsize=16)
        
        # Setup individual plots
        self.ax_reward = self.axes[0, 0]
        self.ax_epsilon = self.axes[0, 1]
        self.ax_loss = self.axes[1, 0]
        self.ax_qvalue = self.axes[1, 1]
        
        # Initialize plot elements
        self._setup_reward_plot()
        self._setup_epsilon_plot()
        self._setup_loss_plot()
        self._setup_qvalue_plot()
        
        plt.tight_layout()
        plt.show(block=False)
        plt.draw()
    
    def _setup_reward_plot(self):
        """Setup episode rewards plot"""
        self.ax_reward.set_title('Episode Rewards')
        self.ax_reward.set_xlabel('Episode')
        self.ax_reward.set_ylabel('Reward')
        self.ax_reward.grid(True, alpha=0.3)
        
        # Initialize empty lines
        self.reward_line, = self.ax_reward.plot([], [], 'b-', alpha=0.6, label='Episode Reward')
        self.reward_ma_line, = self.ax_reward.plot([], [], 'r-', linewidth=2, 
                                                  label=f'MA({self.reward_ma_window})')
        
        self.ax_reward.legend()
        self.ax_reward.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    
    def _setup_epsilon_plot(self):
        """Setup epsilon decay plot"""
        self.ax_epsilon.set_title('Epsilon (Exploration Rate)')
        self.ax_epsilon.set_xlabel('Training Step')
        self.ax_epsilon.set_ylabel('Epsilon')
        self.ax_epsilon.grid(True, alpha=0.3)
        self.ax_epsilon.set_ylim(0, 1.1)
        
        self.epsilon_line, = self.ax_epsilon.plot([], [], 'r-', linewidth=2)
    
    def _setup_loss_plot(self):
        """Setup training loss plot"""
        self.ax_loss.set_title('Training Loss')
        self.ax_loss.set_xlabel('Training Step')
        self.ax_loss.set_ylabel('Loss')
        self.ax_loss.grid(True, alpha=0.3)
        
        self.loss_line, = self.ax_loss.plot([], [], 'orange', alpha=0.6, label='Loss')
        self.loss_ma_line, = self.ax_loss.plot([], [], 'red', linewidth=2,
                                              label=f'MA({self.loss_ma_window})')
        
        self.ax_loss.legend()
    
    def _setup_qvalue_plot(self):
        """Setup Q-value evolution plot"""
        self.ax_qvalue.set_title('Q-Value Evolution')
        self.ax_qvalue.set_xlabel('Training Step')
        self.ax_qvalue.set_ylabel('Average Q-Value')
        self.ax_qvalue.grid(True, alpha=0.3)
        
        self.qvalue_line, = self.ax_qvalue.plot([], [], 'g-', linewidth=2)
    
    def add_data(self, 
                step: int,
                episode: int = None,
                episode_reward: float = None,
                epsilon: float = None,
                training_loss: float = None,
                q_value: float = None):
        """
        Add new data point (thread-safe)
        
        Args:
            step: Current training step
            episode: Episode number
            episode_reward: Episode reward
            epsilon: Current epsilon value
            training_loss: Training loss
            q_value: Average Q-value
        """
        data = {
            'step': step,
            'episode': episode,
            'episode_reward': episode_reward,
            'epsilon': epsilon,
            'training_loss': training_loss,
            'q_value': q_value
        }
        
        self.data_queue.put(data)
    
    def _process_data_queue(self):
        """Process queued data updates"""
        while not self.data_queue.empty():
            try:
                data = self.data_queue.get_nowait()
                
                step = data['step']
                
                # Add episode reward
                if data['episode_reward'] is not None and data['episode'] is not None:
                    self.episode_rewards.append(data['episode_reward'])
                    self.reward_steps.append(data['episode'])
                
                # Add epsilon
                if data['epsilon'] is not None:
                    self.epsilon_values.append(data['epsilon'])
                    self.epsilon_steps.append(step)
                
                # Add training loss
                if data['training_loss'] is not None:
                    self.loss_values.append(data['training_loss'])
                    self.loss_steps.append(step)
                
                # Add Q-value
                if data['q_value'] is not None:
                    self.q_values.append(data['q_value'])
                    self.q_value_steps.append(step)
                    
            except queue.Empty:
                break
    
    def add_milestone(self, step: int, name: str):
        """Add milestone marker to plots"""
        self.milestones[step] = name
        print(f"📍 Milestone added to plot: {name} at step {step:,}")
    
    def update_plots(self):
        """Update all plots with current data"""
        try:
            # Process any queued data
            self._process_data_queue()
            
            # Update reward plot
            self._update_reward_plot()
            
            # Update epsilon plot
            self._update_epsilon_plot()
            
            # Update loss plot
            self._update_loss_plot()
            
            # Update Q-value plot
            self._update_qvalue_plot()
            
            # Add milestone markers
            self._add_milestone_markers()
            
            # Redraw
            self.fig.canvas.draw()
            self.fig.canvas.flush_events()
            
            self.update_count += 1
            
            # Save plots periodically
            if self.update_count % (self.save_frequency // 100) == 0:
                self.save_plots()
                
        except Exception as e:
            print(f"Warning: Plot update failed: {e}")
    
    def _update_reward_plot(self):
        """Update episode rewards plot"""
        if not self.episode_rewards:
            return
        
        # Update raw rewards line
        x_data = list(self.reward_steps)
        y_data = list(self.episode_rewards)
        
        self.reward_line.set_data(x_data, y_data)
        
        # Calculate and update moving average
        if len(y_data) >= self.reward_ma_window:
            ma_y = []
            ma_x = []
            for i in range(self.reward_ma_window - 1, len(y_data)):
                window_start = max(0, i - self.reward_ma_window + 1)
                ma_value = np.mean(y_data[window_start:i + 1])
                ma_y.append(ma_value)
                ma_x.append(x_data[i])
            
            self.reward_ma_line.set_data(ma_x, ma_y)
        
        # Update axis limits
        if x_data and y_data:
            self.ax_reward.set_xlim(min(x_data), max(x_data))
            y_min, y_max = min(y_data), max(y_data)
            y_margin = (y_max - y_min) * 0.1
            self.ax_reward.set_ylim(y_min - y_margin, y_max + y_margin)
    
    def _update_epsilon_plot(self):
        """Update epsilon plot"""
        if not self.epsilon_values:
            return
        
        x_data = list(self.epsilon_steps)
        y_data = list(self.epsilon_values)
        
        self.epsilon_line.set_data(x_data, y_data)
        
        if x_data:
            self.ax_epsilon.set_xlim(min(x_data), max(x_data))
    
    def _update_loss_plot(self):
        """Update training loss plot"""
        if not self.loss_values:
            return
        
        x_data = list(self.loss_steps)
        y_data = list(self.loss_values)
        
        self.loss_line.set_data(x_data, y_data)
        
        # Calculate moving average for loss
        if len(y_data) >= self.loss_ma_window:
            ma_y = []
            ma_x = []
            for i in range(self.loss_ma_window - 1, len(y_data)):
                window_start = max(0, i - self.loss_ma_window + 1)
                ma_value = np.mean(y_data[window_start:i + 1])
                ma_y.append(ma_value)
                ma_x.append(x_data[i])
            
            self.loss_ma_line.set_data(ma_x, ma_y)
        
        # Update axis limits
        if x_data and y_data:
            self.ax_loss.set_xlim(min(x_data), max(x_data))
            y_min, y_max = min(y_data), max(y_data)
            if y_max > y_min:
                y_margin = (y_max - y_min) * 0.1
                self.ax_loss.set_ylim(max(0, y_min - y_margin), y_max + y_margin)
    
    def _update_qvalue_plot(self):
        """Update Q-value plot"""
        if not self.q_values:
            return
        
        x_data = list(self.q_value_steps)
        y_data = list(self.q_values)
        
        self.qvalue_line.set_data(x_data, y_data)
        
        if x_data and y_data:
            self.ax_qvalue.set_xlim(min(x_data), max(x_data))
            y_min, y_max = min(y_data), max(y_data)
            y_margin = max(abs(y_max - y_min) * 0.1, 0.1)
            self.ax_qvalue.set_ylim(y_min - y_margin, y_max + y_margin)
    
    def _add_milestone_markers(self):
        """Add vertical lines for milestones"""
        for step, name in self.milestones.items():
            color = self.milestone_colors[len(self.milestone_colors) % len(self.milestone_colors)]
            
            # Add to all plots where the step is visible
            for ax in [self.ax_epsilon, self.ax_loss, self.ax_qvalue]:
                if hasattr(ax, '_milestone_lines'):
                    if step not in ax._milestone_lines:
                        line = ax.axvline(x=step, color=color, linestyle='--', 
                                        alpha=0.7, label=f'{name}')
                        ax._milestone_lines[step] = line
                else:
                    ax._milestone_lines = {}
                    line = ax.axvline(x=step, color=color, linestyle='--', 
                                    alpha=0.7, label=f'{name}')
                    ax._milestone_lines[step] = line
    
    def save_plots(self, filename: str = None):
        """Save current plots to file"""
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"training_dashboard_{timestamp}.png"
        
        filepath = self.save_dir / filename
        
        try:
            self.fig.savefig(filepath, dpi=150, bbox_inches='tight')
            print(f"📊 Plots saved: {filepath}")
        except Exception as e:
            print(f"Warning: Failed to save plots: {e}")
    
    def start_live_monitoring(self):
        """Start live monitoring in separate thread"""
        def monitor_loop():
            self.is_running = True
            while self.is_running:
                self.update_plots()
                time.sleep(self.update_interval / 1000.0)
        
        monitor_thread = threading.Thread(target=monitor_loop, daemon=True)
        monitor_thread.start()
        print(f"🎯 Live monitoring started (update interval: {self.update_interval}ms)")
    
    def stop_live_monitoring(self):
        """Stop live monitoring"""
        self.is_running = False
        print("⏹️  Live monitoring stopped")
    
    def close(self):
        """Close plots and cleanup"""
        self.stop_live_monitoring()
        plt.close(self.fig)
        print("📈 Training monitor closed")
    
    def get_summary_stats(self):
        """Get summary statistics for current data"""
        stats = {}
        
        if self.episode_rewards:
            recent_rewards = list(self.episode_rewards)[-100:]  # Last 100 episodes
            stats['rewards'] = {
                'total_episodes': len(self.episode_rewards),
                'avg_recent': np.mean(recent_rewards),
                'std_recent': np.std(recent_rewards),
                'min_recent': np.min(recent_rewards),
                'max_recent': np.max(recent_rewards),
                'best_ever': np.max(self.episode_rewards)
            }
        
        if self.loss_values:
            recent_losses = list(self.loss_values)[-50:]  # Last 50 training steps
            stats['training'] = {
                'avg_loss_recent': np.mean(recent_losses),
                'min_loss_recent': np.min(recent_losses),
                'training_steps': len(self.loss_values)
            }
        
        if self.epsilon_values:
            stats['exploration'] = {
                'current_epsilon': self.epsilon_values[-1],
                'min_epsilon': np.min(self.epsilon_values)
            }
        
        if self.q_values:
            stats['q_values'] = {
                'current_q': self.q_values[-1],
                'avg_q_recent': np.mean(list(self.q_values)[-50:]),
                'max_q_ever': np.max(self.q_values)
            }
        
        return stats


def test_training_monitor():
    """Test training monitor functionality"""
    print("Testing Training Monitor...")
    
    try:
        # Create monitor
        monitor = TrainingMonitor(
            max_points=100,
            update_interval=100,  # Fast updates for testing
            save_frequency=10,
            save_dir="test_plots"
        )
        
        print("✓ Monitor created")
        
        # Add test milestones
        monitor.add_milestone(500, "Exploration Complete")
        monitor.add_milestone(1500, "Learning Start")
        
        # Simulate training data
        print("Simulating training data...")
        
        for i in range(50):
            step = i * 100
            episode = i + 1
            
            # Simulate improving rewards
            base_reward = -20 + i * 0.6
            episode_reward = base_reward + np.random.normal(0, 2)
            
            # Simulate decreasing epsilon
            epsilon = max(0.01, 1.0 - i * 0.02)
            
            # Simulate training loss
            training_loss = max(0.01, 1.0 - i * 0.015 + np.random.normal(0, 0.05))
            
            # Simulate Q-values
            q_value = i * 0.1 + np.random.normal(0, 0.2)
            
            monitor.add_data(
                step=step,
                episode=episode,
                episode_reward=episode_reward,
                epsilon=epsilon,
                training_loss=training_loss,
                q_value=q_value
            )
            
            # Update plots periodically
            if i % 5 == 0:
                monitor.update_plots()
                time.sleep(0.05)  # Brief pause
        
        # Final update
        monitor.update_plots()
        
        # Get summary stats
        stats = monitor.get_summary_stats()
        print("\nSummary Statistics:")
        for category, data in stats.items():
            print(f"  {category}: {data}")
        
        # Save final plots
        monitor.save_plots("test_final_dashboard.png")
        
        # Cleanup
        time.sleep(1)  # Let final updates complete
        monitor.close()
        
        # Cleanup test files
        import shutil
        if Path("test_plots").exists():
            shutil.rmtree("test_plots")
        
        print("✅ Training monitor test completed successfully!")
        return True
        
    except Exception as e:
        print(f"❌ Training monitor test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    print("📈 Training Monitor Implementation Test")
    print("=" * 60)
    
    success = test_training_monitor()
    
    if success:
        print("\n🎉 Training Monitor implementation completed successfully!")
    else:
        print("\n❌ Training Monitor implementation has issues.")