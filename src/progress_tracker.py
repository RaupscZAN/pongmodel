import time
import numpy as np
import psutil
import os
from collections import deque
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

class ProgressTracker:
    """
    Comprehensive progress tracking for DQN training
    Tracks performance metrics, time estimates, system resources,
    and provides formatted progress reporting with colors and alerts
    """
    
    def __init__(self, 
                 total_timesteps: int,
                 milestones: Dict[str, int],
                 performance_thresholds: Dict[str, float],
                 update_frequency: int = 1000):
        """
        Initialize progress tracker
        
        Args:
            total_timesteps: Total training timesteps
            milestones: Dictionary of milestone names and step counts
            performance_thresholds: Performance level thresholds
            update_frequency: How often to update estimates
        """
        self.total_timesteps = total_timesteps
        self.milestones = milestones
        self.performance_thresholds = performance_thresholds
        self.update_frequency = update_frequency
        
        # Training progress
        self.start_time = time.time()
        self.current_step = 0
        self.current_episode = 0
        self.last_update_time = self.start_time
        self.last_update_step = 0
        
        # Performance tracking
        self.episode_rewards = deque(maxlen=1000)  # Keep last 1000 episodes
        self.recent_rewards = deque(maxlen=100)    # Recent 100 for quick stats
        self.training_losses = deque(maxlen=1000)
        self.q_values = deque(maxlen=1000)
        
        # Speed tracking
        self.step_times = deque(maxlen=100)  # Last 100 update intervals
        self.steps_per_second_history = deque(maxlen=50)
        
        # Milestone tracking
        self.reached_milestones = set()
        self.milestone_times = {}
        
        # Performance level tracking
        self.current_performance_level = "poor"
        self.performance_history = []
        self.best_avg_reward = float('-inf')
        self.steps_without_improvement = 0
        
        # System monitoring
        self.process = psutil.Process(os.getpid())
        self.peak_memory_mb = 0
        
        print(f"📊 Progress Tracker initialized")
        print(f"   Total timesteps: {total_timesteps:,}")
        print(f"   Milestones: {len(milestones)}")
        print(f"   Performance levels: {len(performance_thresholds)}")
    
    def update(self, 
               step: int, 
               episode: int, 
               episode_reward: Optional[float] = None,
               training_loss: Optional[float] = None,
               q_value: Optional[float] = None,
               epsilon: Optional[float] = None):
        """
        Update progress tracking with new data
        
        Args:
            step: Current training step
            episode: Current episode number
            episode_reward: Reward from completed episode
            training_loss: Recent training loss
            q_value: Recent Q-value
            epsilon: Current epsilon value
        """
        current_time = time.time()
        
        # Update basic counters
        self.current_step = step
        self.current_episode = episode
        
        # Track episode reward
        if episode_reward is not None:
            self.episode_rewards.append(episode_reward)
            self.recent_rewards.append(episode_reward)
            
            # Check for performance improvement
            if len(self.recent_rewards) >= 50:
                current_avg = np.mean(self.recent_rewards)
                if current_avg > self.best_avg_reward:
                    self.best_avg_reward = current_avg
                    self.steps_without_improvement = 0
                else:
                    self.steps_without_improvement += 1
        
        # Track training metrics
        if training_loss is not None:
            self.training_losses.append(training_loss)
        
        if q_value is not None:
            self.q_values.append(q_value)
        
        # Update speed tracking
        if step > self.last_update_step:
            time_delta = current_time - self.last_update_time
            step_delta = step - self.last_update_step
            
            if time_delta > 0:
                steps_per_second = step_delta / time_delta
                self.steps_per_second_history.append(steps_per_second)
                self.step_times.append(time_delta)
                
                self.last_update_time = current_time
                self.last_update_step = step
        
        # Check milestones
        self._check_milestones(step)
        
        # Update performance level
        self._update_performance_level()
        
        # Update system monitoring
        self._update_system_stats()
    
    def _check_milestones(self, step: int):
        """Check and record milestone achievements"""
        for milestone_name, milestone_step in self.milestones.items():
            if step >= milestone_step and milestone_name not in self.reached_milestones:
                self.reached_milestones.add(milestone_name)
                self.milestone_times[milestone_name] = time.time()
                print(f"\n🎯 MILESTONE REACHED: {milestone_name} at step {step:,}")
    
    def _update_performance_level(self):
        """Update current performance level based on recent rewards"""
        if len(self.recent_rewards) < 10:
            return
        
        avg_reward = np.mean(self.recent_rewards)
        
        # Determine performance level
        new_level = "poor"
        for level, threshold in sorted(self.performance_thresholds.items(), 
                                      key=lambda x: x[1], reverse=True):
            if avg_reward >= threshold:
                new_level = level
                break
        
        # Check for level change
        if new_level != self.current_performance_level:
            print(f"\n📈 PERFORMANCE LEVEL UP: {self.current_performance_level} → {new_level}")
            print(f"   Average reward: {avg_reward:.2f}")
            
            self.performance_history.append({
                'step': self.current_step,
                'level': new_level,
                'avg_reward': avg_reward,
                'time': time.time()
            })
            
            self.current_performance_level = new_level
    
    def _update_system_stats(self):
        """Update system resource monitoring"""
        try:
            memory_mb = self.process.memory_info().rss / (1024 ** 2)
            self.peak_memory_mb = max(self.peak_memory_mb, memory_mb)
        except:
            pass  # Ignore errors in system monitoring
    
    def get_progress_stats(self) -> Dict:
        """Get comprehensive progress statistics"""
        current_time = time.time()
        elapsed_time = current_time - self.start_time
        
        # Calculate progress percentage
        progress_pct = (self.current_step / self.total_timesteps) * 100
        
        # Calculate time estimates
        if self.steps_per_second_history:
            avg_speed = np.mean(self.steps_per_second_history)
            remaining_steps = self.total_timesteps - self.current_step
            estimated_remaining_time = remaining_steps / avg_speed if avg_speed > 0 else 0
        else:
            avg_speed = 0
            estimated_remaining_time = 0
        
        # Performance statistics
        performance_stats = {}
        if self.recent_rewards:
            performance_stats = {
                'avg_reward_recent': np.mean(self.recent_rewards),
                'std_reward_recent': np.std(self.recent_rewards),
                'min_reward_recent': np.min(self.recent_rewards),
                'max_reward_recent': np.max(self.recent_rewards),
                'best_reward_ever': self.best_avg_reward
            }
        
        # Training statistics
        training_stats = {}
        if self.training_losses:
            training_stats['avg_loss_recent'] = np.mean(list(self.training_losses)[-50:])
        if self.q_values:
            training_stats['avg_q_value_recent'] = np.mean(list(self.q_values)[-50:])
        
        # System statistics
        try:
            current_memory_mb = self.process.memory_info().rss / (1024 ** 2)
            cpu_percent = self.process.cpu_percent()
            available_memory_gb = psutil.virtual_memory().available / (1024 ** 3)
        except:
            current_memory_mb = 0
            cpu_percent = 0
            available_memory_gb = 0
        
        return {
            # Progress
            'step': self.current_step,
            'episode': self.current_episode,
            'total_timesteps': self.total_timesteps,
            'progress_pct': progress_pct,
            
            # Timing
            'elapsed_time': elapsed_time,
            'estimated_remaining_time': estimated_remaining_time,
            'estimated_total_time': elapsed_time + estimated_remaining_time,
            'avg_steps_per_second': avg_speed,
            
            # Performance
            'current_performance_level': self.current_performance_level,
            'steps_without_improvement': self.steps_without_improvement,
            **performance_stats,
            
            # Training
            **training_stats,
            
            # Milestones
            'milestones_reached': len(self.reached_milestones),
            'total_milestones': len(self.milestones),
            'next_milestone': self._get_next_milestone(),
            
            # System
            'current_memory_mb': current_memory_mb,
            'peak_memory_mb': self.peak_memory_mb,
            'cpu_percent': cpu_percent,
            'available_memory_gb': available_memory_gb
        }
    
    def _get_next_milestone(self) -> Optional[Tuple[str, int]]:
        """Get the next unreached milestone"""
        unreached = [(name, step) for name, step in self.milestones.items() 
                    if name not in self.reached_milestones and step > self.current_step]
        
        if unreached:
            return min(unreached, key=lambda x: x[1])
        return None
    
    def print_progress(self, detailed: bool = False):
        """
        Print formatted progress report
        
        Args:
            detailed: Whether to show detailed statistics
        """
        stats = self.get_progress_stats()
        
        # Progress header
        print(f"\n{'='*70}")
        print(f"🚀 TRAINING PROGRESS - Step {stats['step']:,} / {stats['total_timesteps']:,}")
        print(f"{'='*70}")
        
        # Progress bar
        progress_bar = self._create_progress_bar(stats['progress_pct'])
        print(f"Progress: {progress_bar} {stats['progress_pct']:.1f}%")
        
        # Time information
        elapsed_str = self._format_time(stats['elapsed_time'])
        remaining_str = self._format_time(stats['estimated_remaining_time'])
        print(f"Elapsed: {elapsed_str} | Remaining: {remaining_str}")
        print(f"Speed: {stats['avg_steps_per_second']:.1f} steps/sec")
        
        # Performance information
        if 'avg_reward_recent' in stats:
            perf_color = self._get_performance_color(stats['current_performance_level'])
            print(f"\nPerformance Level: {perf_color}{stats['current_performance_level'].upper()}\033[0m")
            print(f"Recent Avg Reward: {stats['avg_reward_recent']:.2f} ± {stats['std_reward_recent']:.2f}")
            print(f"Best Avg Reward: {stats['best_reward_ever']:.2f}")
            
            if stats['steps_without_improvement'] > 0:
                print(f"Steps w/o improvement: {stats['steps_without_improvement']:,}")
        
        # Milestone information
        milestone_info = f"Milestones: {stats['milestones_reached']}/{stats['total_milestones']}"
        if stats['next_milestone']:
            name, step = stats['next_milestone']
            remaining_to_milestone = step - stats['step']
            milestone_info += f" | Next: {name} in {remaining_to_milestone:,} steps"
        print(f"\n{milestone_info}")
        
        # System information
        memory_color = "\033[91m" if stats['current_memory_mb'] > 8000 else "\033[92m"
        print(f"\nSystem: Memory {memory_color}{stats['current_memory_mb']:.0f}MB\033[0m "
              f"| Peak {stats['peak_memory_mb']:.0f}MB | CPU {stats['cpu_percent']:.1f}%")
        
        # Detailed statistics
        if detailed and 'avg_loss_recent' in stats:
            print(f"\nTraining Stats:")
            print(f"  Loss: {stats['avg_loss_recent']:.4f}")
            if 'avg_q_value_recent' in stats:
                print(f"  Q-Value: {stats['avg_q_value_recent']:.3f}")
        
        print(f"{'='*70}")
    
    def _create_progress_bar(self, progress_pct: float, width: int = 40) -> str:
        """Create ASCII progress bar"""
        filled_width = int(width * progress_pct / 100)
        bar = "█" * filled_width + "░" * (width - filled_width)
        
        # Color the bar based on progress
        if progress_pct < 25:
            color = "\033[91m"  # Red
        elif progress_pct < 50:
            color = "\033[93m"  # Yellow
        elif progress_pct < 75:
            color = "\033[94m"  # Blue
        else:
            color = "\033[92m"  # Green
        
        return f"{color}[{bar}]\033[0m"
    
    def _get_performance_color(self, level: str) -> str:
        """Get color code for performance level"""
        colors = {
            'poor': "\033[91m",      # Red
            'learning': "\033[93m",  # Yellow
            'decent': "\033[94m",    # Blue
            'good': "\033[92m",      # Green
            'excellent': "\033[95m", # Magenta
            'mastery': "\033[96m"    # Cyan
        }
        return colors.get(level, "\033[0m")
    
    def _format_time(self, seconds: float) -> str:
        """Format time duration as human-readable string"""
        if seconds < 60:
            return f"{seconds:.0f}s"
        elif seconds < 3600:
            minutes = int(seconds // 60)
            seconds = int(seconds % 60)
            return f"{minutes}m{seconds:02d}s"
        elif seconds < 86400:
            hours = int(seconds // 3600)
            minutes = int((seconds % 3600) // 60)
            return f"{hours}h{minutes:02d}m"
        else:
            days = int(seconds // 86400)
            hours = int((seconds % 86400) // 3600)
            return f"{days}d{hours:02d}h"
    
    def get_milestone_summary(self) -> Dict:
        """Get summary of milestone achievements"""
        total_time = time.time() - self.start_time
        
        summary = {
            'total_milestones': len(self.milestones),
            'reached_milestones': len(self.reached_milestones),
            'completion_rate': len(self.reached_milestones) / len(self.milestones) * 100,
            'milestones': []
        }
        
        for name, step in sorted(self.milestones.items(), key=lambda x: x[1]):
            milestone_info = {
                'name': name,
                'step': step,
                'reached': name in self.reached_milestones,
                'time_reached': self.milestone_times.get(name),
                'progress_when_reached': (step / self.total_timesteps) * 100
            }
            summary['milestones'].append(milestone_info)
        
        return summary
    
    def print_milestone_summary(self):
        """Print milestone achievement summary"""
        summary = self.get_milestone_summary()
        
        print(f"\n{'='*60}")
        print(f"🎯 MILESTONE SUMMARY")
        print(f"{'='*60}")
        print(f"Completion: {summary['reached_milestones']}/{summary['total_milestones']} "
              f"({summary['completion_rate']:.1f}%)")
        print()
        
        for milestone in summary['milestones']:
            status = "✅" if milestone['reached'] else "⏳"
            print(f"{status} {milestone['name']:20} Step {milestone['step']:8,} "
                  f"({milestone['progress_when_reached']:5.1f}%)")
            
            if milestone['reached'] and milestone['time_reached']:
                elapsed = milestone['time_reached'] - self.start_time
                print(f"   Reached after {self._format_time(elapsed)}")
        
        print(f"{'='*60}")
    
    def should_alert(self, alert_type: str) -> bool:
        """Check if an alert should be triggered"""
        stats = self.get_progress_stats()
        
        if alert_type == "memory_warning":
            return stats['current_memory_mb'] > 12000  # > 12GB
        
        elif alert_type == "training_stuck":
            return stats['steps_without_improvement'] > 100000  # No improvement for 100k steps
        
        elif alert_type == "milestone_reached":
            # This would be handled in _check_milestones
            return False
        
        elif alert_type == "performance_improvement":
            return len(self.performance_history) > 0 and \
                   self.performance_history[-1]['step'] == self.current_step
        
        return False


def test_progress_tracker():
    """Test progress tracker functionality"""
    print("Testing Progress Tracker...")
    
    try:
        # Create test tracker
        milestones = {
            "exploration_complete": 1000,
            "learning_start": 5000,
            "test_complete": 10000
        }
        
        thresholds = {
            "poor": -20,
            "learning": -10,
            "decent": 0,
            "good": 10
        }
        
        tracker = ProgressTracker(
            total_timesteps=10000,
            milestones=milestones,
            performance_thresholds=thresholds,
            update_frequency=100
        )
        
        print("✓ Progress tracker created")
        
        # Simulate training progress
        print("\nSimulating training progress...")
        
        episode_rewards = [-20, -18, -15, -12, -10, -8, -5, -2, 0, 3, 5, 8, 10]
        
        for i, reward in enumerate(episode_rewards):
            step = (i + 1) * 800
            episode = i + 1
            
            tracker.update(
                step=step,
                episode=episode,
                episode_reward=reward,
                training_loss=0.5 - i * 0.03,
                q_value=i * 0.8,
                epsilon=1.0 - i * 0.07
            )
            
            if i % 3 == 0:  # Print progress every few updates
                tracker.print_progress(detailed=True)
                time.sleep(0.1)  # Brief pause for demonstration
        
        # Test milestone summary
        tracker.print_milestone_summary()
        
        # Test alert system
        print("\nTesting alert system...")
        alerts = ["memory_warning", "training_stuck", "performance_improvement"]
        for alert in alerts:
            should_alert = tracker.should_alert(alert)
            print(f"  {alert}: {'🚨 YES' if should_alert else '✓ No'}")
        
        print("✅ Progress tracker test completed successfully!")
        return True
        
    except Exception as e:
        print(f"❌ Progress tracker test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    print("📊 Progress Tracker Implementation Test")
    print("=" * 60)
    
    success = test_progress_tracker()
    
    if success:
        print("\n🎉 Progress Tracker implementation completed successfully!")
    else:
        print("\n❌ Progress Tracker implementation has issues.")