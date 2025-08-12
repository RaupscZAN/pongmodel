#!/usr/bin/env python3
"""
Main Training Script for Atari Pong DQN
Complete training system with real-time monitoring, checkpointing, and visualization
"""

import os
import sys
import time
import yaml
import argparse
import logging
import signal
import numpy as np
import torch
from pathlib import Path
from datetime import datetime
from typing import Dict, Any

# Import our components - handle both direct execution and module import
try:
    # Try relative imports first (when run as module)
    from .config import Config
    from .environment import create_atari_env
    from .dqn_agent import DQNAgent
    from .checkpoint_manager import CheckpointManager
    from .progress_tracker import ProgressTracker
    from .training_monitor import TrainingMonitor
    from .tensorboard_logger import TensorBoardLogger
    from .utils import setup_logging, PerformanceTracker, monitor_memory_usage
except ImportError:
    # Fall back to absolute imports (when run directly or from parent)
    from config import Config
    from environment import create_atari_env
    from dqn_agent import DQNAgent
    from checkpoint_manager import CheckpointManager
    from progress_tracker import ProgressTracker
    from training_monitor import TrainingMonitor
    from tensorboard_logger import TensorBoardLogger
    from utils import setup_logging, PerformanceTracker, monitor_memory_usage

class PongTrainer:
    """
    Complete training system for Atari Pong DQN
    Integrates all components for unattended training
    """
    
    def __init__(self, config_profile: str = "default", config_file: str = "train_config.yaml"):
        """
        Initialize training system
        
        Args:
            config_profile: Configuration profile to use
            config_file: Path to configuration file
        """
        print(f"🏓 Initializing Atari Pong DQN Trainer")
        print(f"Configuration: {config_profile}")
        print("=" * 60)
        
        # Load configuration
        self.config = self._load_config(config_file, config_profile)
        self.device = Config.get_device()
        
        # Create directories
        Config.create_directories()
        
        # Setup logging
        self.logger = setup_logging(
            Config.LOGS_DIR / "training.log",
            level=getattr(logging, self.config.get('logging', {}).get('level', 'INFO'))
        )
        
        # Training state
        self.current_step = 0
        self.current_episode = 0
        self.episode_rewards = []
        self.best_avg_reward = float('-inf')
        self.training_start_time = None
        self.is_training = False
        
        # Initialize components
        self._initialize_components()
        
        # Setup signal handlers for graceful shutdown
        self._setup_signal_handlers()
        
        self.logger.info(f"Trainer initialized with profile: {config_profile}")
    
    def _load_config(self, config_file: str, profile: str) -> Dict[str, Any]:
        """Load configuration from YAML file"""
        config_path = Path(config_file)
        
        if not config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_file}")
        
        with open(config_path, 'r') as f:
            all_configs = yaml.safe_load(f)
        
        if profile not in all_configs:
            available = list(all_configs.keys())
            raise ValueError(f"Profile '{profile}' not found. Available: {available}")
        
        config = all_configs[profile].copy()
        
        # Merge hardware settings if available
        if 'hardware' in all_configs:
            config.setdefault('hardware', {}).update(all_configs['hardware'])
        
        # Merge visualization settings if available
        if 'visualization' in all_configs:
            config.setdefault('visualization', {}).update(all_configs['visualization'])
        
        # Merge other global settings
        for key in ['paths', 'alerts', 'logging']:
            if key in all_configs:
                config.setdefault(key, {}).update(all_configs[key])
        
        return config
    
    def _initialize_components(self):
        """Initialize all training components"""
        print("🔧 Initializing components...")
        
        # Environment
        self.env = create_atari_env(Config.ENV_NAME, render_mode=Config.RENDER_MODE)
        print(f"✓ Environment: {Config.ENV_NAME}")
        
        # DQN Agent
        self.agent = DQNAgent(
            input_shape=Config.INPUT_SHAPE,
            n_actions=Config.N_ACTIONS,
            learning_rate=Config.LEARNING_RATE,
            batch_size=Config.BATCH_SIZE,
            gamma=Config.GAMMA,
            epsilon_start=Config.EPSILON_START,
            epsilon_end=Config.EPSILON_END,
            epsilon_decay_steps=Config.EPSILON_DECAY_STEPS,
            target_update_freq=Config.TARGET_UPDATE_FREQ,
            memory_size=Config.MEMORY_SIZE,
            min_replay_size=Config.MIN_REPLAY_SIZE,
            device=self.device
        )
        print(f"✓ DQN Agent initialized")
        
        # Checkpoint Manager
        self.checkpoint_manager = CheckpointManager(
            checkpoint_dir=Config.MODELS_DIR / "checkpoints",
            max_checkpoints=5,
            compress_buffer=True
        )
        print(f"✓ Checkpoint Manager")
        
        # Progress Tracker
        self.progress_tracker = ProgressTracker(
            total_timesteps=self.config['total_timesteps'],
            milestones=self.config.get('milestones', {}),
            performance_thresholds=self.config.get('performance_thresholds', {}),
            update_frequency=self.config.get('log_frequency', 1000)
        )
        print(f"✓ Progress Tracker")
        
        # Training Monitor
        viz_config = self.config.get('visualization', {})
        self.training_monitor = TrainingMonitor(
            max_points=viz_config.get('max_points_displayed', 1000),
            update_interval=int(viz_config.get('dashboard_refresh', 1.0) * 1000),
            save_frequency=self.config.get('plot_save_frequency', 10000),
            save_dir=Config.LOGS_DIR / "plots"
        )
        print(f"✓ Training Monitor")
        
        # TensorBoard Logger
        tb_config = self.config.get('visualization', {})
        experiment_name = f"pong_dqn_{self.config['name'].lower().replace(' ', '_')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        self.tb_logger = TensorBoardLogger(
            log_dir=str(Config.TENSORBOARD_DIR),
            experiment_name=experiment_name,
            launch_tensorboard=True,
            port=tb_config.get('tensorboard_port', 6006)
        )
        print(f"✓ TensorBoard Logger")
        
        # Performance Tracker
        self.perf_tracker = PerformanceTracker(window_size=100)
        
        print("✅ All components initialized successfully!")
        
        # Validate configuration
        self._validate_training_configuration()
    
    def _validate_training_configuration(self):
        """Validate training configuration and warn about potential issues"""
        print("\n📊 Training Configuration Validation")
        print("=" * 50)
        
        # Validate epsilon decay schedule
        total_steps = self.config.get('total_timesteps', Config.TOTAL_TIMESTEPS)
        epsilon_decay_ratio = Config.EPSILON_DECAY_STEPS / total_steps
        
        print(f"Epsilon Decay Schedule:")
        print(f"  Start: {Config.EPSILON_START}")
        print(f"  End: {Config.EPSILON_END}") 
        print(f"  Decay Steps: {Config.EPSILON_DECAY_STEPS:,}")
        print(f"  Total Training: {total_steps:,}")
        print(f"  Decay Duration: {epsilon_decay_ratio * 100:.1f}% of training")
        
        if epsilon_decay_ratio < 0.3:
            print("⚠️  WARNING: Epsilon decay may be too fast for effective learning")
            print("   Consider increasing EPSILON_DECAY_STEPS to 30-80% of total training")
        elif epsilon_decay_ratio > 0.8:
            print("⚠️  WARNING: Epsilon decay may be too slow, agent may not exploit learned policy")
        else:
            print("✅ Epsilon decay schedule looks good")
        
        # Validate environment and agent compatibility
        print(f"\nEnvironment & Agent Validation:")
        print(f"  Environment: {Config.ENV_NAME}")
        print(f"  Action Space: {self.env.action_space.n} actions")
        print(f"  Expected Actions: {Config.N_ACTIONS}")
        print(f"  Observation Shape: {self.env.observation_space.shape}")
        print(f"  Expected Shape: {Config.INPUT_SHAPE}")
        
        if self.env.action_space.n != Config.N_ACTIONS:
            print(f"⚠️  WARNING: Action space mismatch!")
            print(f"   Environment has {self.env.action_space.n} actions but agent expects {Config.N_ACTIONS}")
        else:
            print("✅ Action space validation passed")
            
        if self.env.observation_space.shape != Config.INPUT_SHAPE:
            print(f"⚠️  WARNING: Observation shape mismatch!")
            print(f"   Environment shape: {self.env.observation_space.shape}")
            print(f"   Agent expects: {Config.INPUT_SHAPE}")
        else:
            print("✅ Observation shape validation passed")
        
        # Validate training parameters
        print(f"\nTraining Parameters:")
        print(f"  Learning Rate: {Config.LEARNING_RATE}")
        print(f"  Batch Size: {Config.BATCH_SIZE}")
        print(f"  Memory Size: {Config.MEMORY_SIZE:,}")
        print(f"  Min Replay Size: {Config.MIN_REPLAY_SIZE:,}")
        print(f"  Target Update Freq: {Config.TARGET_UPDATE_FREQ:,}")
        
        if Config.MIN_REPLAY_SIZE < Config.BATCH_SIZE * 10:
            print("⚠️  WARNING: MIN_REPLAY_SIZE may be too small for stable training")
        else:
            print("✅ Replay buffer settings look good")
        
        print("=" * 50)
        print("Configuration validation complete!\n")
    
    def _setup_signal_handlers(self):
        """Setup signal handlers for graceful shutdown"""
        def signal_handler(signum, frame):
            print(f"\n🛑 Received signal {signum}. Shutting down gracefully...")
            self.is_training = False
        
        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)
    
    def train(self, resume_from_checkpoint: str = None) -> Dict[str, Any]:
        """
        Main training loop
        
        Args:
            resume_from_checkpoint: Path to checkpoint to resume from
        
        Returns:
            Training results dictionary
        """
        print(f"\n🚀 Starting DQN Training")
        print(f"Target timesteps: {self.config['total_timesteps']:,}")
        print("=" * 60)
        
        # Resume from checkpoint if provided
        if resume_from_checkpoint:
            self._resume_from_checkpoint(resume_from_checkpoint)
        
        # Log hyperparameters
        self._log_hyperparameters()
        
        # Start monitoring
        self.training_monitor.start_live_monitoring()
        
        # Training state
        self.is_training = True
        self.training_start_time = time.time()
        
        # Main training loop
        try:
            results = self._training_loop()
            
            print("\n🎉 Training completed successfully!")
            return results
            
        except KeyboardInterrupt:
            print("\n⏹️  Training interrupted by user")
            return self._get_training_results()
            
        except Exception as e:
            print(f"\n❌ Training failed with error: {e}")
            self.logger.error(f"Training failed: {e}", exc_info=True)
            raise
            
        finally:
            self._cleanup()
    
    def _resume_from_checkpoint(self, checkpoint_path: str):
        """Resume training from checkpoint"""
        print(f"📂 Resuming from checkpoint: {checkpoint_path}")
        
        checkpoint_data = self.checkpoint_manager.load_checkpoint(checkpoint_path)
        metadata = self.checkpoint_manager.restore_training_state(self.agent, checkpoint_data)
        
        # Restore training state
        self.current_step = metadata['step']
        self.current_episode = metadata.get('episode', 0)
        
        if 'training' in checkpoint_data:
            self.episode_rewards = checkpoint_data['training'].get('episode_rewards', [])
            if self.episode_rewards:
                self.best_avg_reward = max(
                    np.mean(self.episode_rewards[-100:]),
                    self.best_avg_reward
                )
        
        print(f"✅ Resumed from step {self.current_step:,}, episode {self.current_episode}")
    
    def _log_hyperparameters(self):
        """Log hyperparameters to TensorBoard"""
        hparams = {
            'learning_rate': Config.LEARNING_RATE,
            'batch_size': Config.BATCH_SIZE,
            'gamma': Config.GAMMA,
            'epsilon_start': Config.EPSILON_START,
            'epsilon_end': Config.EPSILON_END,
            'epsilon_decay_steps': Config.EPSILON_DECAY_STEPS,
            'memory_size': Config.MEMORY_SIZE,
            'target_update_freq': Config.TARGET_UPDATE_FREQ,
            'total_timesteps': self.config['total_timesteps']
        }
        
        self.tb_logger.log_hyperparameters(hparams)
    
    def _training_loop(self) -> Dict[str, Any]:
        """Main training loop implementation"""
        # Initialize environment
        obs, info = self.env.reset()
        episode_reward = 0
        episode_length = 0
        episode_start_time = time.time()
        
        # Training statistics
        training_stats = {
            'total_losses': [],
            'total_q_values': [],
            'episodes_completed': 0,
            'total_training_steps': 0
        }
        
        while self.is_training and self.current_step < self.config['total_timesteps']:
            
            # Select action
            action = self.agent.select_action(obs, training=True)
            
            # Environment step
            next_obs, reward, done, truncated, info = self.env.step(action)
            
            # Store transition
            self.agent.store_transition(obs, action, reward, next_obs, done or truncated)
            
            # Update state
            obs = next_obs
            episode_reward += reward
            episode_length += 1
            self.current_step += 1
            
            # Training step (after exploration phase and every N steps)
            if (self.current_step >= self.config.get('exploration_steps', 10000) and 
                self.agent.can_train() and 
                self.current_step % self.config.get('train_frequency', 4) == 0):
                
                train_stats = self.agent.train_step()
                
                if train_stats:
                    training_stats['total_losses'].append(train_stats['loss'])
                    training_stats['total_q_values'].append(train_stats['q_value_mean'])
                    training_stats['total_training_steps'] += 1
                    
                    # Log to TensorBoard
                    self.tb_logger.log_training_step(
                        step=self.current_step,
                        training_loss=train_stats['loss'],
                        q_values=torch.tensor([train_stats['q_value_mean']]),
                        epsilon=train_stats['epsilon']
                    )
                    
                    # Update training monitor
                    self.training_monitor.add_data(
                        step=self.current_step,
                        epsilon=train_stats['epsilon'],
                        training_loss=train_stats['loss'],
                        q_value=train_stats['q_value_mean']
                    )
            
            # Episode completion
            if done or truncated:
                episode_time = time.time() - episode_start_time
                self.current_episode += 1
                
                # Record episode
                self.episode_rewards.append(episode_reward)
                self.perf_tracker.add_episode(episode_reward, episode_length)
                training_stats['episodes_completed'] += 1
                
                # Determine if episode was won (Pong specific)
                won = episode_reward > 0
                
                # Log episode
                self.tb_logger.log_episode(
                    episode=self.current_episode,
                    episode_reward=episode_reward,
                    episode_length=episode_length,
                    step=self.current_step,
                    won=won
                )
                
                # Update progress tracker
                latest_loss = training_stats['total_losses'][-1] if training_stats['total_losses'] else None
                latest_q_value = training_stats['total_q_values'][-1] if training_stats['total_q_values'] else None
                
                self.progress_tracker.update(
                    step=self.current_step,
                    episode=self.current_episode,
                    episode_reward=episode_reward,
                    training_loss=latest_loss,
                    q_value=latest_q_value,
                    epsilon=self.agent.epsilon
                )
                
                # Update training monitor
                self.training_monitor.add_data(
                    step=self.current_step,
                    episode=self.current_episode,
                    episode_reward=episode_reward
                )
                
                # Check for new best performance
                if len(self.episode_rewards) >= 100:
                    current_avg = np.mean(self.episode_rewards[-100:])
                    if current_avg > self.best_avg_reward:
                        self.best_avg_reward = current_avg
                        
                        # Save best model
                        best_model_path = Config.MODELS_DIR / "best_model.pth"
                        self.agent.save_model(best_model_path)
                        
                        print(f"🏆 New best model! Avg reward: {current_avg:.2f}")
                
                # Periodic logging and saving
                self._periodic_tasks()
                
                # Reset for next episode
                obs, info = self.env.reset()
                episode_reward = 0
                episode_length = 0
                episode_start_time = time.time()
                
                # Print progress periodically
                if self.current_episode % 100 == 0:
                    self.progress_tracker.print_progress(detailed=True)
        
        return self._get_training_results()
    
    def _periodic_tasks(self):
        """Handle periodic tasks during training"""
        # Save checkpoints
        if self.current_step % self.config.get('checkpoint_frequency', 25000) == 0:
            self._save_checkpoint()
        
        # Save model
        if self.current_step % self.config.get('save_frequency', 50000) == 0:
            model_path = Config.MODELS_DIR / f"model_step_{self.current_step}.pth"
            self.agent.save_model(model_path)
        
        # Evaluate agent
        if self.current_step % self.config.get('eval_frequency', 50000) == 0:
            self._evaluate_agent()
        
        # Log system metrics
        if self.current_step % self.config.get('memory_check_frequency', 10000) == 0:
            self.tb_logger.log_system_metrics(self.current_step)
            self._check_system_resources()
        
        # Update milestones in training monitor
        for milestone_name, milestone_step in self.config.get('milestones', {}).items():
            if self.current_step >= milestone_step:
                self.training_monitor.add_milestone(milestone_step, milestone_name)
    
    def _save_checkpoint(self):
        """Save training checkpoint"""
        training_stats = self.perf_tracker.get_stats()
        
        is_best = (len(self.episode_rewards) >= 100 and 
                  np.mean(self.episode_rewards[-100:]) >= self.best_avg_reward)
        
        self.checkpoint_manager.save_checkpoint(
            agent=self.agent,
            step=self.current_step,
            episode=self.current_episode,
            training_stats=training_stats,
            episode_rewards=self.episode_rewards,
            is_best=is_best
        )
    
    def _evaluate_agent(self):
        """Evaluate agent performance"""
        print(f"\n🎯 Evaluating agent at step {self.current_step:,}...")
        
        eval_env = create_atari_env(Config.ENV_NAME, render_mode=None)
        eval_rewards = []
        eval_lengths = []
        
        num_eval_episodes = self.config.get('eval_episodes', 10)
        
        for episode in range(num_eval_episodes):
            obs, _ = eval_env.reset()
            episode_reward = 0
            episode_length = 0
            done = False
            truncated = False
            
            while not (done or truncated):
                action = self.agent.select_action(obs, training=False)
                obs, reward, done, truncated, _ = eval_env.step(action)
                episode_reward += reward
                episode_length += 1
            
            eval_rewards.append(episode_reward)
            eval_lengths.append(episode_length)
        
        eval_env.close()
        
        # Log evaluation results
        avg_reward = np.mean(eval_rewards)
        std_reward = np.std(eval_rewards)
        
        self.tb_logger.log_scalars(
            "Evaluation",
            {
                "AvgReward": avg_reward,
                "StdReward": std_reward,
                "MinReward": np.min(eval_rewards),
                "MaxReward": np.max(eval_rewards),
                "AvgLength": np.mean(eval_lengths)
            },
            self.current_step
        )
        
        print(f"✅ Evaluation complete: {avg_reward:.2f} ± {std_reward:.2f}")
    
    def _check_system_resources(self):
        """Check system resources and warn if needed"""
        memory_stats = monitor_memory_usage()
        
        if memory_stats['rss_mb'] > 12000:  # > 12GB
            print(f"⚠️  High memory usage: {memory_stats['rss_mb']:.0f} MB")
            self.logger.warning(f"High memory usage: {memory_stats}")
        
        if memory_stats['available_gb'] < 2:  # < 2GB available
            print(f"⚠️  Low available memory: {memory_stats['available_gb']:.1f} GB")
    
    def _get_training_results(self) -> Dict[str, Any]:
        """Get comprehensive training results"""
        total_time = time.time() - (self.training_start_time or time.time())
        
        results = {
            'total_timesteps': self.current_step,
            'total_episodes': self.current_episode,
            'total_time_seconds': total_time,
            'final_epsilon': self.agent.epsilon,
            'total_training_steps': self.agent.training_step,
            'best_avg_reward': self.best_avg_reward,
            'final_buffer_size': len(self.agent.memory)
        }
        
        if self.episode_rewards:
            recent_rewards = self.episode_rewards[-100:]
            results.update({
                'final_avg_reward_100': np.mean(recent_rewards),
                'final_std_reward_100': np.std(recent_rewards),
                'total_episodes': len(self.episode_rewards),
                'best_episode_reward': np.max(self.episode_rewards)
            })
        
        return results
    
    def _cleanup(self):
        """Cleanup resources"""
        print("\n🧹 Cleaning up resources...")
        
        # Save final model
        if self.is_training:  # Only if training completed normally
            final_model_path = Config.MODELS_DIR / "final_model.pth"
            self.agent.save_model(final_model_path)
            print(f"✓ Final model saved: {final_model_path}")
        
        # Save final checkpoint
        self._save_checkpoint()
        
        # Save final plots
        self.training_monitor.save_plots("final_training_dashboard.png")
        
        # Close components
        self.training_monitor.close()
        self.tb_logger.close()
        self.env.close()
        
        # Print final statistics
        self.progress_tracker.print_progress(detailed=True)
        self.progress_tracker.print_milestone_summary()
        self.checkpoint_manager.print_checkpoint_summary()
        
        print("✅ Cleanup completed")


def main():
    """Main training entry point"""
    parser = argparse.ArgumentParser(description="Train DQN agent on Atari Pong")
    parser.add_argument("--config", default="default", 
                       help="Configuration profile to use")
    parser.add_argument("--config-file", default="train_config.yaml",
                       help="Configuration file path")
    parser.add_argument("--resume", type=str, default=None,
                       help="Resume from checkpoint")
    parser.add_argument("--device", choices=["cpu", "cuda"], default=None,
                       help="Device to use for training")
    
    args = parser.parse_args()
    
    # Set device if specified
    if args.device:
        os.environ["CUDA_VISIBLE_DEVICES"] = "0" if args.device == "cuda" else ""
    
    try:
        # Create trainer
        trainer = PongTrainer(
            config_profile=args.config,
            config_file=args.config_file
        )
        
        # Start training
        results = trainer.train(resume_from_checkpoint=args.resume)
        
        # Print final results
        print(f"\n{'='*60}")
        print(f"🏁 TRAINING COMPLETED")
        print(f"{'='*60}")
        print(f"Timesteps: {results['total_timesteps']:,}")
        print(f"Episodes: {results['total_episodes']:,}")
        print(f"Training time: {results['total_time_seconds']/3600:.2f} hours")
        print(f"Best avg reward: {results['best_avg_reward']:.2f}")
        if 'final_avg_reward_100' in results:
            print(f"Final avg reward (100): {results['final_avg_reward_100']:.2f}")
        print(f"{'='*60}")
        
        return 0
        
    except Exception as e:
        print(f"\n❌ Training failed: {e}")
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)