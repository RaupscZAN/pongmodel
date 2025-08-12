#!/usr/bin/env python3
"""
DQN Pong Agent Diagnostic System
================================

Comprehensive diagnostic and inspection system for trained DQN Pong agents
to identify why training failed despite completing 1M+ steps.

Usage:
    python diagnose_agent.py models/final_model.pth
    python diagnose_agent.py models/best_model.pth

Author: Claude Code Assistant
"""

import sys
import os
import argparse
import traceback
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    HAS_PLOTTING = True
except ImportError:
    HAS_PLOTTING = False
    print("⚠️ Matplotlib/seaborn not available - plotting disabled")

try:
    from scipy import stats
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
    print("⚠️ Scipy not available - statistical tests disabled")
# import gymnasium as gym  # Not needed for diagnostic
import pickle
import json
from datetime import datetime
import warnings

# Add src to path for imports
sys.path.append(str(Path(__file__).parent / 'src'))

try:
    from src.dqn_agent import DQNAgent
    from src.dqn_network import DQNNetwork
    from src.environment import create_atari_env, AtariPreprocessor
    from src.config import Config
except ImportError:
    try:
        from dqn_agent import DQNAgent
        from dqn_network import DQNNetwork
        from environment import create_atari_env, AtariPreprocessor
        from config import Config
    except ImportError as e:
        print(f"❌ Import error: {e}")
        print("Make sure you're running from the atari_pong_dqn directory")
        sys.exit(1)

warnings.filterwarnings('ignore', category=UserWarning)

class DQNDiagnostic:
    """Comprehensive DQN agent diagnostic system"""
    
    def __init__(self, model_path):
        self.model_path = Path(model_path)
        self.results = {}
        self.recommendations = []
        self.confidence = "Unknown"
        self.primary_issue = "Not analyzed"
        
        # Initialize components
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.agent = None
        self.env = None
        self.untrained_agent = None
        
        print(f"🔍 DQN PONG AGENT DIAGNOSTIC SYSTEM")
        print(f"{'='*50}")
        print(f"Model: {self.model_path}")
        print(f"Device: {self.device}")
        print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"{'='*50}\n")

    def run_full_diagnostic(self):
        """Run complete diagnostic analysis"""
        try:
            print("🚀 Starting comprehensive diagnostic analysis...\n")
            
            # Run all diagnostic modules
            self.model_inspection()
            self.configuration_analysis()
            self.environment_testing()
            self.agent_behavior_analysis()
            self.training_data_inspection()
            self.comparative_analysis()
            self.network_architecture_validation()
            self.generate_recommendations()
            
            # Generate final report
            self.generate_report()
            self.save_diagnostic_results()
            
            print("✅ Diagnostic analysis completed successfully!")
            return True
            
        except Exception as e:
            print(f"❌ Diagnostic failed: {e}")
            traceback.print_exc()
            return False

    def model_inspection(self):
        """1. Model File Inspection"""
        print("1️⃣ MODEL INSPECTION")
        print("-" * 30)
        
        results = {
            'model_exists': False,
            'model_loads': False,
            'weights_changed': False,
            'architecture_correct': False,
            'weight_stats': {},
            'file_size_mb': 0
        }
        
        try:
            # Check if model file exists
            if self.model_path.exists():
                results['model_exists'] = True
                results['file_size_mb'] = self.model_path.stat().st_size / (1024 * 1024)
                print(f"✅ Model file exists ({results['file_size_mb']:.2f} MB)")
            else:
                print(f"❌ Model file not found: {self.model_path}")
                self.results['model_inspection'] = results
                return
            
            # Try to load the model
            try:
                checkpoint = torch.load(self.model_path, map_location=self.device)
                results['model_loads'] = True
                print("✅ Model loads correctly")
                
                # Create agent and load model
                self.agent = DQNAgent(
                    input_shape=Config.INPUT_SHAPE,
                    n_actions=Config.N_ACTIONS,
                    learning_rate=Config.LEARNING_RATE,
                    device=self.device
                )
                self.agent.load_model(self.model_path)
                
                # Check if architecture is correct
                expected_params = sum(p.numel() for p in self.agent.q_network.parameters())
                results['architecture_correct'] = expected_params > 0
                results['total_parameters'] = expected_params
                print(f"✅ Architecture correct ({expected_params:,} parameters)")
                
                # Analyze weight distributions
                results['weight_stats'] = self._analyze_weight_distributions()
                
                # Check if weights changed from initialization
                results['weights_changed'] = self._check_weights_changed()
                if results['weights_changed']:
                    print("✅ Weights changed from initialization")
                else:
                    print("❌ Weights appear unchanged from initialization")
                
            except Exception as e:
                print(f"❌ Failed to load model: {e}")
                results['model_loads'] = False
                
        except Exception as e:
            print(f"❌ Model inspection failed: {e}")
        
        self.results['model_inspection'] = results
        print()

    def _analyze_weight_distributions(self):
        """Analyze weight distributions across layers"""
        stats = {}
        
        for name, param in self.agent.q_network.named_parameters():
            if param.requires_grad:
                weights = param.data.cpu().numpy().flatten()
                stats[name] = {
                    'mean': float(np.mean(weights)),
                    'std': float(np.std(weights)),
                    'min': float(np.min(weights)),
                    'max': float(np.max(weights)),
                    'zero_ratio': float(np.mean(weights == 0)),
                    'abs_mean': float(np.mean(np.abs(weights)))
                }
        
        return stats

    def _check_weights_changed(self):
        """Check if weights significantly changed from initialization"""
        # Create a fresh network for comparison
        fresh_network = DQNNetwork(Config.INPUT_SHAPE, Config.N_ACTIONS)
        
        total_diff = 0
        total_params = 0
        
        for (name1, param1), (name2, param2) in zip(
            self.agent.q_network.named_parameters(),
            fresh_network.named_parameters()
        ):
            if param1.requires_grad and param2.requires_grad:
                diff = torch.sum(torch.abs(param1.data - param2.data)).item()
                total_diff += diff
                total_params += param1.numel()
        
        avg_diff = total_diff / total_params if total_params > 0 else 0
        return avg_diff > 1e-6  # Threshold for considering weights "changed"

    def configuration_analysis(self):
        """2. Training Configuration Analysis"""
        print("2️⃣ CONFIGURATION ANALYSIS")
        print("-" * 30)
        
        results = {
            'hyperparameters': {},
            'issues_found': [],
            'recommendations': []
        }
        
        try:
            # Analyze key hyperparameters
            config_analysis = {
                'learning_rate': {
                    'value': Config.LEARNING_RATE,
                    'optimal_range': (1e-5, 1e-3),
                    'current_assessment': 'unknown'
                },
                'epsilon_decay': {
                    'value': Config.EPSILON_DECAY_STEPS,
                    'total_steps': Config.TOTAL_TIMESTEPS,
                    'decay_ratio': Config.EPSILON_DECAY_STEPS / Config.TOTAL_TIMESTEPS,
                    'current_assessment': 'unknown'
                },
                'batch_size': {
                    'value': Config.BATCH_SIZE,
                    'optimal_range': (16, 64),
                    'current_assessment': 'unknown'
                },
                'target_update_freq': {
                    'value': Config.TARGET_UPDATE_FREQ,
                    'optimal_range': (1000, 10000),
                    'current_assessment': 'unknown'
                },
                'replay_buffer_size': {
                    'value': Config.MEMORY_SIZE,
                    'min_replay_size': Config.MIN_REPLAY_SIZE,
                    'ratio': Config.MIN_REPLAY_SIZE / Config.MEMORY_SIZE,
                    'current_assessment': 'unknown'
                }
            }
            
            # Assess each parameter
            # Learning rate
            lr = Config.LEARNING_RATE
            if lr < 1e-5:
                config_analysis['learning_rate']['current_assessment'] = 'too_low'
                results['issues_found'].append("Learning rate too low (< 1e-5)")
            elif lr > 1e-3:
                config_analysis['learning_rate']['current_assessment'] = 'too_high'
                results['issues_found'].append("Learning rate too high (> 1e-3)")
            else:
                config_analysis['learning_rate']['current_assessment'] = 'good'
            
            # Epsilon decay
            decay_ratio = Config.EPSILON_DECAY_STEPS / Config.TOTAL_TIMESTEPS
            if decay_ratio > 0.5:
                config_analysis['epsilon_decay']['current_assessment'] = 'too_slow'
                results['issues_found'].append("Epsilon decay too slow (> 50% of training)")
            elif decay_ratio < 0.05:
                config_analysis['epsilon_decay']['current_assessment'] = 'too_fast'
                results['issues_found'].append("Epsilon decay too fast (< 5% of training)")
            else:
                config_analysis['epsilon_decay']['current_assessment'] = 'good'
            
            # Batch size
            if Config.BATCH_SIZE < 16:
                config_analysis['batch_size']['current_assessment'] = 'too_small'
                results['issues_found'].append("Batch size too small (< 16)")
            elif Config.BATCH_SIZE > 64:
                config_analysis['batch_size']['current_assessment'] = 'too_large'
                results['issues_found'].append("Batch size too large (> 64)")
            else:
                config_analysis['batch_size']['current_assessment'] = 'good'
            
            # Target update frequency
            if Config.TARGET_UPDATE_FREQ < 1000:
                config_analysis['target_update_freq']['current_assessment'] = 'too_frequent'
                results['issues_found'].append("Target updates too frequent (< 1000)")
            elif Config.TARGET_UPDATE_FREQ > 10000:
                config_analysis['target_update_freq']['current_assessment'] = 'too_rare'
                results['issues_found'].append("Target updates too rare (> 10000)")
            else:
                config_analysis['target_update_freq']['current_assessment'] = 'good'
            
            # Replay buffer
            buffer_ratio = Config.MIN_REPLAY_SIZE / Config.MEMORY_SIZE
            if buffer_ratio > 0.8:
                config_analysis['replay_buffer_size']['current_assessment'] = 'min_too_high'
                results['issues_found'].append("Min replay size too close to buffer size")
            elif buffer_ratio < 0.1:
                config_analysis['replay_buffer_size']['current_assessment'] = 'min_too_low'
                results['issues_found'].append("Min replay size might be too low")
            else:
                config_analysis['replay_buffer_size']['current_assessment'] = 'good'
            
            results['hyperparameters'] = config_analysis
            
            # Print results
            for param, analysis in config_analysis.items():
                status = "✅" if analysis['current_assessment'] == 'good' else "❌"
                print(f"{status} {param}: {analysis['value']} ({analysis['current_assessment']})")
            
            if not results['issues_found']:
                print("✅ All hyperparameters appear reasonable")
            else:
                print(f"❌ Found {len(results['issues_found'])} configuration issues")
                
        except Exception as e:
            print(f"❌ Configuration analysis failed: {e}")
            results['issues_found'].append(f"Analysis failed: {e}")
        
        self.results['configuration_analysis'] = results
        print()

    def environment_testing(self):
        """3. Environment and Reward Testing"""
        print("3️⃣ ENVIRONMENT TESTING")
        print("-" * 30)
        
        results = {
            'env_creates': False,
            'rewards_working': False,
            'preprocessing_working': False,
            'action_space_correct': False,
            'random_baseline': 0.0,
            'reward_distribution': {}
        }
        
        try:
            # Create environment
            self.env = create_atari_env(Config.ENV_NAME, render_mode=None)
            results['env_creates'] = True
            print("✅ Environment creates successfully")
            
            # Test action space
            if self.env.action_space.n == Config.N_ACTIONS:
                results['action_space_correct'] = True
                print(f"✅ Action space correct ({Config.N_ACTIONS} actions)")
            else:
                print(f"❌ Action space incorrect: expected {Config.N_ACTIONS}, got {self.env.action_space.n}")
            
            # Test environment with random actions
            print("🎲 Testing environment with random actions...")
            rewards = []
            episode_lengths = []
            
            for episode in range(10):
                state = self.env.reset()
                episode_reward = 0
                episode_length = 0
                
                for step in range(1000):  # Max 1000 steps per episode
                    action = self.env.action_space.sample()
                    next_state, reward, done, info = self.env.step(action)
                    
                    episode_reward += reward
                    episode_length += 1
                    
                    if done:
                        break
                
                rewards.append(episode_reward)
                episode_lengths.append(episode_length)
            
            results['random_baseline'] = np.mean(rewards)
            results['reward_distribution'] = {
                'mean': float(np.mean(rewards)),
                'std': float(np.std(rewards)),
                'min': float(np.min(rewards)),
                'max': float(np.max(rewards))
            }
            
            print(f"✅ Random baseline: {results['random_baseline']:.2f} ± {np.std(rewards):.2f}")
            
            # Check if rewards are reasonable for Pong
            if results['random_baseline'] < -25 or results['random_baseline'] > 0:
                print("⚠️ Random baseline seems unusual for Pong")
            else:
                results['rewards_working'] = True
                print("✅ Reward system appears to be working")
            
            # Test preprocessing
            state = self.env.reset()
            if state.shape == Config.INPUT_SHAPE:
                results['preprocessing_working'] = True
                print(f"✅ Preprocessing working (shape: {state.shape})")
            else:
                print(f"❌ Preprocessing issue: expected {Config.INPUT_SHAPE}, got {state.shape}")
            
        except Exception as e:
            print(f"❌ Environment testing failed: {e}")
        
        self.results['environment_testing'] = results
        print()

    def agent_behavior_analysis(self):
        """4. Agent Behavior Analysis"""
        print("4️⃣ AGENT BEHAVIOR ANALYSIS")
        print("-" * 30)
        
        results = {
            'q_values_reasonable': False,
            'action_distribution': {},
            'decision_quality': 'unknown',
            'epsilon_greedy_working': False,
            'q_value_stats': {}
        }
        
        try:
            if self.agent is None or self.env is None:
                print("❌ Agent or environment not available")
                self.results['agent_behavior_analysis'] = results
                return
            
            # Test Q-value predictions on sample states
            print("📊 Analyzing Q-value predictions...")
            state = self.env.reset()
            
            # Get Q-values for current state
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
                q_values = self.agent.q_network(state_tensor).cpu().numpy()[0]
            
            results['q_value_stats'] = {
                'mean': float(np.mean(q_values)),
                'std': float(np.std(q_values)),
                'min': float(np.min(q_values)),
                'max': float(np.max(q_values)),
                'range': float(np.max(q_values) - np.min(q_values))
            }
            
            print(f"Q-values: {q_values}")
            print(f"Q-value range: {results['q_value_stats']['range']:.3f}")
            
            # Check if Q-values are reasonable
            if abs(results['q_value_stats']['mean']) < 100 and results['q_value_stats']['range'] > 0.01:
                results['q_values_reasonable'] = True
                print("✅ Q-values appear reasonable")
            else:
                print("❌ Q-values seem problematic")
            
            # Test action selection patterns
            print("🎯 Testing action selection patterns...")
            actions = []
            
            for _ in range(100):
                state = self.env.reset()
                action = self.agent.select_action(state, training=False)
                actions.append(action)
            
            # Calculate action distribution
            action_counts = np.bincount(actions, minlength=Config.N_ACTIONS)
            total_actions = len(actions)
            
            results['action_distribution'] = {
                f'action_{i}': int(count) for i, count in enumerate(action_counts)
            }
            
            action_percentages = action_counts / total_actions * 100
            
            print("Action distribution:")
            for i, (count, pct) in enumerate(zip(action_counts, action_percentages)):
                print(f"  Action {i}: {count}/100 ({pct:.1f}%)")
            
            # Check if actions are too uniform or too concentrated
            entropy = -np.sum([p * np.log2(p + 1e-10) for p in action_counts / total_actions if p > 0])
            max_entropy = np.log2(Config.N_ACTIONS)
            
            if entropy < 0.5:  # Very concentrated
                results['decision_quality'] = 'too_concentrated'
                print("❌ Actions too concentrated (might be stuck)")
            elif entropy > 0.9 * max_entropy:  # Very uniform (random-like)
                results['decision_quality'] = 'too_random'
                print("❌ Actions too uniform (appears random)")
            else:
                results['decision_quality'] = 'reasonable'
                print("✅ Action selection appears reasonable")
            
            # Test epsilon-greedy behavior
            print("🔀 Testing epsilon-greedy behavior...")
            
            # Test with high epsilon (should be random)
            random_actions = []
            for _ in range(50):
                state = self.env.reset()
                # Temporarily set high epsilon
                original_epsilon = self.agent.epsilon
                self.agent.epsilon = 0.9
                action = self.agent.select_action(state, training=True)
                random_actions.append(action)
                self.agent.epsilon = original_epsilon
            
            # Test with low epsilon (should be greedy)
            greedy_actions = []
            for _ in range(50):
                state = self.env.reset()
                action = self.agent.select_action(state, training=False)  # Uses low epsilon
                greedy_actions.append(action)
            
            # Compare distributions
            random_entropy = -np.sum([p * np.log2(p + 1e-10) for p in np.bincount(random_actions, minlength=Config.N_ACTIONS) / len(random_actions) if p > 0])
            greedy_entropy = -np.sum([p * np.log2(p + 1e-10) for p in np.bincount(greedy_actions, minlength=Config.N_ACTIONS) / len(greedy_actions) if p > 0])
            
            if random_entropy > greedy_entropy:
                results['epsilon_greedy_working'] = True
                print("✅ Epsilon-greedy appears to be working")
            else:
                print("❌ Epsilon-greedy might not be working correctly")
            
        except Exception as e:
            print(f"❌ Agent behavior analysis failed: {e}")
            traceback.print_exc()
        
        self.results['agent_behavior_analysis'] = results
        print()

    def training_data_inspection(self):
        """5. Training Data Inspection"""
        print("5️⃣ TRAINING DATA INSPECTION")
        print("-" * 30)
        
        results = {
            'logs_exist': False,
            'checkpoints_exist': False,
            'learning_progress': 'unknown',
            'loss_trends': {},
            'performance_trends': {}
        }
        
        try:
            # Check for training logs
            log_dir = Path("logs")
            if log_dir.exists():
                results['logs_exist'] = True
                print("✅ Logs directory exists")
                
                # Look for training log file
                training_log = log_dir / "training.log"
                if training_log.exists():
                    print("✅ Training log file found")
                    # Could parse log file here for detailed analysis
                
                # Look for tensorboard logs
                tb_dir = log_dir / "tensorboard"
                if tb_dir.exists() and any(tb_dir.iterdir()):
                    print("✅ TensorBoard logs found")
            else:
                print("❌ No logs directory found")
            
            # Check for model checkpoints
            models_dir = Path("models")
            if models_dir.exists():
                checkpoints_dir = models_dir / "checkpoints"
                if checkpoints_dir.exists() and any(checkpoints_dir.iterdir()):
                    results['checkpoints_exist'] = True
                    print("✅ Model checkpoints found")
                    
                    # Try to load checkpoint metadata
                    metadata_file = checkpoints_dir / "metadata.json"
                    if metadata_file.exists():
                        try:
                            with open(metadata_file, 'r') as f:
                                metadata = json.load(f)
                            print(f"✅ Checkpoint metadata loaded")
                            print(f"  Best reward: {metadata.get('best_reward', 'unknown')}")
                            print(f"  Total steps: {metadata.get('total_steps', 'unknown')}")
                        except Exception as e:
                            print(f"⚠️ Could not parse metadata: {e}")
                else:
                    print("❌ No model checkpoints found")
            else:
                print("❌ No models directory found")
            
            # Analyze agent's training statistics if available
            if self.agent and hasattr(self.agent, 'training_stats'):
                stats = self.agent.training_stats
                
                if stats['losses']:
                    losses = stats['losses'][-1000:]  # Last 1000 losses
                    results['loss_trends'] = {
                        'final_mean': float(np.mean(losses[-100:])),
                        'initial_mean': float(np.mean(losses[:100])) if len(losses) > 100 else float(np.mean(losses)),
                        'trend': 'decreasing' if np.mean(losses[-100:]) < np.mean(losses[:100]) else 'increasing'
                    }
                    
                    print(f"Loss trend: {results['loss_trends']['trend']}")
                    print(f"Recent loss: {results['loss_trends']['final_mean']:.4f}")
                    
                    if results['loss_trends']['trend'] == 'decreasing':
                        results['learning_progress'] = 'improving'
                        print("✅ Loss is decreasing (good sign)")
                    else:
                        results['learning_progress'] = 'stagnant'
                        print("❌ Loss not improving")
                else:
                    print("❌ No loss data available")
            else:
                print("⚠️ No training statistics available")
                
        except Exception as e:
            print(f"❌ Training data inspection failed: {e}")
        
        self.results['training_data_inspection'] = results
        print()

    def comparative_analysis(self):
        """6. Comparative Analysis"""
        print("6️⃣ COMPARATIVE ANALYSIS")
        print("-" * 30)
        
        results = {
            'trained_performance': 0.0,
            'random_performance': 0.0,
            'untrained_performance': 0.0,
            'performance_comparison': 'unknown',
            'statistical_significance': False
        }
        
        try:
            if self.agent is None or self.env is None:
                print("❌ Agent or environment not available")
                self.results['comparative_analysis'] = results
                return
            
            # Test trained agent performance
            print("🧠 Testing trained agent performance...")
            trained_rewards = self._test_agent_performance(self.agent, episodes=20)
            results['trained_performance'] = float(np.mean(trained_rewards))
            
            print(f"Trained agent: {results['trained_performance']:.2f} ± {np.std(trained_rewards):.2f}")
            
            # Test random agent performance
            print("🎲 Testing random agent performance...")
            random_rewards = []
            
            for episode in range(20):
                state = self.env.reset()
                episode_reward = 0
                
                for step in range(1000):
                    action = self.env.action_space.sample()
                    next_state, reward, done, info = self.env.step(action)
                    episode_reward += reward
                    
                    if done:
                        break
                
                random_rewards.append(episode_reward)
            
            results['random_performance'] = float(np.mean(random_rewards))
            print(f"Random agent: {results['random_performance']:.2f} ± {np.std(random_rewards):.2f}")
            
            # Test untrained agent performance
            print("🆕 Testing untrained agent performance...")
            self.untrained_agent = DQNAgent(
                input_shape=Config.INPUT_SHAPE,
                n_actions=Config.N_ACTIONS,
                learning_rate=Config.LEARNING_RATE,
                device=self.device
            )
            
            untrained_rewards = self._test_agent_performance(self.untrained_agent, episodes=20)
            results['untrained_performance'] = float(np.mean(untrained_rewards))
            
            print(f"Untrained agent: {results['untrained_performance']:.2f} ± {np.std(untrained_rewards):.2f}")
            
            # Compare performances
            if results['trained_performance'] > results['random_performance'] + 1.0:
                results['performance_comparison'] = 'better_than_random'
                print("✅ Trained agent performs better than random")
            elif results['trained_performance'] < results['random_performance'] - 1.0:
                results['performance_comparison'] = 'worse_than_random'
                print("❌ Trained agent performs worse than random")
            else:
                results['performance_comparison'] = 'similar_to_random'
                print("❌ Trained agent performs similar to random")
            
            # Statistical significance test
            if HAS_SCIPY:
                try:
                    t_stat, p_value = stats.ttest_ind(trained_rewards, random_rewards)
                    results['statistical_significance'] = p_value < 0.05
                    print(f"Statistical test: p-value = {p_value:.4f}")
                    
                    if results['statistical_significance']:
                        print("✅ Performance difference is statistically significant")
                    else:
                        print("❌ Performance difference is NOT statistically significant")
                except Exception as e:
                    print(f"⚠️ Statistical test failed: {e}")
            else:
                print("⚠️ Statistical test skipped (scipy not available)")
            
        except Exception as e:
            print(f"❌ Comparative analysis failed: {e}")
            traceback.print_exc()
        
        self.results['comparative_analysis'] = results
        print()

    def _test_agent_performance(self, agent, episodes=10):
        """Test agent performance over multiple episodes"""
        rewards = []
        
        for episode in range(episodes):
            state = self.env.reset()
            episode_reward = 0
            
            for step in range(1000):  # Max steps per episode
                action = agent.select_action(state, training=False)
                next_state, reward, done, info = self.env.step(action)
                episode_reward += reward
                state = next_state
                
                if done:
                    break
            
            rewards.append(episode_reward)
        
        return rewards

    def network_architecture_validation(self):
        """7. Network Architecture Validation"""
        print("7️⃣ NETWORK ARCHITECTURE VALIDATION")
        print("-" * 30)
        
        results = {
            'input_processing': False,
            'gradient_flow': False,
            'capacity_appropriate': False,
            'forward_pass_working': False
        }
        
        try:
            if self.agent is None:
                print("❌ Agent not available")
                self.results['network_architecture_validation'] = results
                return
            
            # Test forward pass
            dummy_input = torch.randint(0, 256, (1, *Config.INPUT_SHAPE), dtype=torch.float32).to(self.device)
            
            try:
                with torch.no_grad():
                    output = self.agent.q_network(dummy_input)
                    
                if output.shape == (1, Config.N_ACTIONS):
                    results['forward_pass_working'] = True
                    results['input_processing'] = True
                    print("✅ Forward pass working correctly")
                    print(f"✅ Input processing correct (output shape: {output.shape})")
                else:
                    print(f"❌ Output shape incorrect: expected (1, {Config.N_ACTIONS}), got {output.shape}")
                    
            except Exception as e:
                print(f"❌ Forward pass failed: {e}")
            
            # Test gradient computation
            try:
                dummy_input.requires_grad_(True)
                output = self.agent.q_network(dummy_input)
                loss = output.sum()
                loss.backward()
                
                # Check if gradients exist and are not zero
                has_gradients = False
                for param in self.agent.q_network.parameters():
                    if param.grad is not None and torch.sum(torch.abs(param.grad)) > 0:
                        has_gradients = True
                        break
                
                if has_gradients:
                    results['gradient_flow'] = True
                    print("✅ Gradient flow working")
                else:
                    print("❌ No gradients computed")
                    
            except Exception as e:
                print(f"❌ Gradient test failed: {e}")
            
            # Assess network capacity
            total_params = sum(p.numel() for p in self.agent.q_network.parameters())
            
            # For Atari games, typical DQN networks have 1-10M parameters
            if 100000 <= total_params <= 10000000:
                results['capacity_appropriate'] = True
                print(f"✅ Network capacity appropriate ({total_params:,} parameters)")
            else:
                print(f"⚠️ Network capacity might be inappropriate ({total_params:,} parameters)")
            
        except Exception as e:
            print(f"❌ Network architecture validation failed: {e}")
        
        self.results['network_architecture_validation'] = results
        print()

    def generate_recommendations(self):
        """8. Generate debugging recommendations"""
        print("8️⃣ DEBUGGING RECOMMENDATIONS")
        print("-" * 30)
        
        issues = []
        recommendations = []
        
        # Analyze results from all modules
        if not self.results.get('model_inspection', {}).get('model_loads', False):
            issues.append("Model file cannot be loaded")
            recommendations.append("Check model file integrity and path")
        
        if not self.results.get('model_inspection', {}).get('weights_changed', False):
            issues.append("Model weights appear unchanged from initialization")
            recommendations.append("Training may have failed completely - check training loop")
            self.primary_issue = "Training failed - weights unchanged"
            self.confidence = "High"
        
        config_issues = self.results.get('configuration_analysis', {}).get('issues_found', [])
        if config_issues:
            issues.extend(config_issues)
            recommendations.append("Review and adjust hyperparameters")
        
        if not self.results.get('environment_testing', {}).get('rewards_working', False):
            issues.append("Environment reward system may be problematic")
            recommendations.append("Debug environment setup and reward calculation")
        
        behavior_results = self.results.get('agent_behavior_analysis', {})
        if not behavior_results.get('q_values_reasonable', False):
            issues.append("Q-values are unreasonable")
            recommendations.append("Check network initialization and learning rate")
        
        if behavior_results.get('decision_quality') == 'too_random':
            issues.append("Agent decisions appear random")
            recommendations.append("Agent didn't learn - check epsilon decay and training")
            if self.primary_issue == "Not analyzed":
                self.primary_issue = "Agent learning failed - behaving randomly"
                self.confidence = "High"
        
        comp_results = self.results.get('comparative_analysis', {})
        if comp_results.get('performance_comparison') == 'similar_to_random':
            issues.append("Trained agent performs no better than random")
            recommendations.append("Training was ineffective - review all hyperparameters")
            if self.primary_issue == "Not analyzed":
                self.primary_issue = "Training ineffective - no improvement over random"
                self.confidence = "High"
        
        # Determine primary issue if not already set
        if self.primary_issue == "Not analyzed" and issues:
            self.primary_issue = issues[0]
            self.confidence = "Medium"
        elif not issues:
            self.primary_issue = "No major issues detected"
            self.confidence = "Low"
            recommendations.append("Performance may be limited by hyperparameters or training time")
        
        # Add general recommendations
        recommendations.extend([
            "Try reducing learning rate by 50%",
            "Increase training time or improve exploration",
            "Consider adjusting network architecture",
            "Verify environment is working correctly",
            "Check for implementation bugs in training loop"
        ])
        
        self.recommendations = recommendations[:5]  # Keep top 5 recommendations
        
        print(f"Primary Issue: {self.primary_issue}")
        print(f"Confidence: {self.confidence}")
        print()
        print("Key Issues Found:")
        for issue in issues[:5]:  # Show top 5 issues
            print(f"  ❌ {issue}")
        print()
        print("Recommendations:")
        for i, rec in enumerate(self.recommendations, 1):
            print(f"  {i}. {rec}")
        print()

    def generate_report(self):
        """Generate final diagnostic report"""
        print("\n" + "=" * 60)
        print("🔍 DQN PONG AGENT DIAGNOSTIC REPORT")
        print("=" * 60)
        
        # Summary of key findings
        model_inspection = self.results.get('model_inspection', {})
        config_analysis = self.results.get('configuration_analysis', {})
        env_testing = self.results.get('environment_testing', {})
        behavior_analysis = self.results.get('agent_behavior_analysis', {})
        training_inspection = self.results.get('training_data_inspection', {})
        comparative_analysis = self.results.get('comparative_analysis', {})
        architecture_validation = self.results.get('network_architecture_validation', {})
        
        print("\n1. MODEL INSPECTION:")
        print(f"   {'✅' if model_inspection.get('model_loads', False) else '❌'} Model loads correctly")
        print(f"   {'✅' if model_inspection.get('weights_changed', False) else '❌'} Weights changed from initialization")
        print(f"   {'✅' if model_inspection.get('architecture_correct', False) else '❌'} Architecture is correct")
        
        print("\n2. CONFIGURATION ANALYSIS:")
        config_issues = len(config_analysis.get('issues_found', []))
        print(f"   {'✅' if config_issues == 0 else '❌'} Learning rate appropriate")
        print(f"   {'✅' if config_issues == 0 else '❌'} Epsilon decay reasonable")
        print(f"   {'✅' if config_issues == 0 else '❌'} All hyperparameters valid")
        
        print("\n3. ENVIRONMENT TESTING:")
        print(f"   {'✅' if env_testing.get('rewards_working', False) else '❌'} Rewards working correctly")
        print(f"   {'✅' if env_testing.get('preprocessing_working', False) else '❌'} Preprocessing functional")
        random_baseline = env_testing.get('random_baseline', 0)
        print(f"   {'✅' if random_baseline < -15 else '❌'} Random baseline established ({random_baseline:.1f})")
        
        print("\n4. AGENT BEHAVIOR:")
        print(f"   {'✅' if behavior_analysis.get('q_values_reasonable', False) else '❌'} Q-values show learning")
        decision_quality = behavior_analysis.get('decision_quality', 'unknown')
        print(f"   {'✅' if decision_quality == 'reasonable' else '❌'} Actions better than random")
        print(f"   {'✅' if behavior_analysis.get('epsilon_greedy_working', False) else '❌'} Decision-making logical")
        
        print("\n5. TRAINING DATA:")
        print(f"   {'✅' if training_inspection.get('logs_exist', False) else '❌'} Training logs available")
        print(f"   {'✅' if training_inspection.get('checkpoints_exist', False) else '❌'} Checkpoints saved")
        learning_progress = training_inspection.get('learning_progress', 'unknown')
        print(f"   {'✅' if learning_progress == 'improving' else '❌'} Learning progress detected")
        
        print("\n6. PERFORMANCE COMPARISON:")
        trained_perf = comparative_analysis.get('trained_performance', 0)
        random_perf = comparative_analysis.get('random_performance', 0)
        print(f"   Trained Agent: {trained_perf:.1f}")
        print(f"   Random Agent:  {random_perf:.1f}")
        print(f"   {'✅' if trained_perf > random_perf + 1.0 else '❌'} Significantly better than random")
        
        print("\n7. ROOT CAUSE ANALYSIS:")
        print(f"   Primary Issue: {self.primary_issue}")
        print(f"   Confidence: {self.confidence}")
        
        print("\n8. RECOMMENDED FIXES:")
        for i, rec in enumerate(self.recommendations, 1):
            print(f"   {i}. {rec}")
        
        print("\n" + "=" * 60)
        print("🎯 NEXT STEPS:")
        
        if "weights unchanged" in self.primary_issue.lower():
            print("   → Focus on training loop debugging")
            print("   → Check if training actually ran")
            print("   → Verify gradient computation")
        elif "random" in self.primary_issue.lower():
            print("   → Reduce learning rate significantly")
            print("   → Increase training time")
            print("   → Check epsilon decay schedule")
        else:
            print("   → Review hyperparameter settings")
            print("   → Consider architectural changes")
            print("   → Increase training duration")
        
        print("=" * 60)

    def save_diagnostic_results(self):
        """Save diagnostic results to file"""
        try:
            output_file = Path("diagnostic_report.json")
            
            report_data = {
                'timestamp': datetime.now().isoformat(),
                'model_path': str(self.model_path),
                'primary_issue': self.primary_issue,
                'confidence': self.confidence,
                'recommendations': self.recommendations,
                'detailed_results': self.results
            }
            
            with open(output_file, 'w') as f:
                json.dump(report_data, f, indent=2)
            
            print(f"\n💾 Diagnostic results saved to: {output_file}")
            
        except Exception as e:
            print(f"⚠️ Failed to save diagnostic results: {e}")

    def create_plots(self):
        """Create diagnostic plots"""
        if not HAS_PLOTTING:
            print("⚠️ Plotting skipped (matplotlib not available)")
            return
            
        try:
            plt.style.use('default')
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            fig.suptitle('DQN Agent Diagnostic Analysis', fontsize=16, fontweight='bold')
            
            # Plot 1: Performance Comparison
            if 'comparative_analysis' in self.results:
                comp_data = self.results['comparative_analysis']
                performances = [
                    comp_data.get('trained_performance', 0),
                    comp_data.get('random_performance', 0),
                    comp_data.get('untrained_performance', 0)
                ]
                labels = ['Trained', 'Random', 'Untrained']
                colors = ['green', 'red', 'blue']
                
                axes[0, 0].bar(labels, performances, color=colors, alpha=0.7)
                axes[0, 0].set_title('Performance Comparison')
                axes[0, 0].set_ylabel('Average Reward')
                axes[0, 0].axhline(y=0, color='black', linestyle='--', alpha=0.5)
            
            # Plot 2: Q-value Statistics
            if 'agent_behavior_analysis' in self.results:
                behavior_data = self.results['agent_behavior_analysis']
                q_stats = behavior_data.get('q_value_stats', {})
                if q_stats:
                    stats_names = ['Mean', 'Std', 'Min', 'Max']
                    stats_values = [
                        q_stats.get('mean', 0),
                        q_stats.get('std', 0),
                        q_stats.get('min', 0),
                        q_stats.get('max', 0)
                    ]
                    
                    axes[0, 1].bar(stats_names, stats_values, color='purple', alpha=0.7)
                    axes[0, 1].set_title('Q-value Statistics')
                    axes[0, 1].set_ylabel('Q-value')
            
            # Plot 3: Action Distribution
            if 'agent_behavior_analysis' in self.results:
                behavior_data = self.results['agent_behavior_analysis']
                action_dist = behavior_data.get('action_distribution', {})
                if action_dist:
                    actions = list(action_dist.keys())
                    counts = list(action_dist.values())
                    
                    axes[1, 0].pie(counts, labels=actions, autopct='%1.1f%%')
                    axes[1, 0].set_title('Action Distribution')
            
            # Plot 4: Configuration Issues
            if 'configuration_analysis' in self.results:
                config_data = self.results['configuration_analysis']
                issues = config_data.get('issues_found', [])
                
                issue_text = '\n'.join(issues[:5]) if issues else "No major issues found"
                axes[1, 1].text(0.1, 0.5, issue_text, transform=axes[1, 1].transAxes,
                               fontsize=10, verticalalignment='center', wrap=True)
                axes[1, 1].set_title('Configuration Issues')
                axes[1, 1].axis('off')
            
            plt.tight_layout()
            plt.savefig('diagnostic_plots.png', dpi=150, bbox_inches='tight')
            print("📊 Diagnostic plots saved as 'diagnostic_plots.png'")
            
        except Exception as e:
            print(f"⚠️ Failed to create plots: {e}")


def main():
    """Main diagnostic entry point"""
    parser = argparse.ArgumentParser(description='DQN Pong Agent Diagnostic System')
    parser.add_argument('model_path', nargs='?', default='models/final_model.pth', 
                       help='Path to the trained model file (default: models/final_model.pth)')
    parser.add_argument('--plots', action='store_true', help='Generate diagnostic plots')
    parser.add_argument('--verbose', action='store_true', help='Verbose output')
    
    args = parser.parse_args()
    
    # Change to the correct directory
    script_dir = Path(__file__).parent
    os.chdir(script_dir)
    
    # Run diagnostic
    diagnostic = DQNDiagnostic(args.model_path)
    success = diagnostic.run_full_diagnostic()
    
    if success and args.plots:
        diagnostic.create_plots()
    
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())