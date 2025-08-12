# DQN Agent Package for Atari Pong
"""
Deep Q-Network implementation for Atari Pong using PyTorch and Gymnasium.

This package contains:
- DQN Network architecture with CNN layers
- Experience Replay Buffer for memory-efficient training
- DQN Agent with Double DQN and epsilon-greedy exploration
- Environment wrapper with preprocessing pipeline
- Configuration management
- Utilities for training, evaluation, and visualization
- Comprehensive evaluation and analysis suite
- Interactive web dashboard for performance analysis
- Standardized benchmark testing framework
"""

__version__ = "1.0.0"
__author__ = "DQN Pong Implementation"

# Import main components
from .dqn_network import DQNNetwork, create_dqn_network
from .replay_buffer import ReplayBuffer
from .dqn_agent import DQNAgent
from .environment import create_atari_env, AtariPreprocessor
from .config import Config, TestConfig, FastConfig
from .checkpoint_manager import CheckpointManager
from .progress_tracker import ProgressTracker
from .training_monitor import TrainingMonitor
from .tensorboard_logger import TensorBoardLogger
from .pong_engine import PongEngine, GameConfig
from .ai_opponent import AIOpponentManager, Difficulty
from .match_tracker import MatchTracker
from .tournament import TournamentManager
from .replay_manager import ReplayRecorder, ReplayViewer
from .utils import (
    setup_logging, save_checkpoint, load_checkpoint, 
    plot_training_curves, monitor_memory_usage, 
    PerformanceTracker, evaluate_agent
)
from .evaluate_agent import AgentEvaluator
from .learning_analysis import LearningCurveAnalyzer
from .strategy_analyzer import StrategyAnalyzer
from .performance_profiler import PerformanceProfiler
from .benchmark_suite import BenchmarkSuite
from .evaluation_dashboard import EvaluationDashboard

__all__ = [
    # DQN Training Components
    'DQNNetwork', 'create_dqn_network',
    'ReplayBuffer', 
    'DQNAgent',
    'create_atari_env', 'AtariPreprocessor',
    'Config', 'TestConfig', 'FastConfig',
    'CheckpointManager', 'ProgressTracker', 
    'TrainingMonitor', 'TensorBoardLogger',
    'setup_logging', 'save_checkpoint', 'load_checkpoint',
    'plot_training_curves', 'monitor_memory_usage',
    'PerformanceTracker', 'evaluate_agent',
    # Gameplay Components
    'PongEngine', 'GameConfig',
    'AIOpponentManager', 'Difficulty',
    'MatchTracker', 'TournamentManager',
    'ReplayRecorder', 'ReplayViewer',
    # Evaluation and Analysis Components
    'AgentEvaluator', 'LearningCurveAnalyzer',
    'StrategyAnalyzer', 'PerformanceProfiler',
    'BenchmarkSuite', 'EvaluationDashboard'
]