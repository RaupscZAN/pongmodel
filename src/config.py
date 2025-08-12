import os
from pathlib import Path

class Config:
    """
    Centralized configuration for Atari Pong DQN training
    """
    
    # ==================== Environment Settings ====================
    ENV_NAME = "ALE/Pong-v5"
    RENDER_MODE = None  # Set to "human" for visualization during training
    
    # Frame preprocessing
    FRAME_SKIP = 4
    FRAME_STACK = 4
    FRAME_HEIGHT = 84
    FRAME_WIDTH = 84
    INPUT_SHAPE = (FRAME_STACK, FRAME_HEIGHT, FRAME_WIDTH)
    
    # Action space - Pong specific actions
    # 0: NOOP, 1: FIRE (start game), 2: RIGHT (paddle up), 3: LEFT (paddle down)
    # We'll use 3 actions: NOOP, UP, DOWN
    N_ACTIONS = 3
    ACTION_MEANINGS = ["NOOP", "UP", "DOWN"]
    
    # ==================== Network Architecture ====================
    # CNN Architecture (matches DQN paper)
    CONV_LAYERS = [
        {"filters": 32, "kernel_size": 8, "stride": 4, "padding": 0},
        {"filters": 64, "kernel_size": 4, "stride": 2, "padding": 0},
        {"filters": 64, "kernel_size": 3, "stride": 1, "padding": 0}
    ]
    FC_LAYERS = [512, N_ACTIONS]
    
    # ==================== Training Hyperparameters ====================
    LEARNING_RATE = 1e-4
    BATCH_SIZE = 32
    GAMMA = 0.99  # Discount factor
    
    # Exploration parameters (epsilon-greedy)
    EPSILON_START = 1.0
    EPSILON_END = 0.01
    EPSILON_DECAY_STEPS = 500000
    EVAL_EPSILON = 0.01  # Epsilon during evaluation
    
    # Experience replay
    MEMORY_SIZE = 100000
    MIN_REPLAY_SIZE = 50000  # Start training after this many transitions
    
    # Target network updates
    TARGET_UPDATE_FREQ = 1000  # Update target network every N steps
    SOFT_UPDATE = False  # Use hard updates instead of soft updates
    TAU = 0.005  # Soft update parameter (if using soft updates)
    
    # Gradient clipping
    GRAD_CLIP_NORM = 1.0
    
    # ==================== Training Schedule ====================
    TOTAL_TIMESTEPS = 10000000  # 10M timesteps (standard for Atari)
    TRAINING_FREQUENCY = 4  # Train every N environment steps
    
    # Evaluation during training
    EVAL_FREQUENCY = 100000  # Evaluate every N timesteps
    EVAL_EPISODES = 10  # Number of episodes for evaluation
    
    # Logging and saving
    LOG_FREQUENCY = 1000  # Log training stats every N training steps
    SAVE_FREQUENCY = 100000  # Save model every N timesteps
    
    # ==================== File Paths (Windows compatible) ====================
    BASE_DIR = Path(__file__).parent.parent  # atari_pong_dqn directory
    
    # Model checkpoints
    MODELS_DIR = BASE_DIR / "models"
    MODEL_CHECKPOINT_PATH = MODELS_DIR / "dqn_pong_checkpoint.pth"
    BEST_MODEL_PATH = MODELS_DIR / "dqn_pong_best.pth"
    FINAL_MODEL_PATH = MODELS_DIR / "dqn_pong_final.pth"
    
    # Logs and metrics
    LOGS_DIR = BASE_DIR / "logs"
    TENSORBOARD_DIR = LOGS_DIR / "tensorboard"
    TRAINING_LOG_PATH = LOGS_DIR / "training.log"
    METRICS_PATH = LOGS_DIR / "metrics.csv"
    
    # Videos and visualizations
    VIDEOS_DIR = BASE_DIR / "videos"
    EVAL_VIDEO_DIR = VIDEOS_DIR / "evaluation"
    TRAINING_VIDEO_DIR = VIDEOS_DIR / "training"
    
    # Ensure directories exist
    @classmethod
    def create_directories(cls):
        """Create all necessary directories"""
        directories = [
            cls.MODELS_DIR,
            cls.LOGS_DIR,
            cls.TENSORBOARD_DIR,
            cls.VIDEOS_DIR,
            cls.EVAL_VIDEO_DIR,
            cls.TRAINING_VIDEO_DIR
        ]
        
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
            print(f"✓ Directory created/verified: {directory}")
    
    # ==================== Hardware and Performance ====================
    # Device selection
    USE_CUDA = True
    DEVICE = None  # Will be set automatically based on CUDA availability
    
    # Memory and performance settings
    NUM_WORKERS = 0  # DataLoader workers (keep 0 for Windows compatibility)
    PIN_MEMORY = False  # Set to True if using CUDA with sufficient GPU memory
    
    # Memory monitoring
    MONITOR_MEMORY = True
    MEMORY_LOG_FREQUENCY = 10000  # Log memory usage every N steps
    
    # ==================== Evaluation and Testing ====================
    # Performance benchmarks (average reward per episode)
    PERFORMANCE_THRESHOLDS = {
        "poor": -20,      # Random agent level
        "learning": -10,  # Agent is learning
        "decent": 0,      # Breaking even
        "good": 10,       # Solid performance
        "excellent": 18   # Near human-level (Pong max is ~21)
    }
    
    # Early stopping
    USE_EARLY_STOPPING = False
    EARLY_STOPPING_PATIENCE = 500000  # Stop if no improvement for N steps
    EARLY_STOPPING_THRESHOLD = 15.0   # Minimum reward to consider "solved"
    
    # ==================== Debugging and Development ====================
    DEBUG_MODE = False
    VERBOSE_LOGGING = True
    PLOT_TRAINING_CURVES = True
    SAVE_TRAINING_GIFS = False  # Save GIFs of gameplay (memory intensive)
    
    # Testing settings
    TEST_EPISODES = 100
    TEST_RENDER = False
    
    # ==================== Windows-Specific Settings ====================
    # Handle long path names on Windows
    ENABLE_LONG_PATHS = True
    
    # Multiprocessing settings for Windows
    MP_START_METHOD = "spawn"  # Required for Windows multiprocessing
    
    # ==================== Advanced Settings ====================
    # Double DQN
    USE_DOUBLE_DQN = True
    
    # Dueling DQN (future enhancement)
    USE_DUELING_DQN = False
    
    # Prioritized Experience Replay (future enhancement)
    USE_PRIORITIZED_REPLAY = False
    PRIORITY_ALPHA = 0.6
    PRIORITY_BETA_START = 0.4
    PRIORITY_BETA_END = 1.0
    
    # Noisy Networks (future enhancement)
    USE_NOISY_NETWORKS = False
    
    # ==================== Utility Methods ====================
    @classmethod
    def get_device(cls):
        """Get appropriate device (CPU/CUDA)"""
        import torch
        
        if cls.DEVICE is not None:
            return cls.DEVICE
        
        if cls.USE_CUDA and torch.cuda.is_available():
            device = torch.device('cuda')
            print(f"✓ Using CUDA device: {torch.cuda.get_device_name()}")
            print(f"✓ CUDA memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        else:
            device = torch.device('cpu')
            print("✓ Using CPU device")
        
        cls.DEVICE = device
        return device
    
    @classmethod
    def print_config(cls):
        """Print current configuration"""
        print("\n" + "=" * 60)
        print("ATARI PONG DQN CONFIGURATION")
        print("=" * 60)
        
        print(f"Environment: {cls.ENV_NAME}")
        print(f"Input Shape: {cls.INPUT_SHAPE}")
        print(f"Actions: {cls.N_ACTIONS} {cls.ACTION_MEANINGS}")
        print()
        
        print("Training Parameters:")
        print(f"  Learning Rate: {cls.LEARNING_RATE}")
        print(f"  Batch Size: {cls.BATCH_SIZE}")
        print(f"  Gamma: {cls.GAMMA}")
        print(f"  Epsilon: {cls.EPSILON_START} → {cls.EPSILON_END} over {cls.EPSILON_DECAY_STEPS:,} steps")
        print(f"  Memory Size: {cls.MEMORY_SIZE:,}")
        print(f"  Target Update Freq: {cls.TARGET_UPDATE_FREQ:,}")
        print()
        
        print("Training Schedule:")
        print(f"  Total Timesteps: {cls.TOTAL_TIMESTEPS:,}")
        print(f"  Min Replay Size: {cls.MIN_REPLAY_SIZE:,}")
        print(f"  Eval Frequency: {cls.EVAL_FREQUENCY:,}")
        print()
        
        print("Paths:")
        print(f"  Models: {cls.MODELS_DIR}")
        print(f"  Logs: {cls.LOGS_DIR}")
        print(f"  Videos: {cls.VIDEOS_DIR}")
        print()
        
        print("Hardware:")
        device = cls.get_device()
        print(f"  Device: {device}")
        print(f"  Use Double DQN: {cls.USE_DOUBLE_DQN}")
        
        print("=" * 60)
    
    @classmethod
    def validate_config(cls):
        """Validate configuration parameters"""
        errors = []
        
        # Check required parameters
        if cls.LEARNING_RATE <= 0:
            errors.append("Learning rate must be positive")
        
        if cls.BATCH_SIZE <= 0:
            errors.append("Batch size must be positive")
        
        if not (0 <= cls.GAMMA <= 1):
            errors.append("Gamma must be between 0 and 1")
        
        if cls.EPSILON_END > cls.EPSILON_START:
            errors.append("Epsilon end must be <= epsilon start")
        
        if cls.MIN_REPLAY_SIZE > cls.MEMORY_SIZE:
            errors.append("Min replay size cannot exceed memory size")
        
        if cls.MIN_REPLAY_SIZE < cls.BATCH_SIZE:
            errors.append("Min replay size must be >= batch size")
        
        # Check paths
        try:
            cls.BASE_DIR.resolve()
        except Exception:
            errors.append("Invalid base directory path")
        
        if errors:
            print("❌ Configuration validation errors:")
            for error in errors:
                print(f"  - {error}")
            return False
        else:
            print("✅ Configuration validation passed")
            return True


# Development configurations for quick testing
class TestConfig(Config):
    """Configuration for quick testing and development"""
    TOTAL_TIMESTEPS = 100000
    MIN_REPLAY_SIZE = 1000
    MEMORY_SIZE = 10000
    EPSILON_DECAY_STEPS = 10000
    EVAL_FREQUENCY = 10000
    SAVE_FREQUENCY = 10000
    LOG_FREQUENCY = 100


class FastConfig(Config):
    """Configuration for faster training (reduced quality)"""
    TOTAL_TIMESTEPS = 1000000
    MIN_REPLAY_SIZE = 10000
    MEMORY_SIZE = 50000
    EPSILON_DECAY_STEPS = 50000
    TARGET_UPDATE_FREQ = 500
    BATCH_SIZE = 16


if __name__ == "__main__":
    print("🔧 DQN Configuration System Test")
    print("=" * 50)
    
    # Test default configuration
    Config.print_config()
    Config.validate_config()
    Config.create_directories()
    
    print(f"\nDevice: {Config.get_device()}")
    
    print("\n✅ Configuration system ready!")