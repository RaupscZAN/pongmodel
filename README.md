# Atari Pong Deep Q-Network (DQN) Project

This project implements a complete Deep Q-Network agent to play Atari Pong using reinforcement learning. Features include advanced training systems, human vs AI gameplay, comprehensive evaluation tools, and an interactive web dashboard for analysis.

## Project Structure

```
atari_pong_dqn/
├── src/                         # Core implementation
│   ├── dqn_network.py          # CNN architecture for DQN
│   ├── dqn_agent.py            # DQN agent with Double DQN
│   ├── environment.py          # Atari environment wrapper
│   ├── train_pong.py           # Main training script
│   ├── evaluate_agent.py       # Performance evaluation
│   ├── learning_analysis.py    # Learning curve analysis  
│   ├── strategy_analyzer.py    # Strategy pattern analysis
│   ├── performance_profiler.py # Technical performance profiling
│   ├── evaluation_dashboard.py # Interactive web dashboard
│   ├── benchmark_suite.py      # Standardized testing
│   ├── human_vs_ai.py          # Human vs AI gameplay
│   └── pong_engine.py          # Pure Python Pong physics
├── models/                      # Trained model checkpoints
├── logs/                        # Training logs and TensorBoard data
├── evaluation_results/          # Evaluation reports and plots  
├── replays/                     # Recorded gameplay replays
├── train.py                     # Training launcher
├── evaluate.py                  # Evaluation launcher
├── play.py                      # Gameplay launcher
├── check_installation.py        # Installation verification
├── requirements.txt             # Python dependencies
└── README.md                   # This file
```

## Windows 10 Installation Guide

### Prerequisites

- Python 3.8 or higher
- Git (for cloning repository)
- Visual Studio Build Tools (for some dependencies)

### Step 1: Create and Activate Virtual Environment

Open Command Prompt or PowerShell as Administrator and navigate to the project directory:

```bash
# Navigate to project directory
cd "C:\path\to\atari_pong_dqn"

# Create virtual environment
python -m venv venv

# Activate virtual environment (Command Prompt)
venv\Scripts\activate

# Activate virtual environment (PowerShell)
venv\Scripts\Activate.ps1
```

### Step 2: Install Dependencies

```bash
# Upgrade pip first
python -m pip install --upgrade pip

# Install requirements
pip install -r requirements.txt

# Install PyTorch with CUDA support (optional, for GPU acceleration)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### Step 3: ROM Installation

The Atari ROMs should install automatically with `ale-py`. If you encounter issues:

```bash
# Manual ROM installation
python -c "import ale_py.roms; ale_py.roms.download_roms()"

# Alternative method
python -m ale_py.roms.download_roms
```

### Step 4: Verify Installation

Test the environment setup:

```bash
python test_environment.py
```

This will:
- Test environment creation and reset
- Run a random agent for 100 steps
- Verify frame preprocessing
- Create visualization of preprocessed frames
- Display environment specifications

## Common Windows-Specific Issues

### Issue 1: Microsoft Visual C++ Build Tools

If you encounter build errors during installation:

1. Download and install "Microsoft C++ Build Tools" from the official Microsoft website
2. Or install Visual Studio Community with C++ development tools
3. Restart your terminal and retry installation

### Issue 2: Long Path Names

Windows has path length limitations. If you encounter path-related errors:

1. Enable long path support in Windows:
   - Run `gpedit.msc` as administrator
   - Navigate to: Computer Configuration > Administrative Templates > System > Filesystem
   - Enable "Enable Win32 long paths"
2. Or use shorter directory names

### Issue 3: Permission Errors

If you encounter permission errors:
- Run Command Prompt or PowerShell as Administrator
- Ensure your user account has write permissions to the project directory

### Issue 4: ALE/ROM Installation Issues

If ROM installation fails:
- Check your internet connection
- Try running the ROM installation command multiple times
- Ensure Windows Defender or antivirus isn't blocking downloads

## Environment Specifications

- **Game**: ALE/Pong-v5
- **Action Space**: Discrete(6) - [NOOP, FIRE, RIGHT, LEFT, RIGHTFIRE, LEFTFIRE]
- **Observation Space**: Box(4, 84, 84) - 4 stacked grayscale frames
- **Preprocessing**:
  - Frame skipping (every 4th frame)
  - Grayscale conversion
  - Resize to 84x84 pixels
  - Frame stacking (4 consecutive frames)
  - Reward clipping (-1, 0, +1)

## Usage

### Basic Environment Testing

```python
from src.environment import create_atari_env

# Create environment
env = create_atari_env("ALE/Pong-v5")

# Reset environment
obs, info = env.reset()
print(f"Observation shape: {obs.shape}")

# Take random action
action = env.action_space.sample()
obs, reward, done, truncated, info = env.step(action)

env.close()
```

### Running Tests

```bash
# Run full test suite
python test_environment.py

# Run basic environment test only
python -c "from src.environment import test_environment; test_environment()"
```

## Next Steps

After successful environment setup:

1. **Implement DQN Architecture** - Create neural network model
2. **Add Training Loop** - Implement experience replay and training
3. **Add Evaluation** - Create agent evaluation and visualization
4. **Hyperparameter Tuning** - Optimize learning parameters
5. **Model Saving/Loading** - Implement checkpoint system

## Dependencies

- `stable-baselines3[extra]==2.0.0` - RL algorithms implementation
- `gymnasium[atari]==0.29.0` - Reinforcement learning environments
- `ale-py==0.8.1` - Arcade Learning Environment
- `opencv-python==4.8.0.76` - Image preprocessing
- `matplotlib==3.7.2` - Visualization and plotting
- `torch>=2.0.0` - Deep learning framework
- `tensorboard==2.13.0` - Training monitoring and logging

## Quick Start

After installation, verify everything works:

```bash
# Check installation and file structure
python check_installation.py

# Quick training test (10K steps)
python train.py --test

# Start human vs AI gameplay
python play.py

# Run evaluation tools
python evaluate.py

# Start web dashboard
python evaluate.py --dashboard
```

## Features

### 🏓 Training System
- **Advanced DQN Implementation**: Double DQN with experience replay
- **Real-time Monitoring**: Live training plots and TensorBoard integration
- **Multiple Training Profiles**: Test, development, full, and extended configurations
- **Automatic Checkpointing**: Resume training from interruptions
- **Progress Tracking**: Detailed logging with performance metrics

### 🎮 Human vs AI Gameplay  
- **Interactive Pong Game**: Play against trained AI agents
- **Multiple AI Difficulties**: Beginner, Intermediate, Expert, and Impossible levels
- **Tournament Mode**: Progressive difficulty with achievements
- **Replay System**: Record and analyze matches
- **Performance Statistics**: Detailed match analytics

### 📊 Evaluation Suite
- **Statistical Analysis**: Comprehensive performance evaluation with confidence intervals
- **Learning Curve Analysis**: Training progress with milestone detection
- **Strategy Analysis**: Behavioral pattern recognition and comparison
- **Performance Profiling**: Technical benchmarking and optimization suggestions
- **Interactive Dashboard**: Web-based analysis tools with real-time visualizations
- **Benchmark Suite**: Standardized testing across multiple categories

## Troubleshooting

### Import Errors
If you see "attempted relative import with no known parent package":
```bash
# This issue has been fixed. If it persists:
python check_installation.py  # Verify installation
pip install -r requirements.txt  # Reinstall dependencies
```

### Training Issues
```bash
# Dependencies missing
python train.py --test  # Will check and install dependencies

# Training fails to start
python check_installation.py  # Check file structure

# Training runs but poor performance  
python train.py --dev  # Use development profile for faster iteration
```

### Evaluation Issues
```bash
# No models found
python train.py --test  # Train a test model first

# Evaluation tools crash
python evaluate.py --system-benchmark  # Test system capabilities
pip install flask plotly  # For web dashboard
```

### Common Issues
1. **Dependencies**: Use `pip install -r requirements.txt`
2. **File Structure**: Run `python check_installation.py`
3. **Windows Paths**: Use PowerShell as Administrator if needed
4. **Memory Issues**: Reduce batch size in training configurations
5. **GPU Issues**: Add `--cpu` flag to force CPU training

## License

This project is for educational purposes. Please respect Atari game copyrights and follow appropriate usage guidelines for the ROMs.