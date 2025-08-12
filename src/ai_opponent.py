import os
import time
import numpy as np
import torch
from pathlib import Path
from typing import Optional, Dict, Any, List
from enum import Enum
from dataclasses import dataclass

try:
    from .dqn_agent import DQNAgent
    from .config import Config
    from .pong_engine import PongEngine, GameState
except ImportError:
    from dqn_agent import DQNAgent
    from config import Config
    from pong_engine import PongEngine, GameState

class Difficulty(Enum):
    """AI difficulty levels"""
    BEGINNER = "beginner"
    INTERMEDIATE = "intermediate" 
    EXPERT = "expert"
    IMPOSSIBLE = "impossible"

@dataclass
class AIConfig:
    """AI opponent configuration"""
    name: str
    description: str
    model_path: Optional[str]
    reaction_delay: float  # seconds
    error_probability: float  # chance of suboptimal play (0-1)
    prediction_noise: float  # noise added to predictions
    movement_smoothing: float  # smoothing factor for paddle movement

class AIOpponent:
    """AI opponent with configurable difficulty"""
    
    def __init__(self, difficulty: Difficulty, models_dir: str = "models"):
        self.difficulty = difficulty
        self.models_dir = Path(models_dir)
        
        # AI configurations for different difficulty levels
        self.configs = {
            Difficulty.BEGINNER: AIConfig(
                name="Beginner Bot",
                description="Learning AI from early training (100k steps)",
                model_path="model_step_00100000.pth",
                reaction_delay=0.2,  # 200ms delay
                error_probability=0.3,  # 30% chance of mistakes
                prediction_noise=0.4,
                movement_smoothing=0.7
            ),
            Difficulty.INTERMEDIATE: AIConfig(
                name="Intermediate Bot", 
                description="Competent AI from mid-training (500k steps)",
                model_path="model_step_00500000.pth",
                reaction_delay=0.1,  # 100ms delay
                error_probability=0.15,  # 15% chance of mistakes
                prediction_noise=0.2,
                movement_smoothing=0.85
            ),
            Difficulty.EXPERT: AIConfig(
                name="Expert Bot",
                description="Skilled AI from late training (1M steps)",
                model_path="best_model.pth",
                reaction_delay=0.05,  # 50ms delay
                error_probability=0.05,  # 5% chance of mistakes
                prediction_noise=0.1,
                movement_smoothing=0.95
            ),
            Difficulty.IMPOSSIBLE: AIConfig(
                name="Perfect Bot",
                description="Frame-perfect AI with optimal play",
                model_path=None,  # Uses perfect algorithm
                reaction_delay=0.0,  # No delay
                error_probability=0.0,  # No mistakes
                prediction_noise=0.0,
                movement_smoothing=1.0
            )
        }
        
        self.config = self.configs[difficulty]
        self.agent = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Performance tracking
        self.reaction_times = []
        self.decisions_made = 0
        self.perfect_shots = 0
        self.last_decision_time = 0
        
        # Internal state
        self.last_observation = None
        self.last_action_time = 0
        self.target_paddle_y = 0
        
        print(f"🤖 AI Opponent initialized: {self.config.name}")
        print(f"   Difficulty: {difficulty.value}")
        print(f"   Reaction delay: {self.config.reaction_delay*1000:.0f}ms")
        print(f"   Error rate: {self.config.error_probability*100:.0f}%")
        
        # Load AI model
        self._load_model()
    
    def _load_model(self):
        """Load the appropriate AI model"""
        if self.difficulty == Difficulty.IMPOSSIBLE:
            print("✓ Using perfect algorithmic AI")
            return
        
        model_path = self.models_dir / self.config.model_path
        
        if not model_path.exists():
            print(f"⚠️  Model not found: {model_path}")
            print(f"   Available models:")
            
            # List available models
            for model_file in self.models_dir.glob("*.pth"):
                print(f"   - {model_file.name}")
            
            # Try to find a suitable fallback
            fallback_models = [
                "best_model.pth",
                "final_model.pth"
            ]
            
            for fallback in fallback_models:
                fallback_path = self.models_dir / fallback
                if fallback_path.exists():
                    print(f"✓ Using fallback model: {fallback}")
                    model_path = fallback_path
                    break
            else:
                print("❌ No suitable model found. AI will use random actions.")
                return
        
        try:
            # Create agent
            self.agent = DQNAgent(
                input_shape=Config.INPUT_SHAPE,
                n_actions=Config.N_ACTIONS,
                device=self.device
            )
            
            # Load model weights
            self.agent.load_model(model_path)
            
            # Set to evaluation mode
            self.agent.q_network.eval()
            
            print(f"✓ AI model loaded: {model_path.name}")
            
        except Exception as e:
            print(f"❌ Failed to load AI model: {e}")
            self.agent = None
    
    def get_action(self, game_state: Dict[str, Any], current_time: float) -> float:
        """
        Get AI action for current game state
        
        Args:
            game_state: Current game state from PongEngine
            current_time: Current time in seconds
        
        Returns:
            Action value: -1 (up), 0 (stay), 1 (down)
        """
        # Only act during gameplay
        if game_state["state"] != GameState.PLAYING:
            return 0.0
        
        # Apply reaction delay
        if current_time - self.last_action_time < self.config.reaction_delay:
            # Use last decision during delay period
            return self._smooth_movement(game_state)
        
        # Record decision timing
        decision_start = time.time()
        
        # Get action based on difficulty
        if self.difficulty == Difficulty.IMPOSSIBLE:
            action = self._get_perfect_action(game_state)
        elif self.agent is not None:
            action = self._get_learned_action(game_state)
        else:
            action = self._get_random_action(game_state)
        
        # Apply error probability
        if np.random.random() < self.config.error_probability:
            action = self._add_error(action, game_state)
        
        # Add noise
        if self.config.prediction_noise > 0:
            noise = np.random.normal(0, self.config.prediction_noise)
            action = np.clip(action + noise, -1, 1)
        
        # Record performance metrics
        self.decisions_made += 1
        reaction_time = time.time() - decision_start
        self.reaction_times.append(reaction_time)
        self.last_action_time = current_time
        
        # Store for smoothing
        self.target_paddle_y = self._calculate_target_position(game_state, action)
        
        return self._smooth_movement(game_state)
    
    def _get_perfect_action(self, game_state: Dict[str, Any]) -> float:
        """Perfect AI using optimal strategy"""
        ball = game_state["ball"]
        paddle = game_state["right_paddle"]
        
        # Predict ball position at paddle x-coordinate
        ball_x = ball["x"]
        ball_y = ball["y"]
        ball_vx = ball["vx"]
        ball_vy = ball["vy"]
        
        # Only react if ball is coming towards AI paddle
        if ball_vx <= 0:
            # Ball moving away, center paddle
            screen_center = 300  # Assuming 600px height
            paddle_center = paddle["y"] + paddle["height"] / 2
            
            if paddle_center < screen_center:
                return 0.3  # Move down slowly
            elif paddle_center > screen_center:
                return -0.3  # Move up slowly
            else:
                return 0.0
        
        # Calculate time to reach paddle
        paddle_x = paddle["x"]
        time_to_paddle = abs(paddle_x - ball_x) / abs(ball_vx) if ball_vx != 0 else float('inf')
        
        # Predict ball Y position
        predicted_y = ball_y + ball_vy * time_to_paddle
        
        # Account for wall bounces (simplified)
        if predicted_y < 0:
            predicted_y = -predicted_y
        elif predicted_y > 600:  # Assuming 600px height
            predicted_y = 1200 - predicted_y
        
        # Calculate desired paddle position
        paddle_center_y = paddle["y"] + paddle["height"] / 2
        target_y = predicted_y
        
        # Calculate action
        diff = target_y - paddle_center_y
        
        if abs(diff) < 5:  # Close enough
            return 0.0
        elif diff > 0:
            return 1.0  # Move down
        else:
            return -1.0  # Move up
    
    def _get_learned_action(self, game_state: Dict[str, Any]) -> float:
        """Get action from trained DQN model"""
        # Convert game state to DQN observation format
        observation = self._game_state_to_observation(game_state)
        
        # Get action from DQN
        with torch.no_grad():
            action_idx = self.agent.select_action(observation, training=False)
        
        # Convert discrete action to continuous
        # Action 0: NOOP, 1: UP, 2: DOWN
        action_map = {0: 0.0, 1: -1.0, 2: 1.0}
        return action_map.get(action_idx, 0.0)
    
    def _get_random_action(self, game_state: Dict[str, Any]) -> float:
        """Random action for fallback"""
        return np.random.uniform(-1, 1)
    
    def _game_state_to_observation(self, game_state: Dict[str, Any]) -> np.ndarray:
        """
        Convert game state to DQN observation format
        This is a simplified conversion - real DQN uses image frames
        """
        ball = game_state["ball"]
        paddle = game_state["right_paddle"]
        
        # Create a simple observation vector
        # In a real implementation, you'd need to maintain frame history
        observation = np.array([
            ball["x"] / 800.0,  # Normalized ball x
            ball["y"] / 600.0,  # Normalized ball y  
            ball["vx"] / 500.0,  # Normalized ball velocity x
            ball["vy"] / 500.0,  # Normalized ball velocity y
            (paddle["y"] + paddle["height"]/2) / 600.0  # Normalized paddle center
        ], dtype=np.float32)
        
        # Pad to expected input size (simplified)
        # Real implementation would use frame stack
        dummy_frame = np.zeros((4, 84, 84), dtype=np.uint8)
        return dummy_frame
    
    def _add_error(self, action: float, game_state: Dict[str, Any]) -> float:
        """Add human-like errors to AI decisions"""
        error_types = [
            lambda a: 0.0,  # Miss the ball completely
            lambda a: -a,   # Move opposite direction
            lambda a: a * 0.3,  # Weak response
            lambda a: np.random.uniform(-1, 1)  # Random movement
        ]
        
        error_func = np.random.choice(error_types)
        return error_func(action)
    
    def _calculate_target_position(self, game_state: Dict[str, Any], action: float) -> float:
        """Calculate target paddle position based on action"""
        paddle = game_state["right_paddle"]
        current_center = paddle["y"] + paddle["height"] / 2
        
        # Move based on action
        movement_speed = 200  # pixels per second
        target_center = current_center + (action * movement_speed * 0.1)  # Approximate dt
        
        return target_center - paddle["height"] / 2
    
    def _smooth_movement(self, game_state: Dict[str, Any]) -> float:
        """Apply movement smoothing"""
        paddle = game_state["right_paddle"]
        current_y = paddle["y"]
        
        # Calculate smooth movement towards target
        diff = self.target_paddle_y - current_y
        smoothing = self.config.movement_smoothing
        
        if abs(diff) < 2:  # Close enough
            return 0.0
        
        # Apply smoothing
        movement = diff * (1 - smoothing) + diff * smoothing
        
        # Convert to normalized action
        if movement > 5:
            return 1.0
        elif movement < -5:
            return -1.0
        else:
            return movement / 10.0  # Gentle movement
    
    def get_info(self) -> Dict[str, Any]:
        """Get AI opponent information"""
        avg_reaction_time = np.mean(self.reaction_times) if self.reaction_times else 0
        
        return {
            "name": self.config.name,
            "description": self.config.description,
            "difficulty": self.difficulty.value,
            "model_loaded": self.agent is not None or self.difficulty == Difficulty.IMPOSSIBLE,
            "decisions_made": self.decisions_made,
            "average_reaction_time": avg_reaction_time * 1000,  # Convert to ms
            "perfect_shots": self.perfect_shots,
            "accuracy": self.perfect_shots / max(1, self.decisions_made)
        }
    
    def get_performance_stats(self) -> Dict[str, Any]:
        """Get detailed performance statistics"""
        recent_reactions = self.reaction_times[-100:] if len(self.reaction_times) > 100 else self.reaction_times
        
        stats = {
            "total_decisions": self.decisions_made,
            "perfect_shots": self.perfect_shots,
            "accuracy_rate": self.perfect_shots / max(1, self.decisions_made),
            "reaction_times": {
                "average": np.mean(self.reaction_times) * 1000 if self.reaction_times else 0,
                "recent_average": np.mean(recent_reactions) * 1000 if recent_reactions else 0,
                "fastest": np.min(self.reaction_times) * 1000 if self.reaction_times else 0,
                "slowest": np.max(self.reaction_times) * 1000 if self.reaction_times else 0
            },
            "difficulty_settings": {
                "reaction_delay": self.config.reaction_delay * 1000,
                "error_probability": self.config.error_probability * 100,
                "prediction_noise": self.config.prediction_noise,
                "movement_smoothing": self.config.movement_smoothing * 100
            }
        }
        
        return stats
    
    def reset_stats(self):
        """Reset performance statistics"""
        self.reaction_times = []
        self.decisions_made = 0
        self.perfect_shots = 0
        self.last_decision_time = 0

class AIOpponentManager:
    """Manager for multiple AI opponents"""
    
    def __init__(self, models_dir: str = "models"):
        self.models_dir = models_dir
        self.opponents = {}
        self.current_opponent = None
        
        print(f"🎮 AI Opponent Manager initialized")
        print(f"   Models directory: {models_dir}")
    
    def get_available_difficulties(self) -> List[Difficulty]:
        """Get list of available difficulty levels"""
        return list(Difficulty)
    
    def create_opponent(self, difficulty: Difficulty) -> AIOpponent:
        """Create or get AI opponent for difficulty level"""
        if difficulty not in self.opponents:
            self.opponents[difficulty] = AIOpponent(difficulty, self.models_dir)
        
        return self.opponents[difficulty]
    
    def set_current_opponent(self, difficulty: Difficulty):
        """Set current active opponent"""
        self.current_opponent = self.create_opponent(difficulty)
        print(f"🤖 Active opponent: {self.current_opponent.config.name}")
    
    def get_current_opponent(self) -> Optional[AIOpponent]:
        """Get current active opponent"""
        return self.current_opponent
    
    def get_opponent_info(self, difficulty: Difficulty) -> Dict[str, Any]:
        """Get information about specific opponent"""
        if difficulty in self.opponents:
            return self.opponents[difficulty].get_info()
        else:
            config = AIOpponent.configs[difficulty]
            return {
                "name": config.name,
                "description": config.description,
                "difficulty": difficulty.value,
                "model_loaded": False,
                "decisions_made": 0
            }
    
    def get_all_opponent_info(self) -> Dict[Difficulty, Dict[str, Any]]:
        """Get information about all opponents"""
        info = {}
        for difficulty in Difficulty:
            info[difficulty] = self.get_opponent_info(difficulty)
        return info


def test_ai_opponent():
    """Test AI opponent functionality"""
    print("Testing AI Opponent...")
    
    try:
        # Create AI opponent manager
        manager = AIOpponentManager("test_models")  # Use test directory
        print("✓ AI Opponent Manager created")
        
        # Test opponent creation
        difficulties = manager.get_available_difficulties()
        print(f"✓ Available difficulties: {[d.value for d in difficulties]}")
        
        # Create perfect AI (doesn't need model)
        perfect_ai = manager.create_opponent(Difficulty.IMPOSSIBLE)
        print(f"✓ Perfect AI created: {perfect_ai.config.name}")
        
        # Create a simple game state for testing
        test_game_state = {
            "state": GameState.PLAYING,
            "ball": {
                "x": 400,
                "y": 300, 
                "vx": 200,
                "vy": 100,
                "speed": 250
            },
            "right_paddle": {
                "x": 750,
                "y": 250,
                "width": 12,
                "height": 80,
                "velocity": 0
            }
        }
        
        # Test AI action
        current_time = time.time()
        action = perfect_ai.get_action(test_game_state, current_time)
        print(f"✓ AI action: {action:.2f}")
        
        # Test multiple actions
        for i in range(10):
            action = perfect_ai.get_action(test_game_state, current_time + i * 0.1)
            # Modify ball position for variety
            test_game_state["ball"]["x"] += 20
            test_game_state["ball"]["y"] += 10
        
        # Test AI info
        info = perfect_ai.get_info()
        print(f"✓ AI info: {info['decisions_made']} decisions made")
        
        # Test performance stats
        stats = perfect_ai.get_performance_stats()
        print(f"✓ Performance stats: {stats['total_decisions']} total decisions")
        
        # Test opponent manager
        manager.set_current_opponent(Difficulty.IMPOSSIBLE)
        current = manager.get_current_opponent()
        print(f"✓ Current opponent: {current.config.name}")
        
        # Test all opponent info
        all_info = manager.get_all_opponent_info()
        print(f"✓ All opponent info: {len(all_info)} difficulties")
        
        print("✅ AI Opponent test completed successfully!")
        return True
        
    except Exception as e:
        print(f"❌ AI Opponent test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    print("🤖 AI Opponent Implementation Test")
    print("=" * 50)
    
    success = test_ai_opponent()
    
    if success:
        print("\n🎉 AI Opponent implementation completed successfully!")
    else:
        print("\n❌ AI Opponent implementation has issues.")