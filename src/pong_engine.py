import math
import random
import time
from typing import Tuple, Optional, Dict, Any
from dataclasses import dataclass
from enum import Enum

class GameState(Enum):
    """Game states"""
    MENU = "menu"
    PLAYING = "playing"
    PAUSED = "paused"
    GAME_OVER = "game_over"
    SERVE = "serve"

class CollisionType(Enum):
    """Collision types for sound/visual effects"""
    NONE = "none"
    PADDLE = "paddle"
    WALL = "wall"
    GOAL = "goal"

@dataclass
class Vector2D:
    """2D vector for position and velocity"""
    x: float
    y: float
    
    def __add__(self, other):
        return Vector2D(self.x + other.x, self.y + other.y)
    
    def __sub__(self, other):
        return Vector2D(self.x - other.x, self.y - other.y)
    
    def __mul__(self, scalar):
        return Vector2D(self.x * scalar, self.y * scalar)
    
    def magnitude(self) -> float:
        return math.sqrt(self.x**2 + self.y**2)
    
    def normalize(self):
        mag = self.magnitude()
        if mag > 0:
            return Vector2D(self.x / mag, self.y / mag)
        return Vector2D(0, 0)
    
    def dot(self, other) -> float:
        return self.x * other.x + self.y * other.y

@dataclass
class GameConfig:
    """Game configuration parameters"""
    # Screen dimensions
    screen_width: int = 800
    screen_height: int = 600
    
    # Ball parameters
    ball_size: int = 8
    ball_speed_initial: float = 300.0  # pixels per second
    ball_speed_max: float = 600.0
    ball_acceleration: float = 1.05  # speed multiplier per paddle hit
    
    # Paddle parameters
    paddle_width: int = 12
    paddle_height: int = 80
    paddle_speed: float = 400.0  # pixels per second
    paddle_margin: int = 50  # distance from screen edge
    
    # Game parameters
    max_score: int = 11
    serve_delay: float = 2.0  # seconds before serve
    fps: int = 60
    
    # Physics
    bounce_randomness: float = 0.1  # random angle variation on paddle hits
    wall_bounce_factor: float = 0.98  # slight energy loss on wall bounces

class Ball:
    """Ball entity with physics"""
    
    def __init__(self, config: GameConfig):
        self.config = config
        self.reset()
    
    def reset(self, serve_direction: int = 1):
        """Reset ball to center with random serve direction"""
        self.position = Vector2D(
            self.config.screen_width / 2,
            self.config.screen_height / 2
        )
        
        # Random serve angle between -30 and 30 degrees
        angle = random.uniform(-math.pi/6, math.pi/6)
        speed = self.config.ball_speed_initial
        
        self.velocity = Vector2D(
            speed * math.cos(angle) * serve_direction,
            speed * math.sin(angle)
        )
        
        self.speed = speed
        self.last_collision = CollisionType.NONE
    
    def update(self, dt: float) -> CollisionType:
        """Update ball position and handle wall collisions"""
        # Update position
        self.position = self.position + (self.velocity * dt)
        
        collision = CollisionType.NONE
        
        # Top/bottom wall collision
        if (self.position.y <= self.config.ball_size/2 or 
            self.position.y >= self.config.screen_height - self.config.ball_size/2):
            
            self.velocity.y *= -self.config.wall_bounce_factor
            
            # Clamp position
            if self.position.y <= self.config.ball_size/2:
                self.position.y = self.config.ball_size/2
            else:
                self.position.y = self.config.screen_height - self.config.ball_size/2
            
            collision = CollisionType.WALL
        
        return collision
    
    def check_goal(self) -> Optional[str]:
        """Check if ball scored a goal"""
        if self.position.x < 0:
            return "right"  # Right player scored
        elif self.position.x > self.config.screen_width:
            return "left"   # Left player scored
        return None
    
    def hit_paddle(self, paddle_y: float, paddle_height: float, paddle_side: str):
        """Handle paddle collision"""
        # Calculate hit position relative to paddle center (-1 to 1)
        paddle_center = paddle_y + paddle_height / 2
        hit_pos = (self.position.y - paddle_center) / (paddle_height / 2)
        hit_pos = max(-1, min(1, hit_pos))  # Clamp to [-1, 1]
        
        # Calculate new angle based on hit position
        max_angle = math.pi / 3  # 60 degrees maximum
        angle = hit_pos * max_angle
        
        # Add some randomness
        angle += random.uniform(-self.config.bounce_randomness, self.config.bounce_randomness)
        
        # Increase speed slightly
        self.speed = min(self.config.ball_speed_max, self.speed * self.config.ball_acceleration)
        
        # Set new velocity
        direction = 1 if paddle_side == "left" else -1
        self.velocity = Vector2D(
            self.speed * math.cos(angle) * direction,
            self.speed * math.sin(angle)
        )
        
        self.last_collision = CollisionType.PADDLE

class Paddle:
    """Paddle entity with movement"""
    
    def __init__(self, config: GameConfig, side: str):
        self.config = config
        self.side = side  # "left" or "right"
        
        # Position
        if side == "left":
            self.x = config.paddle_margin
        else:
            self.x = config.screen_width - config.paddle_margin - config.paddle_width
        
        self.y = config.screen_height / 2 - config.paddle_height / 2
        self.target_y = self.y
        
        # Movement
        self.velocity = 0.0
        self.max_speed = config.paddle_speed
    
    def update(self, dt: float):
        """Update paddle position"""
        # Smooth movement towards target
        if abs(self.target_y - self.y) > 1:
            direction = 1 if self.target_y > self.y else -1
            self.velocity = direction * self.max_speed
        else:
            self.velocity = 0
        
        # Update position
        self.y += self.velocity * dt
        
        # Clamp to screen bounds
        self.y = max(0, min(self.config.screen_height - self.config.paddle_height, self.y))
    
    def move_to(self, target_y: float):
        """Set target position for smooth movement"""
        self.target_y = max(0, min(self.config.screen_height - self.config.paddle_height, target_y))
    
    def move_up(self):
        """Move paddle up"""
        self.target_y = max(0, self.y - self.config.paddle_height)
    
    def move_down(self):
        """Move paddle down"""
        self.target_y = min(self.config.screen_height - self.config.paddle_height, 
                           self.y + self.config.paddle_height)
    
    def get_rect(self) -> Tuple[float, float, float, float]:
        """Get paddle rectangle (x, y, width, height)"""
        return (self.x, self.y, self.config.paddle_width, self.config.paddle_height)
    
    def check_collision(self, ball: Ball) -> bool:
        """Check collision with ball"""
        # Ball bounds
        ball_left = ball.position.x - ball.config.ball_size / 2
        ball_right = ball.position.x + ball.config.ball_size / 2
        ball_top = ball.position.y - ball.config.ball_size / 2
        ball_bottom = ball.position.y + ball.config.ball_size / 2
        
        # Paddle bounds
        paddle_left = self.x
        paddle_right = self.x + self.config.paddle_width
        paddle_top = self.y
        paddle_bottom = self.y + self.config.paddle_height
        
        # Check overlap
        return (ball_right > paddle_left and ball_left < paddle_right and
                ball_bottom > paddle_top and ball_top < paddle_bottom)

class PongEngine:
    """Main Pong game engine"""
    
    def __init__(self, config: GameConfig = None):
        self.config = config or GameConfig()
        
        # Game entities
        self.ball = Ball(self.config)
        self.left_paddle = Paddle(self.config, "left")
        self.right_paddle = Paddle(self.config, "right")
        
        # Game state
        self.state = GameState.SERVE
        self.score = {"left": 0, "right": 0}
        self.serve_side = random.choice(["left", "right"])
        self.serve_timer = 0.0
        
        # Match statistics
        self.rally_count = 0
        self.rally_start_time = 0.0
        self.match_start_time = time.time()
        self.total_rallies = 0
        self.longest_rally = 0
        
        # Game events (for UI feedback)
        self.events = []
        
        print(f"🏓 Pong Engine initialized")
        print(f"   Screen: {self.config.screen_width}x{self.config.screen_height}")
        print(f"   Ball speed: {self.config.ball_speed_initial} -> {self.config.ball_speed_max}")
        print(f"   Paddle speed: {self.config.paddle_speed}")
        print(f"   Target FPS: {self.config.fps}")
    
    def update(self, dt: float, left_input: float = 0, right_input: float = 0):
        """
        Update game state
        
        Args:
            dt: Delta time in seconds
            left_input: Left paddle input (-1 to 1)
            right_input: Right paddle input (-1 to 1)
        """
        self.events.clear()
        
        if self.state == GameState.SERVE:
            self._update_serve(dt)
        elif self.state == GameState.PLAYING:
            self._update_playing(dt, left_input, right_input)
        elif self.state == GameState.GAME_OVER:
            self._update_game_over(dt)
    
    def _update_serve(self, dt: float):
        """Update serve state"""
        self.serve_timer += dt
        
        if self.serve_timer >= self.config.serve_delay:
            self.state = GameState.PLAYING
            serve_direction = -1 if self.serve_side == "left" else 1
            self.ball.reset(serve_direction)
            self.rally_start_time = time.time()
            self.rally_count = 0
            
            self.events.append({"type": "serve", "side": self.serve_side})
    
    def _update_playing(self, dt: float, left_input: float, right_input: float):
        """Update playing state"""
        # Update paddles
        if left_input != 0:
            target_y = self.left_paddle.y + (left_input * self.config.paddle_speed * dt)
            self.left_paddle.move_to(target_y)
        
        if right_input != 0:
            target_y = self.right_paddle.y + (right_input * self.config.paddle_speed * dt)
            self.right_paddle.move_to(target_y)
        
        self.left_paddle.update(dt)
        self.right_paddle.update(dt)
        
        # Update ball
        collision = self.ball.update(dt)
        
        if collision == CollisionType.WALL:
            self.events.append({"type": "wall_hit", "position": (self.ball.position.x, self.ball.position.y)})
        
        # Check paddle collisions
        if self.left_paddle.check_collision(self.ball) and self.ball.velocity.x < 0:
            self.ball.hit_paddle(self.left_paddle.y, self.config.paddle_height, "left")
            self.rally_count += 1
            self.events.append({
                "type": "paddle_hit", 
                "side": "left", 
                "rally_count": self.rally_count,
                "ball_speed": self.ball.speed
            })
        
        elif self.right_paddle.check_collision(self.ball) and self.ball.velocity.x > 0:
            self.ball.hit_paddle(self.right_paddle.y, self.config.paddle_height, "right")
            self.rally_count += 1
            self.events.append({
                "type": "paddle_hit", 
                "side": "right", 
                "rally_count": self.rally_count,
                "ball_speed": self.ball.speed
            })
        
        # Check goals
        goal_side = self.ball.check_goal()
        if goal_side:
            self._handle_goal(goal_side)
    
    def _handle_goal(self, scoring_side: str):
        """Handle goal scoring"""
        self.score[scoring_side] += 1
        
        # Update rally statistics
        rally_time = time.time() - self.rally_start_time
        self.total_rallies += 1
        if self.rally_count > self.longest_rally:
            self.longest_rally = self.rally_count
        
        self.events.append({
            "type": "goal",
            "scoring_side": scoring_side,
            "rally_count": self.rally_count,
            "rally_time": rally_time,
            "score": self.score.copy()
        })
        
        # Check win condition
        if self.score[scoring_side] >= self.config.max_score:
            self.state = GameState.GAME_OVER
            self.events.append({
                "type": "game_over",
                "winner": scoring_side,
                "final_score": self.score.copy(),
                "match_time": time.time() - self.match_start_time
            })
        else:
            # Prepare for next serve
            self.state = GameState.SERVE
            self.serve_side = "left" if scoring_side == "right" else "right"  # Loser serves
            self.serve_timer = 0.0
    
    def _update_game_over(self, dt: float):
        """Update game over state"""
        pass  # Game is over, wait for reset
    
    def reset_game(self):
        """Reset game to initial state"""
        self.score = {"left": 0, "right": 0}
        self.state = GameState.SERVE
        self.serve_side = random.choice(["left", "right"])
        self.serve_timer = 0.0
        
        # Reset paddles
        self.left_paddle.y = self.config.screen_height / 2 - self.config.paddle_height / 2
        self.right_paddle.y = self.config.screen_height / 2 - self.config.paddle_height / 2
        self.left_paddle.target_y = self.left_paddle.y
        self.right_paddle.target_y = self.right_paddle.y
        
        # Reset ball
        self.ball.reset()
        
        # Reset statistics
        self.rally_count = 0
        self.total_rallies = 0
        self.longest_rally = 0
        self.match_start_time = time.time()
        
        self.events.append({"type": "game_reset"})
    
    def pause_game(self):
        """Pause the game"""
        if self.state == GameState.PLAYING:
            self.state = GameState.PAUSED
    
    def resume_game(self):
        """Resume the game"""
        if self.state == GameState.PAUSED:
            self.state = GameState.PLAYING
    
    def get_game_state(self) -> Dict[str, Any]:
        """Get current game state for rendering/AI"""
        return {
            "state": self.state,
            "score": self.score.copy(),
            "ball": {
                "x": self.ball.position.x,
                "y": self.ball.position.y,
                "vx": self.ball.velocity.x,
                "vy": self.ball.velocity.y,
                "speed": self.ball.speed,
                "size": self.config.ball_size
            },
            "left_paddle": {
                "x": self.left_paddle.x,
                "y": self.left_paddle.y,
                "width": self.config.paddle_width,
                "height": self.config.paddle_height,
                "velocity": self.left_paddle.velocity
            },
            "right_paddle": {
                "x": self.right_paddle.x,
                "y": self.right_paddle.y,
                "width": self.config.paddle_width,
                "height": self.config.paddle_height,
                "velocity": self.right_paddle.velocity
            },
            "rally_count": self.rally_count,
            "serve_side": self.serve_side,
            "serve_timer": self.serve_timer,
            "events": self.events.copy()
        }
    
    def get_match_stats(self) -> Dict[str, Any]:
        """Get match statistics"""
        match_time = time.time() - self.match_start_time
        
        return {
            "match_time": match_time,
            "total_rallies": self.total_rallies,
            "longest_rally": self.longest_rally,
            "current_rally": self.rally_count,
            "score": self.score.copy(),
            "average_rally_length": self.total_rallies / max(1, sum(self.score.values())),
            "points_played": sum(self.score.values())
        }
    
    def get_ai_observation(self) -> Tuple[float, float, float, float, float]:
        """
        Get observation for AI agent (normalized to [-1, 1])
        Returns: (ball_x, ball_y, ball_vx, ball_vy, paddle_y)
        """
        # Normalize positions to [-1, 1]
        ball_x = (2 * self.ball.position.x / self.config.screen_width) - 1
        ball_y = (2 * self.ball.position.y / self.config.screen_height) - 1
        
        # Normalize velocities
        ball_vx = self.ball.velocity.x / self.config.ball_speed_max
        ball_vy = self.ball.velocity.y / self.config.ball_speed_max
        
        # Normalize right paddle position (AI paddle)
        paddle_y = (2 * (self.right_paddle.y + self.config.paddle_height/2) / self.config.screen_height) - 1
        
        return (ball_x, ball_y, ball_vx, ball_vy, paddle_y)


def test_pong_engine():
    """Test Pong engine functionality"""
    print("Testing Pong Engine...")
    
    try:
        # Create game with test config
        config = GameConfig(
            screen_width=400,
            screen_height=300,
            ball_speed_initial=100,
            fps=60
        )
        
        game = PongEngine(config)
        print("✓ Pong engine created")
        
        # Test game state
        state = game.get_game_state()
        print(f"✓ Initial state: {state['state']}")
        print(f"✓ Ball position: ({state['ball']['x']:.1f}, {state['ball']['y']:.1f})")
        
        # Test updates
        dt = 1.0 / 60.0  # 60 FPS
        
        for i in range(120):  # 2 seconds at 60 FPS
            # Simulate some paddle input
            left_input = 0.5 if i % 30 < 15 else -0.5
            right_input = -0.3 if i % 40 < 20 else 0.3
            
            game.update(dt, left_input, right_input)
            
            # Check for events
            state = game.get_game_state()
            if state['events']:
                for event in state['events']:
                    print(f"✓ Event: {event['type']}")
        
        # Test AI observation
        obs = game.get_ai_observation()
        print(f"✓ AI observation: {obs}")
        
        # Test match statistics
        stats = game.get_match_stats()
        print(f"✓ Match stats: {stats['total_rallies']} rallies")
        
        # Test reset
        game.reset_game()
        print("✓ Game reset successful")
        
        print("✅ Pong engine test completed successfully!")
        return True
        
    except Exception as e:
        print(f"❌ Pong engine test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    print("🏓 Pong Engine Implementation Test")
    print("=" * 50)
    
    success = test_pong_engine()
    
    if success:
        print("\n🎉 Pong Engine implementation completed successfully!")
    else:
        print("\n❌ Pong Engine implementation has issues.")