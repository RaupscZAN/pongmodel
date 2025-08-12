#!/usr/bin/env python3
"""
Human vs AI Pong Game Interface
Interactive Pygame-based Pong game where humans can play against trained AI agents
"""

import sys
import time
import math
import pygame
import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional, Tuple
from enum import Enum

from pong_engine import PongEngine, GameConfig, GameState
from ai_opponent import AIOpponentManager, Difficulty
from match_tracker import MatchTracker

# Initialize Pygame
pygame.init()

class GameMode(Enum):
    MENU = "menu"
    PLAYING = "playing"
    PAUSED = "paused"
    GAME_OVER = "game_over"
    SETTINGS = "settings"

class Colors:
    """Game color palette"""
    BLACK = (0, 0, 0)
    WHITE = (255, 255, 255)
    GREEN = (0, 255, 0)
    RED = (255, 0, 0)
    BLUE = (0, 0, 255)
    YELLOW = (255, 255, 0)
    CYAN = (0, 255, 255)
    MAGENTA = (255, 0, 255)
    
    # Pong-specific colors
    PADDLE = (255, 255, 255)
    BALL = (255, 255, 255)
    BACKGROUND = (0, 0, 0)
    UI_TEXT = (255, 255, 255)
    UI_HIGHLIGHT = (0, 255, 0)
    UI_SECONDARY = (128, 128, 128)
    
    # Glow effects
    PADDLE_GLOW = (0, 255, 255)
    BALL_GLOW = (255, 255, 0)

class HumanVsAIGame:
    """
    Main game class for Human vs AI Pong
    Handles rendering, input, game loop, and UI
    """
    
    def __init__(self, fullscreen: bool = False):
        # Display setup
        self.fullscreen = fullscreen
        
        if fullscreen:
            self.screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
            self.screen_width = self.screen.get_width()
            self.screen_height = self.screen.get_height()
        else:
            self.screen_width = 1024
            self.screen_height = 768
            self.screen = pygame.display.set_mode((self.screen_width, self.screen_height))
        
        pygame.display.set_caption("Human vs AI Pong")
        
        # Game configuration
        self.game_config = GameConfig(
            screen_width=self.screen_width,
            screen_height=self.screen_height,
            fps=60
        )
        
        # Game components
        self.pong_engine = PongEngine(self.game_config)
        self.ai_manager = AIOpponentManager("models")
        self.match_tracker = MatchTracker("stats")
        
        # Game state
        self.mode = GameMode.MENU
        self.clock = pygame.time.Clock()
        self.running = True
        self.dt = 0.016  # 60 FPS
        
        # Input handling
        self.keys_pressed = set()
        self.human_input = 0.0
        self.input_smoothing = 0.8
        
        # UI elements
        self.fonts = self._setup_fonts()
        self.menu_selection = 0
        self.menu_options = ["Start Game", "Select Difficulty", "View Stats", "Settings", "Quit"]
        
        # Current game session
        self.current_difficulty = Difficulty.BEGINNER
        self.current_opponent = None
        
        # Visual effects
        self.ball_trail = []
        self.paddle_glow_intensity = 0.0
        self.screen_shake = 0.0
        
        # Performance tracking
        self.frame_count = 0
        self.last_fps_time = time.time()
        self.current_fps = 60
        
        print(f"🎮 Human vs AI Pong initialized")
        print(f"   Screen: {self.screen_width}x{self.screen_height}")
        print(f"   Fullscreen: {fullscreen}")
        
        # Try to load a default AI opponent
        try:
            self.ai_manager.set_current_opponent(self.current_difficulty)
            self.current_opponent = self.ai_manager.get_current_opponent()
            print(f"✓ Default AI opponent loaded: {self.current_opponent.config.name}")
        except Exception as e:
            print(f"⚠️  No AI models found: {e}")
    
    def _setup_fonts(self) -> Dict[str, pygame.font.Font]:
        """Setup game fonts"""
        try:
            fonts = {
                "large": pygame.font.Font(None, 48),
                "medium": pygame.font.Font(None, 32),
                "small": pygame.font.Font(None, 24),
                "score": pygame.font.Font(None, 72),
                "title": pygame.font.Font(None, 64)
            }
        except:
            # Fallback to default font
            fonts = {
                "large": pygame.font.Font(None, 48),
                "medium": pygame.font.Font(None, 32),
                "small": pygame.font.Font(None, 24),
                "score": pygame.font.Font(None, 72),
                "title": pygame.font.Font(None, 64)
            }
        
        return fonts
    
    def handle_events(self):
        """Handle pygame events"""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            
            elif event.type == pygame.KEYDOWN:
                self.keys_pressed.add(event.key)
                self._handle_keydown(event.key)
            
            elif event.type == pygame.KEYUP:
                self.keys_pressed.discard(event.key)
    
    def _handle_keydown(self, key: int):
        """Handle specific key presses"""
        if self.mode == GameMode.MENU:
            if key == pygame.K_UP or key == pygame.K_w:
                self.menu_selection = (self.menu_selection - 1) % len(self.menu_options)
            elif key == pygame.K_DOWN or key == pygame.K_s:
                self.menu_selection = (self.menu_selection + 1) % len(self.menu_options)
            elif key == pygame.K_RETURN or key == pygame.K_SPACE:
                self._handle_menu_selection()
        
        elif self.mode == GameMode.PLAYING:
            if key == pygame.K_ESCAPE:
                self.mode = GameMode.PAUSED
            elif key == pygame.K_r:
                self._restart_game()
        
        elif self.mode == GameMode.PAUSED:
            if key == pygame.K_ESCAPE or key == pygame.K_SPACE:
                self.mode = GameMode.PLAYING
            elif key == pygame.K_r:
                self._restart_game()
            elif key == pygame.K_q:
                self.mode = GameMode.MENU
        
        elif self.mode == GameMode.GAME_OVER:
            if key == pygame.K_SPACE or key == pygame.K_RETURN:
                self._restart_game()
            elif key == pygame.K_q or key == pygame.K_ESCAPE:
                self.mode = GameMode.MENU
        
        # Global keys
        if key == pygame.K_F11:
            self._toggle_fullscreen()
        elif key == pygame.K_F1:
            self._show_help()
    
    def _handle_menu_selection(self):
        """Handle menu option selection"""
        selected = self.menu_options[self.menu_selection]
        
        if selected == "Start Game":
            self._start_new_game()
        elif selected == "Select Difficulty":
            self._show_difficulty_menu()
        elif selected == "View Stats":
            self._show_stats()
        elif selected == "Settings":
            self._show_settings()
        elif selected == "Quit":
            self.running = False
    
    def _start_new_game(self):
        """Start a new game"""
        self.pong_engine.reset_game()
        self.mode = GameMode.PLAYING
        
        # Start match tracking
        if self.current_opponent:
            self.match_tracker.start_match(self.current_difficulty)
            print(f"🏓 Starting match against {self.current_opponent.config.name}")
    
    def _restart_game(self):
        """Restart current game"""
        self.pong_engine.reset_game()
        self.mode = GameMode.PLAYING
        
        # Restart match tracking
        if self.current_opponent:
            self.match_tracker.start_match(self.current_difficulty)
    
    def _show_difficulty_menu(self):
        """Show difficulty selection (placeholder)"""
        # Cycle through difficulties for now
        difficulties = list(Difficulty)
        current_index = difficulties.index(self.current_difficulty)
        next_index = (current_index + 1) % len(difficulties)
        self.current_difficulty = difficulties[next_index]
        
        # Load new opponent
        try:
            self.ai_manager.set_current_opponent(self.current_difficulty)
            self.current_opponent = self.ai_manager.get_current_opponent()
            print(f"🤖 Switched to: {self.current_opponent.config.name}")
        except Exception as e:
            print(f"⚠️  Could not load {self.current_difficulty.value}: {e}")
    
    def update_input(self):
        """Update human player input"""
        target_input = 0.0
        
        # Keyboard controls
        if pygame.K_w in self.keys_pressed or pygame.K_UP in self.keys_pressed:
            target_input = -1.0
        elif pygame.K_s in self.keys_pressed or pygame.K_DOWN in self.keys_pressed:
            target_input = 1.0
        
        # Mouse controls (optional)
        if pygame.mouse.get_pressed()[0]:  # Left mouse button
            mouse_y = pygame.mouse.get_pos()[1]
            normalized_y = (mouse_y / self.screen_height) * 2 - 1  # -1 to 1
            target_input = normalized_y
        
        # Smooth input
        self.human_input = (self.human_input * self.input_smoothing + 
                           target_input * (1 - self.input_smoothing))
    
    def update_game(self):
        """Update game logic"""
        if self.mode != GameMode.PLAYING:
            return
        
        # Get AI input
        ai_input = 0.0
        if self.current_opponent:
            game_state = self.pong_engine.get_game_state()
            ai_input = self.current_opponent.get_action(game_state, time.time())
        
        # Update pong engine
        self.pong_engine.update(self.dt, self.human_input, ai_input)
        
        # Check for game events
        game_state = self.pong_engine.get_game_state()
        
        for event in game_state["events"]:
            self._handle_game_event(event)
        
        # Check for game over
        if game_state["state"] == GameState.GAME_OVER:
            self._handle_game_over(game_state)
        
        # Update visual effects
        self._update_visual_effects(game_state)
    
    def _handle_game_event(self, event: Dict[str, Any]):
        """Handle game events for effects and statistics"""
        if event["type"] == "paddle_hit":
            # Add screen shake
            self.screen_shake = 0.3
            
            # Record statistics
            if event["side"] == "left":  # Human player
                # Simple reaction time estimate
                reaction_time = 150  # Placeholder - would need real measurement
                ball_speed = event.get("ball_speed", 0)
                self.match_tracker.record_paddle_hit("human", reaction_time, ball_speed)
            else:  # AI player
                if self.current_opponent:
                    ai_stats = self.current_opponent.get_performance_stats()
                    avg_reaction = ai_stats["reaction_times"]["recent_average"]
                    ball_speed = event.get("ball_speed", 0)
                    self.match_tracker.record_paddle_hit("ai", avg_reaction, ball_speed)
        
        elif event["type"] == "goal":
            # Add to ball trail for effect
            ball_pos = (game_state["ball"]["x"], game_state["ball"]["y"]) if "game_state" in locals() else (400, 300)
            self.ball_trail.append(ball_pos)
            
            # Record rally end
            rally_count = event.get("rally_count", 0)
            self.match_tracker.record_rally_end(rally_count)
            
            # Update score in tracker
            score = event.get("score", {"left": 0, "right": 0})
            self.match_tracker.record_score(score["left"], score["right"])
        
        elif event["type"] == "wall_hit":
            self.screen_shake = 0.1
    
    def _handle_game_over(self, game_state: Dict[str, Any]):
        """Handle game over"""
        self.mode = GameMode.GAME_OVER
        
        # Determine winner and end match tracking
        score = game_state["score"]
        if score["left"] > score["right"]:
            winner = "human"
        else:
            winner = "ai"
        
        self.match_tracker.end_match(winner, score["left"], score["right"])
        
        print(f"🏁 Game Over: {winner} won {score['left']}-{score['right']}")
    
    def _update_visual_effects(self, game_state: Dict[str, Any]):
        """Update visual effects"""
        # Update ball trail
        ball_pos = (game_state["ball"]["x"], game_state["ball"]["y"])
        self.ball_trail.append(ball_pos)
        
        # Limit trail length
        if len(self.ball_trail) > 10:
            self.ball_trail.pop(0)
        
        # Decay screen shake
        self.screen_shake *= 0.9
        
        # Update paddle glow based on ball proximity
        left_paddle = game_state["left_paddle"]
        ball = game_state["ball"]
        
        distance = abs(ball["x"] - (left_paddle["x"] + left_paddle["width"]))
        proximity = max(0, 1 - distance / 200)  # Glow when ball is close
        self.paddle_glow_intensity = proximity
    
    def render(self):
        """Main render function"""
        # Clear screen with possible shake effect
        shake_x = int(np.random.uniform(-self.screen_shake * 10, self.screen_shake * 10))
        shake_y = int(np.random.uniform(-self.screen_shake * 10, self.screen_shake * 10))
        
        self.screen.fill(Colors.BACKGROUND)
        
        if self.mode == GameMode.MENU:
            self._render_menu()
        elif self.mode == GameMode.PLAYING:
            self._render_game(shake_x, shake_y)
            self._render_hud()
        elif self.mode == GameMode.PAUSED:
            self._render_game(shake_x, shake_y)
            self._render_pause_overlay()
        elif self.mode == GameMode.GAME_OVER:
            self._render_game(shake_x, shake_y)
            self._render_game_over_overlay()
        
        # Render FPS counter
        self._render_fps()
        
        pygame.display.flip()
    
    def _render_menu(self):
        """Render main menu"""
        # Title
        title = self.fonts["title"].render("HUMAN vs AI PONG", True, Colors.WHITE)
        title_rect = title.get_rect(center=(self.screen_width // 2, self.screen_height // 4))
        self.screen.blit(title, title_rect)
        
        # Current AI info
        if self.current_opponent:
            ai_info = f"Current AI: {self.current_opponent.config.name}"
            ai_text = self.fonts["small"].render(ai_info, True, Colors.UI_SECONDARY)
            ai_rect = ai_text.get_rect(center=(self.screen_width // 2, self.screen_height // 3))
            self.screen.blit(ai_text, ai_rect)
        
        # Menu options
        start_y = self.screen_height // 2
        
        for i, option in enumerate(self.menu_options):
            color = Colors.UI_HIGHLIGHT if i == self.menu_selection else Colors.UI_TEXT
            text = self.fonts["medium"].render(option, True, color)
            text_rect = text.get_rect(center=(self.screen_width // 2, start_y + i * 50))
            self.screen.blit(text, text_rect)
        
        # Instructions
        instructions = [
            "Use W/S or Arrow Keys to navigate",
            "Press ENTER to select",
            "F11 for fullscreen"
        ]
        
        for i, instruction in enumerate(instructions):
            text = self.fonts["small"].render(instruction, True, Colors.UI_SECONDARY)
            text_rect = text.get_rect(center=(self.screen_width // 2, self.screen_height - 100 + i * 25))
            self.screen.blit(text, text_rect)
    
    def _render_game(self, shake_x: int = 0, shake_y: int = 0):
        """Render main game"""
        game_state = self.pong_engine.get_game_state()
        
        # Render center line
        for y in range(0, self.screen_height, 20):
            pygame.draw.rect(self.screen, Colors.WHITE, 
                           (self.screen_width // 2 - 2 + shake_x, y + shake_y, 4, 10))
        
        # Render ball trail
        for i, pos in enumerate(self.ball_trail):
            alpha = (i / len(self.ball_trail)) * 128
            trail_color = (*Colors.BALL_GLOW, int(alpha))
            # Note: pygame doesn't support alpha directly, this is simplified
            pygame.draw.circle(self.screen, Colors.BALL_GLOW, 
                             (int(pos[0] + shake_x), int(pos[1] + shake_y)), 3)
        
        # Render ball
        ball = game_state["ball"]
        ball_rect = pygame.Rect(
            ball["x"] - ball["size"] // 2 + shake_x,
            ball["y"] - ball["size"] // 2 + shake_y,
            ball["size"],
            ball["size"]
        )
        pygame.draw.rect(self.screen, Colors.BALL, ball_rect)
        
        # Render paddles with glow effect
        left_paddle = game_state["left_paddle"]
        right_paddle = game_state["right_paddle"]
        
        # Left paddle (human) with glow
        if self.paddle_glow_intensity > 0:
            glow_size = int(self.paddle_glow_intensity * 5)
            glow_rect = pygame.Rect(
                left_paddle["x"] - glow_size + shake_x,
                left_paddle["y"] - glow_size + shake_y,
                left_paddle["width"] + glow_size * 2,
                left_paddle["height"] + glow_size * 2
            )
            pygame.draw.rect(self.screen, Colors.PADDLE_GLOW, glow_rect)
        
        paddle_rect = pygame.Rect(
            left_paddle["x"] + shake_x, left_paddle["y"] + shake_y,
            left_paddle["width"], left_paddle["height"]
        )
        pygame.draw.rect(self.screen, Colors.PADDLE, paddle_rect)
        
        # Right paddle (AI)
        paddle_rect = pygame.Rect(
            right_paddle["x"] + shake_x, right_paddle["y"] + shake_y,
            right_paddle["width"], right_paddle["height"]
        )
        pygame.draw.rect(self.screen, Colors.PADDLE, paddle_rect)
    
    def _render_hud(self):
        """Render game HUD"""
        game_state = self.pong_engine.get_game_state()
        
        # Score
        score = game_state["score"]
        score_text = f"{score['left']} - {score['right']}"
        score_surface = self.fonts["score"].render(score_text, True, Colors.WHITE)
        score_rect = score_surface.get_rect(center=(self.screen_width // 2, 50))
        self.screen.blit(score_surface, score_rect)
        
        # Player labels
        human_label = self.fonts["small"].render("HUMAN", True, Colors.GREEN)
        ai_label = self.fonts["small"].render(f"AI ({self.current_difficulty.value.upper()})", True, Colors.RED)
        
        self.screen.blit(human_label, (50, 30))
        self.screen.blit(ai_label, (self.screen_width - 150, 30))
        
        # Rally counter
        rally_text = f"Rally: {game_state['rally_count']}"
        rally_surface = self.fonts["small"].render(rally_text, True, Colors.WHITE)
        self.screen.blit(rally_surface, (50, self.screen_height - 50))
        
        # Ball speed
        ball_speed = int(game_state["ball"]["speed"])
        speed_text = f"Speed: {ball_speed}"
        speed_surface = self.fonts["small"].render(speed_text, True, Colors.WHITE)
        self.screen.blit(speed_surface, (self.screen_width - 150, self.screen_height - 50))
        
        # Serve timer
        if game_state["state"] == GameState.SERVE:
            serve_time = self.game_config.serve_delay - game_state["serve_timer"]
            if serve_time > 0:
                serve_text = f"Serve in: {serve_time:.1f}"
                serve_surface = self.fonts["medium"].render(serve_text, True, Colors.YELLOW)
                serve_rect = serve_surface.get_rect(center=(self.screen_width // 2, self.screen_height // 2))
                self.screen.blit(serve_surface, serve_rect)
    
    def _render_pause_overlay(self):
        """Render pause overlay"""
        # Semi-transparent overlay
        overlay = pygame.Surface((self.screen_width, self.screen_height))
        overlay.set_alpha(128)
        overlay.fill(Colors.BLACK)
        self.screen.blit(overlay, (0, 0))
        
        # Pause text
        pause_text = self.fonts["large"].render("PAUSED", True, Colors.WHITE)
        pause_rect = pause_text.get_rect(center=(self.screen_width // 2, self.screen_height // 2))
        self.screen.blit(pause_text, pause_rect)
        
        # Instructions
        instructions = [
            "ESC or SPACE to resume",
            "R to restart",
            "Q to quit to menu"
        ]
        
        for i, instruction in enumerate(instructions):
            text = self.fonts["small"].render(instruction, True, Colors.UI_SECONDARY)
            text_rect = text.get_rect(center=(self.screen_width // 2, self.screen_height // 2 + 60 + i * 30))
            self.screen.blit(text, text_rect)
    
    def _render_game_over_overlay(self):
        """Render game over overlay"""
        game_state = self.pong_engine.get_game_state()
        score = game_state["score"]
        
        # Semi-transparent overlay
        overlay = pygame.Surface((self.screen_width, self.screen_height))
        overlay.set_alpha(128)
        overlay.fill(Colors.BLACK)
        self.screen.blit(overlay, (0, 0))
        
        # Winner announcement
        if score["left"] > score["right"]:
            winner_text = "YOU WIN!"
            winner_color = Colors.GREEN
        else:
            winner_text = "AI WINS!"
            winner_color = Colors.RED
        
        winner_surface = self.fonts["large"].render(winner_text, True, winner_color)
        winner_rect = winner_surface.get_rect(center=(self.screen_width // 2, self.screen_height // 2 - 50))
        self.screen.blit(winner_surface, winner_rect)
        
        # Final score
        final_score = f"Final Score: {score['left']} - {score['right']}"
        score_surface = self.fonts["medium"].render(final_score, True, Colors.WHITE)
        score_rect = score_surface.get_rect(center=(self.screen_width // 2, self.screen_height // 2))
        self.screen.blit(score_surface, score_rect)
        
        # Match stats
        match_stats = self.pong_engine.get_match_stats()
        stats_text = f"Rallies: {match_stats['total_rallies']} | Longest: {match_stats['longest_rally']}"
        stats_surface = self.fonts["small"].render(stats_text, True, Colors.UI_SECONDARY)
        stats_rect = stats_surface.get_rect(center=(self.screen_width // 2, self.screen_height // 2 + 30))
        self.screen.blit(stats_surface, stats_rect)
        
        # Instructions
        instructions = [
            "SPACE to play again",
            "Q to quit to menu"
        ]
        
        for i, instruction in enumerate(instructions):
            text = self.fonts["small"].render(instruction, True, Colors.UI_SECONDARY)
            text_rect = text.get_rect(center=(self.screen_width // 2, self.screen_height // 2 + 80 + i * 25))
            self.screen.blit(text, text_rect)
    
    def _render_fps(self):
        """Render FPS counter"""
        fps_text = f"FPS: {self.current_fps}"
        fps_surface = self.fonts["small"].render(fps_text, True, Colors.UI_SECONDARY)
        self.screen.blit(fps_surface, (10, 10))
    
    def _toggle_fullscreen(self):
        """Toggle fullscreen mode"""
        self.fullscreen = not self.fullscreen
        
        if self.fullscreen:
            self.screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
        else:
            self.screen = pygame.display.set_mode((1024, 768))
        
        # Update game config
        self.screen_width = self.screen.get_width()
        self.screen_height = self.screen.get_height()
        self.game_config.screen_width = self.screen_width
        self.game_config.screen_height = self.screen_height
        
        # Recreate pong engine with new dimensions
        self.pong_engine = PongEngine(self.game_config)
    
    def _show_help(self):
        """Show help information (placeholder)"""
        print("🎮 Help: W/S or Arrow keys to move, ESC to pause, F11 for fullscreen")
    
    def _show_stats(self):
        """Show statistics (placeholder)"""
        self.match_tracker.print_session_summary()
    
    def _show_settings(self):
        """Show settings menu (placeholder)"""
        print("⚙️  Settings menu - not implemented yet")
    
    def update_fps(self):
        """Update FPS calculation"""
        self.frame_count += 1
        current_time = time.time()
        
        if current_time - self.last_fps_time >= 1.0:  # Update every second
            self.current_fps = int(self.frame_count / (current_time - self.last_fps_time))
            self.frame_count = 0
            self.last_fps_time = current_time
    
    def run(self):
        """Main game loop"""
        print("🚀 Starting Human vs AI Pong game loop...")
        
        while self.running:
            # Calculate delta time
            self.dt = self.clock.tick(self.game_config.fps) / 1000.0
            
            # Handle events
            self.handle_events()
            
            # Update input
            self.update_input()
            
            # Update game
            self.update_game()
            
            # Render
            self.render()
            
            # Update FPS
            self.update_fps()
        
        print("👋 Game loop ended")
        self._cleanup()
    
    def _cleanup(self):
        """Cleanup resources"""
        # Save any pending statistics
        if self.match_tracker.current_match is not None:
            self.match_tracker.end_match("unknown")
        
        self.match_tracker.print_session_summary()
        
        pygame.quit()
        print("🧹 Cleanup completed")


def main():
    """Main entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Human vs AI Pong Game")
    parser.add_argument("--fullscreen", action="store_true", help="Start in fullscreen mode")
    parser.add_argument("--difficulty", choices=["beginner", "intermediate", "expert", "impossible"],
                       default="beginner", help="AI difficulty level")
    
    args = parser.parse_args()
    
    try:
        # Create and run game
        game = HumanVsAIGame(fullscreen=args.fullscreen)
        
        # Set initial difficulty
        difficulty_map = {
            "beginner": Difficulty.BEGINNER,
            "intermediate": Difficulty.INTERMEDIATE,
            "expert": Difficulty.EXPERT,
            "impossible": Difficulty.IMPOSSIBLE
        }
        
        game.current_difficulty = difficulty_map[args.difficulty]
        
        # Run game
        game.run()
        
        return 0
        
    except KeyboardInterrupt:
        print("\n👋 Game interrupted by user")
        return 0
    except Exception as e:
        print(f"❌ Game failed: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)