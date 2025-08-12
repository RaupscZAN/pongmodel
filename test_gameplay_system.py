#!/usr/bin/env python3
"""
Comprehensive test script for the Human vs AI gameplay system
Tests all components integration without requiring full pygame
"""

import sys
import os
import tempfile
import shutil
from pathlib import Path

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

class GameplaySystemTester:
    """Test the complete gameplay system integration"""
    
    def __init__(self):
        self.test_results = {}
        self.temp_dir = None
        
    def setup_test_environment(self):
        """Setup isolated test environment"""
        print("🔧 Setting up gameplay test environment...")
        
        # Create temporary directory for test outputs
        self.temp_dir = Path(tempfile.mkdtemp(prefix="gameplay_test_"))
        print(f"✓ Test directory: {self.temp_dir}")
        
        return True
    
    def test_pong_engine(self):
        """Test Pong physics engine"""
        print("\n1. Testing Pong Engine...")
        
        try:
            from pong_engine import PongEngine, GameConfig, GameState
            
            # Create game engine
            config = GameConfig(screen_width=800, screen_height=600)
            engine = PongEngine(config)
            
            print("✓ Pong Engine created")
            
            # Test game state
            state = engine.get_game_state()
            print(f"✓ Initial state: {state['state']}")
            
            # Test game updates
            for i in range(100):
                engine.update(1/60.0, 0.5 if i % 20 < 10 else -0.5, 0.3)
                
                # Check for events
                state = engine.get_game_state()
                if state['events']:
                    print(f"✓ Game event: {state['events'][0]['type']}")
                    break
            
            # Test AI observation
            obs = engine.get_ai_observation()
            print(f"✓ AI observation: {len(obs)} values")
            
            self.test_results['pong_engine'] = True
            return True
            
        except Exception as e:
            print(f"❌ Pong Engine test failed: {e}")
            self.test_results['pong_engine'] = False
            return False
    
    def test_ai_opponent(self):
        """Test AI opponent system"""
        print("\n2. Testing AI Opponent...")
        
        try:
            from ai_opponent import AIOpponentManager, Difficulty
            from pong_engine import GameState
            
            # Create AI manager
            manager = AIOpponentManager(str(self.temp_dir / "test_models"))
            print("✓ AI Opponent Manager created")
            
            # Test opponent creation (Perfect AI doesn't need models)
            manager.set_current_opponent(Difficulty.IMPOSSIBLE)
            opponent = manager.get_current_opponent()
            
            if opponent:
                print(f"✓ AI Opponent created: {opponent.config.name}")
                
                # Test AI action
                test_game_state = {
                    "state": GameState.PLAYING,
                    "ball": {"x": 400, "y": 300, "vx": 200, "vy": 100, "speed": 250},
                    "right_paddle": {"x": 750, "y": 250, "width": 12, "height": 80, "velocity": 0}
                }
                
                import time
                action = opponent.get_action(test_game_state, time.time())
                print(f"✓ AI action: {action:.2f}")
                
                # Test opponent info
                info = opponent.get_info()
                print(f"✓ AI info: {info['decisions_made']} decisions made")
            
            self.test_results['ai_opponent'] = True
            return True
            
        except Exception as e:
            print(f"❌ AI Opponent test failed: {e}")
            self.test_results['ai_opponent'] = False
            return False
    
    def test_match_tracker(self):
        """Test match statistics tracking"""
        print("\n3. Testing Match Tracker...")
        
        try:
            from match_tracker import MatchTracker
            from ai_opponent import Difficulty
            
            # Create tracker
            tracker = MatchTracker(str(self.temp_dir / "test_stats"))
            print("✓ Match Tracker created")
            
            # Test match flow
            tracker.start_match(Difficulty.BEGINNER)
            print("✓ Match started")
            
            # Simulate match events
            for i in range(10):
                tracker.record_paddle_hit("human", 150 + i*5, 300 + i*10)
                if i % 3 == 0:
                    tracker.record_rally_end(5 + i)
            
            tracker.record_score(8, 5)
            tracker.end_match("human", 11, 7)
            print("✓ Match completed")
            
            # Test statistics
            session_stats = tracker.get_session_stats()
            print(f"✓ Session stats: {session_stats['matches_played']} matches")
            
            achievements = tracker.get_achievements()
            print(f"✓ Achievements: {len(achievements['unlocked'])} unlocked")
            
            self.test_results['match_tracker'] = True
            return True
            
        except Exception as e:
            print(f"❌ Match Tracker test failed: {e}")
            self.test_results['match_tracker'] = False
            return False
    
    def test_tournament_system(self):
        """Test tournament system"""
        print("\n4. Testing Tournament System...")
        
        try:
            from tournament import TournamentManager
            from match_tracker import MatchTracker, MatchResult
            from datetime import datetime
            
            # Create tournament manager
            tournament_manager = TournamentManager(str(self.temp_dir / "test_tournaments"))
            print("✓ Tournament Manager created")
            
            # Get available tournaments
            tournaments = tournament_manager.get_available_tournaments()
            print(f"✓ Available tournaments: {len(tournaments)}")
            
            if tournaments:
                # Start tournament
                match_tracker = MatchTracker(str(self.temp_dir / "test_stats"))
                tournament_id = tournament_manager.start_tournament(tournaments[0], match_tracker)
                print(f"✓ Tournament started: {tournament_id[:8]}...")
                
                # Simulate match result
                match_result = MatchResult(
                    timestamp=datetime.now().isoformat(),
                    duration=120.0,
                    human_score=11,
                    ai_score=3,
                    ai_difficulty="beginner",
                    winner="human",
                    total_rallies=25,
                    longest_rally=8,
                    average_rally_length=4.2,
                    human_reaction_times=[150, 160, 140],
                    ai_reaction_times=[80, 85, 75],
                    ball_speeds=[300, 350, 400],
                    rally_lengths=[4, 6, 8, 3, 5]
                )
                
                tournament_manager.record_match_result(match_result)
                print("✓ Tournament match recorded")
                
                # Check status
                status = tournament_manager.get_tournament_status()
                print(f"✓ Tournament status: {status['progress']:.1f}% complete")
            
            self.test_results['tournament'] = True
            return True
            
        except Exception as e:
            print(f"❌ Tournament test failed: {e}")
            self.test_results['tournament'] = False
            return False
    
    def test_replay_system(self):
        """Test replay recording system"""
        print("\n5. Testing Replay System...")
        
        try:
            from replay_manager import ReplayRecorder, ReplayViewer
            import time
            import numpy as np
            
            # Create replay recorder (disable video for testing)
            recorder = ReplayRecorder(str(self.temp_dir / "test_replays"), max_fps=10)
            recorder.capture_video = False  # Disable video capture for testing
            print("✓ Replay Recorder created")
            
            # Start recording
            recorder.start_recording("beginner", {"test_replay": True})
            print("✓ Recording started")
            
            # Simulate game frames
            for i in range(30):  # 3 seconds at 10 FPS
                game_state = {
                    "ball": {
                        "x": 400 + i * 5,
                        "y": 300 + np.sin(i * 0.1) * 50,
                        "vx": 100 + i,
                        "vy": 50
                    },
                    "left_paddle": {"y": 250 + i * 2},
                    "right_paddle": {"y": 250 - i * 1},
                    "score": {"left": 0, "right": 0},
                    "rally_count": i // 10,
                    "events": []
                }
                
                recorder.record_frame(game_state, np.sin(i * 0.2), np.cos(i * 0.15), None)
                time.sleep(0.01)  # Small delay
            
            # Stop recording
            replay_path = recorder.stop_recording((5, 3), "human")
            print(f"✓ Replay saved: {Path(replay_path).name}")
            
            # Test viewer
            viewer = ReplayViewer(str(self.temp_dir / "test_replays"))
            replays = viewer.get_available_replays()
            
            if replays:
                replay_data = viewer.load_replay(replays[0].replay_id)
                print("✓ Replay loaded")
                
                analysis = viewer.analyze_replay(replay_data)
                print(f"✓ Replay analysis: {len(analysis)} categories")
            
            self.test_results['replay_system'] = True
            return True
            
        except Exception as e:
            print(f"❌ Replay System test failed: {e}")
            self.test_results['replay_system'] = False
            return False
    
    def test_pygame_imports(self):
        """Test pygame import and basic setup (without display)"""
        print("\n6. Testing Pygame Dependencies...")
        
        try:
            # Test pygame import
            import pygame
            print("✓ Pygame imported successfully")
            
            # Test pygame initialization (without display)
            pygame.init()
            print("✓ Pygame initialized")
            
            # Test font system
            font = pygame.font.Font(None, 24)
            text_surface = font.render("Test", True, (255, 255, 255))
            print("✓ Font system working")
            
            pygame.quit()
            print("✓ Pygame cleanup completed")
            
            self.test_results['pygame_deps'] = True
            return True
            
        except Exception as e:
            print(f"❌ Pygame test failed: {e}")
            self.test_results['pygame_deps'] = False
            return False
    
    def test_integration(self):
        """Test integration between all components"""
        print("\n7. Testing System Integration...")
        
        try:
            from pong_engine import PongEngine, GameConfig
            from ai_opponent import AIOpponentManager, Difficulty
            from match_tracker import MatchTracker
            
            # Create integrated system
            config = GameConfig(screen_width=800, screen_height=600)
            engine = PongEngine(config)
            ai_manager = AIOpponentManager(str(self.temp_dir / "test_models"))
            tracker = MatchTracker(str(self.temp_dir / "test_stats"))
            
            print("✓ All components created")
            
            # Setup AI opponent
            ai_manager.set_current_opponent(Difficulty.IMPOSSIBLE)  # Perfect AI
            opponent = ai_manager.get_current_opponent()
            
            # Start match
            tracker.start_match(Difficulty.IMPOSSIBLE)
            
            # Simulate integrated gameplay
            human_input = 0.0
            
            for frame in range(100):  # Simulate ~1.6 seconds
                # Update game
                engine.update(1/60.0, human_input, 0.0)  # Human vs no AI input for now
                
                # Get game state
                game_state = engine.get_game_state()
                
                # Get AI action
                if opponent:
                    ai_input = opponent.get_action(game_state, frame / 60.0)
                    
                    # Re-update with AI input
                    engine.update(1/60.0, human_input, ai_input)
                    game_state = engine.get_game_state()
                
                # Process events
                for event in game_state.get("events", []):
                    if event["type"] == "paddle_hit":
                        tracker.record_paddle_hit(
                            "human" if event["side"] == "left" else "ai",
                            150.0,  # Mock reaction time
                            event.get("ball_speed", 300)
                        )
                    elif event["type"] == "goal":
                        tracker.record_rally_end(event.get("rally_count", 0))
                
                # Update score
                score = game_state["score"]
                tracker.record_score(score["left"], score["right"])
                
                # Alternate human input
                human_input = 0.5 if frame % 40 < 20 else -0.5
            
            print("✓ Integration simulation completed")
            
            # End match
            final_state = engine.get_game_state()
            final_score = final_state["score"]
            winner = "human" if final_score["left"] > final_score["right"] else "ai"
            tracker.end_match(winner, final_score["left"], final_score["right"])
            
            print(f"✓ Match ended: {winner} won {final_score['left']}-{final_score['right']}")
            
            self.test_results['integration'] = True
            return True
            
        except Exception as e:
            print(f"❌ Integration test failed: {e}")
            self.test_results['integration'] = False
            import traceback
            traceback.print_exc()
            return False
    
    def cleanup_test_environment(self):
        """Clean up test environment"""
        print("\n🧹 Cleaning up test environment...")
        
        try:
            if self.temp_dir and self.temp_dir.exists():
                shutil.rmtree(self.temp_dir)
                print(f"✓ Removed test directory: {self.temp_dir}")
            
            return True
            
        except Exception as e:
            print(f"⚠️  Cleanup failed: {e}")
            return False
    
    def run_all_tests(self):
        """Run all gameplay system tests"""
        print("🎮 Starting Human vs AI Gameplay System Tests")
        print("=" * 70)
        
        # Setup
        if not self.setup_test_environment():
            return False
        
        # Run tests
        tests = [
            ("Pong Engine", self.test_pong_engine),
            ("AI Opponent", self.test_ai_opponent),
            ("Match Tracker", self.test_match_tracker),
            ("Tournament System", self.test_tournament_system),
            ("Replay System", self.test_replay_system),
            ("Pygame Dependencies", self.test_pygame_imports),
            ("System Integration", self.test_integration)
        ]
        
        for test_name, test_func in tests:
            try:
                success = test_func()
                if not success:
                    print(f"⚠️  {test_name} had issues")
            except Exception as e:
                print(f"❌ {test_name} failed with exception: {e}")
                self.test_results[test_name.lower().replace(' ', '_')] = False
        
        # Cleanup
        self.cleanup_test_environment()
        
        # Print summary
        self.print_test_summary()
        
        return all(self.test_results.values())
    
    def print_test_summary(self):
        """Print comprehensive test summary"""
        print("\n" + "=" * 70)
        print("🎮 GAMEPLAY SYSTEM TEST SUMMARY")
        print("=" * 70)
        
        total_tests = len(self.test_results)
        passed_tests = sum(self.test_results.values())
        
        for test_name, result in self.test_results.items():
            status = "✅ PASSED" if result else "❌ FAILED"
            print(f"{test_name.replace('_', ' ').title():25} {status}")
        
        print("-" * 70)
        print(f"Total: {passed_tests}/{total_tests} tests passed")
        
        if passed_tests == total_tests:
            print("\n🎉 ALL TESTS PASSED! Gameplay system is ready!")
            print("\nTo start playing:")
            print("1. Install dependencies: pip install -r requirements.txt")
            print("2. Run game: python src/human_vs_ai.py")
            print("3. Use W/S or Arrow keys to control your paddle")
            print("4. Challenge different AI difficulty levels!")
        else:
            failed_count = total_tests - passed_tests
            print(f"\n⚠️  {failed_count} test(s) failed.")
            print("Some failures may be due to missing dependencies.")
            print("Install requirements.txt for full functionality.")
        
        print("=" * 70)


def main():
    """Main test function"""
    tester = GameplaySystemTester()
    success = tester.run_all_tests()
    return 0 if success else 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)