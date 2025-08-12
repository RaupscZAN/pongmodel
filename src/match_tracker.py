import json
import csv
import time
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, asdict
from collections import defaultdict, deque

from ai_opponent import Difficulty

@dataclass
class MatchResult:
    """Individual match result"""
    timestamp: str
    duration: float  # seconds
    human_score: int
    ai_score: int
    ai_difficulty: str
    winner: str  # "human" or "ai"
    total_rallies: int
    longest_rally: int
    average_rally_length: float
    human_reaction_times: List[float]  # milliseconds
    ai_reaction_times: List[float]
    ball_speeds: List[float]
    rally_lengths: List[int]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization"""
        return asdict(self)

@dataclass
class SessionStats:
    """Statistics for a gameplay session"""
    session_start: str
    total_matches: int = 0
    total_time: float = 0.0
    wins: int = 0
    losses: int = 0
    total_points_scored: int = 0
    total_points_conceded: int = 0
    difficulties_played: Dict[str, int] = None
    
    def __post_init__(self):
        if self.difficulties_played is None:
            self.difficulties_played = {}

class MatchTracker:
    """
    Comprehensive match statistics tracking and analysis
    """
    
    def __init__(self, stats_dir: str = "stats"):
        self.stats_dir = Path(stats_dir)
        self.stats_dir.mkdir(parents=True, exist_ok=True)
        
        # Current session
        self.session_start = datetime.now()
        self.current_session = SessionStats(
            session_start=self.session_start.isoformat(),
            difficulties_played={}
        )
        
        # Match tracking
        self.current_match = None
        self.match_history = []
        
        # Real-time statistics during match
        self.rally_start_time = 0.0
        self.current_rally_length = 0
        self.rally_lengths = []
        self.human_reactions = []
        self.ai_reactions = []
        self.ball_speeds = []
        
        # Historical data
        self.all_time_stats = self._load_historical_stats()
        
        print(f"📊 Match Tracker initialized")
        print(f"   Stats directory: {stats_dir}")
        print(f"   Session started: {self.session_start.strftime('%Y-%m-%d %H:%M')}")
        
    def start_match(self, ai_difficulty: Difficulty):
        """Start tracking a new match"""
        if self.current_match is not None:
            print("⚠️  Previous match was not properly ended")
            self.end_match(winner="unknown")
        
        self.current_match = {
            "start_time": time.time(),
            "ai_difficulty": ai_difficulty.value,
            "human_score": 0,
            "ai_score": 0,
            "rallies": 0,
            "rally_lengths": [],
            "human_reactions": [],
            "ai_reactions": [],
            "ball_speeds": []
        }
        
        self.rally_start_time = time.time()
        self.current_rally_length = 0
        
        print(f"🏓 Match started against {ai_difficulty.value} AI")
    
    def record_paddle_hit(self, player: str, reaction_time: float, ball_speed: float):
        """
        Record paddle hit with reaction time
        
        Args:
            player: "human" or "ai"
            reaction_time: Time taken to react in milliseconds
            ball_speed: Current ball speed
        """
        if self.current_match is None:
            return
        
        self.current_rally_length += 1
        
        if player == "human":
            self.current_match["human_reactions"].append(reaction_time)
        else:
            self.current_match["ai_reactions"].append(reaction_time)
        
        self.current_match["ball_speeds"].append(ball_speed)
    
    def record_rally_end(self, rally_length: int):
        """Record end of rally"""
        if self.current_match is None:
            return
        
        self.current_match["rallies"] += 1
        self.current_match["rally_lengths"].append(rally_length)
        
        # Reset rally tracking
        self.rally_start_time = time.time()
        self.current_rally_length = 0
    
    def record_score(self, human_score: int, ai_score: int):
        """Update match score"""
        if self.current_match is None:
            return
        
        self.current_match["human_score"] = human_score
        self.current_match["ai_score"] = ai_score
    
    def end_match(self, winner: str, final_human_score: int = None, final_ai_score: int = None):
        """
        End current match and record results
        
        Args:
            winner: "human", "ai", or "unknown"
            final_human_score: Final human score
            final_ai_score: Final AI score
        """
        if self.current_match is None:
            print("⚠️  No active match to end")
            return
        
        end_time = time.time()
        duration = end_time - self.current_match["start_time"]
        
        # Use provided scores or current match scores
        human_score = final_human_score or self.current_match["human_score"]
        ai_score = final_ai_score or self.current_match["ai_score"]
        
        # Calculate statistics
        rally_lengths = self.current_match["rally_lengths"]
        average_rally = np.mean(rally_lengths) if rally_lengths else 0
        longest_rally = max(rally_lengths) if rally_lengths else 0
        
        # Create match result
        match_result = MatchResult(
            timestamp=datetime.now().isoformat(),
            duration=duration,
            human_score=human_score,
            ai_score=ai_score,
            ai_difficulty=self.current_match["ai_difficulty"],
            winner=winner,
            total_rallies=len(rally_lengths),
            longest_rally=longest_rally,
            average_rally_length=average_rally,
            human_reaction_times=self.current_match["human_reactions"],
            ai_reaction_times=self.current_match["ai_reactions"],
            ball_speeds=self.current_match["ball_speeds"],
            rally_lengths=rally_lengths
        )
        
        # Add to history
        self.match_history.append(match_result)
        
        # Update session statistics
        self._update_session_stats(match_result)
        
        # Save match result
        self._save_match_result(match_result)
        
        print(f"📈 Match ended: {winner} won {human_score}-{ai_score}")
        print(f"   Duration: {duration:.1f}s, Rallies: {len(rally_lengths)}")
        
        self.current_match = None
    
    def _update_session_stats(self, match_result: MatchResult):
        """Update current session statistics"""
        self.current_session.total_matches += 1
        self.current_session.total_time += match_result.duration
        
        if match_result.winner == "human":
            self.current_session.wins += 1
        elif match_result.winner == "ai":
            self.current_session.losses += 1
        
        self.current_session.total_points_scored += match_result.human_score
        self.current_session.total_points_conceded += match_result.ai_score
        
        # Track difficulties played
        difficulty = match_result.ai_difficulty
        if difficulty not in self.current_session.difficulties_played:
            self.current_session.difficulties_played[difficulty] = 0
        self.current_session.difficulties_played[difficulty] += 1
    
    def get_session_stats(self) -> Dict[str, Any]:
        """Get current session statistics"""
        stats = {
            "session_duration": time.time() - self.session_start.timestamp(),
            "matches_played": self.current_session.total_matches,
            "win_rate": (self.current_session.wins / max(1, self.current_session.total_matches)) * 100,
            "total_wins": self.current_session.wins,
            "total_losses": self.current_session.losses,
            "points_scored": self.current_session.total_points_scored,
            "points_conceded": self.current_session.total_points_conceded,
            "average_match_duration": self.current_session.total_time / max(1, self.current_session.total_matches),
            "difficulties_played": self.current_session.difficulties_played.copy()
        }
        
        return stats
    
    def get_difficulty_stats(self, difficulty: Difficulty) -> Dict[str, Any]:
        """Get statistics for specific difficulty level"""
        difficulty_matches = [m for m in self.match_history if m.ai_difficulty == difficulty.value]
        
        if not difficulty_matches:
            return {
                "matches_played": 0,
                "win_rate": 0.0,
                "average_score_diff": 0.0,
                "best_performance": None
            }
        
        wins = sum(1 for m in difficulty_matches if m.winner == "human")
        total_matches = len(difficulty_matches)
        
        score_diffs = [m.human_score - m.ai_score for m in difficulty_matches]
        avg_score_diff = np.mean(score_diffs)
        
        # Find best performance
        best_match = max(difficulty_matches, key=lambda m: m.human_score - m.ai_score)
        
        stats = {
            "matches_played": total_matches,
            "win_rate": (wins / total_matches) * 100,
            "wins": wins,
            "losses": total_matches - wins,
            "average_score_diff": avg_score_diff,
            "best_performance": {
                "score": f"{best_match.human_score}-{best_match.ai_score}",
                "date": best_match.timestamp,
                "duration": best_match.duration
            },
            "average_rally_length": np.mean([m.average_rally_length for m in difficulty_matches]),
            "longest_rally": max(m.longest_rally for m in difficulty_matches),
            "average_reaction_time": np.mean([
                np.mean(m.human_reaction_times) for m in difficulty_matches 
                if m.human_reaction_times
            ]) if any(m.human_reaction_times for m in difficulty_matches) else 0
        }
        
        return stats
    
    def get_performance_trends(self, last_n_matches: int = 20) -> Dict[str, Any]:
        """Analyze performance trends over recent matches"""
        if len(self.match_history) < 2:
            return {"insufficient_data": True}
        
        recent_matches = self.match_history[-last_n_matches:]
        
        # Calculate trends
        win_rates = []
        reaction_times = []
        score_diffs = []
        
        window_size = min(5, len(recent_matches))
        
        for i in range(window_size, len(recent_matches) + 1):
            window = recent_matches[i-window_size:i]
            
            # Win rate in window
            wins = sum(1 for m in window if m.winner == "human")
            win_rate = (wins / len(window)) * 100
            win_rates.append(win_rate)
            
            # Average reaction time in window
            all_reactions = []
            for m in window:
                all_reactions.extend(m.human_reaction_times)
            avg_reaction = np.mean(all_reactions) if all_reactions else 0
            reaction_times.append(avg_reaction)
            
            # Average score difference in window
            avg_score_diff = np.mean([m.human_score - m.ai_score for m in window])
            score_diffs.append(avg_score_diff)
        
        # Calculate trend directions
        def get_trend(values):
            if len(values) < 2:
                return "stable"
            
            recent_avg = np.mean(values[-3:]) if len(values) >= 3 else values[-1]
            older_avg = np.mean(values[:-3]) if len(values) >= 3 else values[0]
            
            if recent_avg > older_avg * 1.1:
                return "improving"
            elif recent_avg < older_avg * 0.9:
                return "declining"
            else:
                return "stable"
        
        return {
            "win_rate_trend": get_trend(win_rates),
            "reaction_time_trend": get_trend([-rt for rt in reaction_times]),  # Negative because faster is better
            "score_diff_trend": get_trend(score_diffs),
            "current_win_rate": win_rates[-1] if win_rates else 0,
            "current_avg_reaction": reaction_times[-1] if reaction_times else 0,
            "matches_analyzed": len(recent_matches)
        }
    
    def get_achievements(self) -> Dict[str, Any]:
        """Check for achievements and milestones"""
        achievements = {
            "unlocked": [],
            "progress": {}
        }
        
        total_matches = len(self.match_history)
        total_wins = sum(1 for m in self.match_history if m.winner == "human")
        
        # Define achievements
        achievement_checks = [
            ("First Victory", lambda: total_wins >= 1),
            ("Getting Warmed Up", lambda: total_matches >= 5),
            ("Pong Enthusiast", lambda: total_matches >= 25),
            ("Pong Master", lambda: total_matches >= 100),
            ("Win Streak", lambda: self._check_win_streak(3)),
            ("Domination", lambda: self._check_win_streak(5)),
            ("Unstoppable", lambda: self._check_win_streak(10)),
            ("Beat Beginner", lambda: self._beat_difficulty(Difficulty.BEGINNER)),
            ("Beat Intermediate", lambda: self._beat_difficulty(Difficulty.INTERMEDIATE)),
            ("Beat Expert", lambda: self._beat_difficulty(Difficulty.EXPERT)),
            ("Beat Impossible", lambda: self._beat_difficulty(Difficulty.IMPOSSIBLE)),
            ("Quick Reflexes", lambda: self._check_fast_reactions(100)),  # Under 100ms average
            ("Lightning Fast", lambda: self._check_fast_reactions(50)),   # Under 50ms average
        ]
        
        for achievement_name, check_func in achievement_checks:
            if check_func():
                achievements["unlocked"].append(achievement_name)
        
        # Progress towards achievements
        achievements["progress"] = {
            "matches_played": f"{total_matches}/100",
            "total_wins": total_wins,
            "current_streak": self._get_current_streak(),
            "best_streak": self._get_best_streak(),
            "difficulties_beaten": [d.value for d in Difficulty if self._beat_difficulty(d)]
        }
        
        return achievements
    
    def _check_win_streak(self, length: int) -> bool:
        """Check if player has achieved a win streak of given length"""
        return self._get_best_streak() >= length
    
    def _beat_difficulty(self, difficulty: Difficulty) -> bool:
        """Check if player has beaten a specific difficulty"""
        difficulty_matches = [m for m in self.match_history if m.ai_difficulty == difficulty.value]
        return any(m.winner == "human" for m in difficulty_matches)
    
    def _check_fast_reactions(self, threshold_ms: float) -> bool:
        """Check if player has fast enough reactions"""
        all_reactions = []
        for match in self.match_history[-10:]:  # Last 10 matches
            all_reactions.extend(match.human_reaction_times)
        
        if not all_reactions:
            return False
        
        avg_reaction = np.mean(all_reactions)
        return avg_reaction < threshold_ms
    
    def _get_current_streak(self) -> int:
        """Get current win/loss streak"""
        if not self.match_history:
            return 0
        
        streak = 0
        last_result = self.match_history[-1].winner
        
        for match in reversed(self.match_history):
            if match.winner == last_result:
                streak += 1
            else:
                break
        
        return streak
    
    def _get_best_streak(self) -> int:
        """Get best win streak ever"""
        if not self.match_history:
            return 0
        
        max_streak = 0
        current_streak = 0
        
        for match in self.match_history:
            if match.winner == "human":
                current_streak += 1
                max_streak = max(max_streak, current_streak)
            else:
                current_streak = 0
        
        return max_streak
    
    def _save_match_result(self, match_result: MatchResult):
        """Save individual match result to file"""
        # Save to JSON file
        json_file = self.stats_dir / f"match_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(json_file, 'w') as f:
            json.dump(match_result.to_dict(), f, indent=2)
        
        # Append to CSV file
        csv_file = self.stats_dir / "matches.csv"
        
        # Create CSV if it doesn't exist
        if not csv_file.exists():
            with open(csv_file, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    "timestamp", "duration", "human_score", "ai_score", 
                    "ai_difficulty", "winner", "total_rallies", "longest_rally",
                    "average_rally_length", "avg_human_reaction", "avg_ai_reaction"
                ])
        
        # Append match data
        with open(csv_file, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                match_result.timestamp,
                match_result.duration,
                match_result.human_score,
                match_result.ai_score,
                match_result.ai_difficulty,
                match_result.winner,
                match_result.total_rallies,
                match_result.longest_rally,
                match_result.average_rally_length,
                np.mean(match_result.human_reaction_times) if match_result.human_reaction_times else 0,
                np.mean(match_result.ai_reaction_times) if match_result.ai_reaction_times else 0
            ])
    
    def _load_historical_stats(self) -> Dict[str, Any]:
        """Load historical statistics from previous sessions"""
        csv_file = self.stats_dir / "matches.csv"
        
        if not csv_file.exists():
            return {"total_matches": 0, "total_wins": 0}
        
        try:
            with open(csv_file, 'r') as f:
                reader = csv.DictReader(f)
                matches = list(reader)
            
            total_matches = len(matches)
            total_wins = sum(1 for m in matches if m["winner"] == "human")
            
            return {
                "total_matches": total_matches,
                "total_wins": total_wins,
                "win_rate": (total_wins / max(1, total_matches)) * 100
            }
            
        except Exception as e:
            print(f"Warning: Could not load historical stats: {e}")
            return {"total_matches": 0, "total_wins": 0}
    
    def export_stats_to_csv(self, filename: str = None) -> str:
        """Export comprehensive statistics to CSV file"""
        if filename is None:
            filename = f"pong_stats_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        
        export_path = self.stats_dir / filename
        
        with open(export_path, 'w', newline='') as f:
            writer = csv.writer(f)
            
            # Session summary
            writer.writerow(["SESSION SUMMARY"])
            session_stats = self.get_session_stats()
            for key, value in session_stats.items():
                writer.writerow([key, value])
            
            writer.writerow([])  # Empty row
            
            # Difficulty breakdown
            writer.writerow(["DIFFICULTY BREAKDOWN"])
            for difficulty in Difficulty:
                stats = self.get_difficulty_stats(difficulty)
                writer.writerow([f"{difficulty.value} - Matches", stats["matches_played"]])
                writer.writerow([f"{difficulty.value} - Win Rate", f"{stats['win_rate']:.1f}%"])
            
            writer.writerow([])  # Empty row
            
            # Achievements
            writer.writerow(["ACHIEVEMENTS"])
            achievements = self.get_achievements()
            for achievement in achievements["unlocked"]:
                writer.writerow([achievement, "UNLOCKED"])
        
        print(f"📊 Stats exported to: {export_path}")
        return str(export_path)
    
    def print_session_summary(self):
        """Print formatted session summary"""
        stats = self.get_session_stats()
        
        print("\n" + "="*50)
        print("🏓 PONG SESSION SUMMARY")
        print("="*50)
        print(f"Duration: {stats['session_duration']/3600:.1f} hours")
        print(f"Matches: {stats['matches_played']}")
        print(f"Win Rate: {stats['win_rate']:.1f}% ({stats['total_wins']}W-{stats['total_losses']}L)")
        print(f"Points: {stats['points_scored']}-{stats['points_conceded']}")
        print(f"Avg Match: {stats['average_match_duration']:.1f}s")
        
        if stats['difficulties_played']:
            print(f"\nDifficulties Played:")
            for diff, count in stats['difficulties_played'].items():
                print(f"  {diff}: {count} matches")
        
        # Show achievements
        achievements = self.get_achievements()
        if achievements["unlocked"]:
            print(f"\n🏆 Achievements Unlocked:")
            for achievement in achievements["unlocked"][-3:]:  # Show last 3
                print(f"  • {achievement}")
        
        print("="*50)


def test_match_tracker():
    """Test match tracker functionality"""
    print("Testing Match Tracker...")
    
    try:
        # Create tracker
        tracker = MatchTracker("test_stats")
        print("✓ Match Tracker created")
        
        # Test match start
        tracker.start_match(Difficulty.BEGINNER)
        print("✓ Match started")
        
        # Simulate match events
        for i in range(10):
            tracker.record_paddle_hit("human", 150 + i*5, 300 + i*10)
            tracker.record_paddle_hit("ai", 80 + i*2, 300 + i*10)
            if i % 3 == 0:
                tracker.record_rally_end(6 + i)
        
        tracker.record_score(5, 3)
        print("✓ Match events recorded")
        
        # End match
        tracker.end_match("human", 11, 7)
        print("✓ Match ended")
        
        # Test statistics
        session_stats = tracker.get_session_stats()
        print(f"✓ Session stats: {session_stats['matches_played']} matches")
        
        difficulty_stats = tracker.get_difficulty_stats(Difficulty.BEGINNER)
        print(f"✓ Difficulty stats: {difficulty_stats['win_rate']:.1f}% win rate")
        
        achievements = tracker.get_achievements()
        print(f"✓ Achievements: {len(achievements['unlocked'])} unlocked")
        
        # Test export
        export_file = tracker.export_stats_to_csv("test_export.csv")
        print(f"✓ Export created: {Path(export_file).name}")
        
        # Test session summary
        tracker.print_session_summary()
        
        # Cleanup
        import shutil
        shutil.rmtree("test_stats")
        
        print("✅ Match Tracker test completed successfully!")
        return True
        
    except Exception as e:
        print(f"❌ Match Tracker test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    print("📊 Match Tracker Implementation Test")
    print("=" * 50)
    
    success = test_match_tracker()
    
    if success:
        print("\n🎉 Match Tracker implementation completed successfully!")
    else:
        print("\n❌ Match Tracker implementation has issues.")