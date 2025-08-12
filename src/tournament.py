import json
import time
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, asdict
from enum import Enum

from ai_opponent import Difficulty
from match_tracker import MatchTracker, MatchResult

class TournamentType(Enum):
    SINGLE_ELIMINATION = "single_elimination"
    PROGRESSIVE_LADDER = "progressive_ladder"
    BEST_OF_SERIES = "best_of_series"
    SURVIVAL = "survival"

@dataclass
class Achievement:
    """Tournament achievement"""
    id: str
    name: str
    description: str
    icon: str
    unlocked: bool = False
    unlock_date: Optional[str] = None

@dataclass
class TournamentConfig:
    """Tournament configuration"""
    name: str
    tournament_type: TournamentType
    target_score: int = 11  # Points to win each match
    series_length: int = 1  # Best of N (1 = single match, 3 = best of 3, etc.)
    difficulties: List[Difficulty] = None
    time_limit: Optional[int] = None  # Minutes, None for no limit
    
    def __post_init__(self):
        if self.difficulties is None:
            self.difficulties = list(Difficulty)

@dataclass
class TournamentResult:
    """Tournament completion result"""
    tournament_id: str
    config: TournamentConfig
    start_time: str
    end_time: str
    completed: bool
    final_difficulty: Optional[Difficulty]
    total_matches: int
    total_wins: int
    total_losses: int
    achievements_earned: List[str]
    match_results: List[MatchResult]

class TournamentManager:
    """
    Progressive tournament system with unlockable difficulties and achievements
    """
    
    def __init__(self, stats_dir: str = "tournaments"):
        self.stats_dir = Path(stats_dir)
        self.stats_dir.mkdir(parents=True, exist_ok=True)
        
        # Current tournament state
        self.current_tournament = None
        self.tournament_progress = {}
        
        # Achievement system
        self.achievements = self._initialize_achievements()
        self.unlocked_difficulties = {Difficulty.BEGINNER}  # Start with beginner unlocked
        
        # Load saved progress
        self._load_progress()
        
        print(f"🏆 Tournament Manager initialized")
        print(f"   Unlocked difficulties: {[d.value for d in self.unlocked_difficulties]}")
    
    def _initialize_achievements(self) -> Dict[str, Achievement]:
        """Initialize achievement system"""
        achievements = {
            "first_blood": Achievement(
                "first_blood", "First Blood", 
                "Win your first match", "🥇"
            ),
            "beginner_graduate": Achievement(
                "beginner_graduate", "Beginner Graduate",
                "Beat the Beginner AI", "🎓"
            ),
            "intermediate_challenger": Achievement(
                "intermediate_challenger", "Intermediate Challenger",
                "Beat the Intermediate AI", "⚔️"
            ),
            "expert_slayer": Achievement(
                "expert_slayer", "Expert Slayer", 
                "Beat the Expert AI", "👑"
            ),
            "impossible_legend": Achievement(
                "impossible_legend", "Impossible Legend",
                "Beat the Impossible AI", "🏅"
            ),
            "win_streak_3": Achievement(
                "win_streak_3", "On Fire",
                "Win 3 matches in a row", "🔥"
            ),
            "win_streak_5": Achievement(
                "win_streak_5", "Unstoppable",
                "Win 5 matches in a row", "💫"
            ),
            "win_streak_10": Achievement(
                "win_streak_10", "Pong Master",
                "Win 10 matches in a row", "🚀"
            ),
            "tournament_complete": Achievement(
                "tournament_complete", "Tournament Champion",
                "Complete a full tournament", "🏆"
            ),
            "perfect_game": Achievement(
                "perfect_game", "Perfect Game",
                "Win 11-0 against any AI", "✨"
            ),
            "marathon": Achievement(
                "marathon", "Marathon Player",
                "Play for 2 hours straight", "⏱️"
            ),
            "comeback_king": Achievement(
                "comeback_king", "Comeback King",
                "Win after being down 0-10", "🎯"
            )
        }
        
        return achievements
    
    def get_available_tournaments(self) -> List[TournamentConfig]:
        """Get list of available tournament configurations"""
        tournaments = [
            TournamentConfig(
                name="Beginner's Journey",
                tournament_type=TournamentType.PROGRESSIVE_LADDER,
                difficulties=[Difficulty.BEGINNER],
                series_length=1
            ),
            TournamentConfig(
                name="Skill Builder",
                tournament_type=TournamentType.PROGRESSIVE_LADDER,
                difficulties=[Difficulty.BEGINNER, Difficulty.INTERMEDIATE],
                series_length=1
            ),
            TournamentConfig(
                name="Championship Ladder",
                tournament_type=TournamentType.PROGRESSIVE_LADDER,
                difficulties=list(Difficulty),
                series_length=1
            ),
            TournamentConfig(
                name="Best of Three Challenge",
                tournament_type=TournamentType.BEST_OF_SERIES,
                difficulties=[d for d in self.unlocked_difficulties],
                series_length=3
            ),
            TournamentConfig(
                name="Survival Mode",
                tournament_type=TournamentType.SURVIVAL,
                difficulties=list(Difficulty),
                series_length=1,
                time_limit=30  # 30 minutes
            )
        ]
        
        # Filter by unlocked difficulties
        available_tournaments = []
        for tournament in tournaments:
            # Check if at least one difficulty is unlocked
            available_difficulties = [d for d in tournament.difficulties if d in self.unlocked_difficulties]
            if available_difficulties:
                tournament.difficulties = available_difficulties
                available_tournaments.append(tournament)
        
        return available_tournaments
    
    def start_tournament(self, config: TournamentConfig, match_tracker: MatchTracker) -> str:
        """
        Start a new tournament
        
        Returns:
            Tournament ID
        """
        tournament_id = f"tournament_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        self.current_tournament = {
            "id": tournament_id,
            "config": config,
            "start_time": datetime.now().isoformat(),
            "current_difficulty": config.difficulties[0],
            "difficulty_index": 0,
            "matches_played": 0,
            "series_wins": 0,
            "series_losses": 0,
            "current_series": [],
            "all_matches": [],
            "completed": False,
            "match_tracker": match_tracker
        }
        
        print(f"🏁 Tournament started: {config.name}")
        print(f"   Type: {config.tournament_type.value}")
        print(f"   Difficulties: {[d.value for d in config.difficulties]}")
        
        return tournament_id
    
    def get_current_difficulty(self) -> Optional[Difficulty]:
        """Get current tournament difficulty"""
        if not self.current_tournament:
            return None
        return self.current_tournament["current_difficulty"]
    
    def record_match_result(self, match_result: MatchResult):
        """Record a match result in current tournament"""
        if not self.current_tournament:
            print("⚠️  No active tournament")
            return
        
        tournament = self.current_tournament
        tournament["matches_played"] += 1
        tournament["all_matches"].append(match_result)
        tournament["current_series"].append(match_result)
        
        # Check achievements
        self._check_achievements(match_result)
        
        # Handle different tournament types
        config = tournament["config"]
        
        if config.tournament_type == TournamentType.PROGRESSIVE_LADDER:
            self._handle_progressive_ladder(match_result)
        elif config.tournament_type == TournamentType.BEST_OF_SERIES:
            self._handle_best_of_series(match_result)
        elif config.tournament_type == TournamentType.SURVIVAL:
            self._handle_survival(match_result)
    
    def _handle_progressive_ladder(self, match_result: MatchResult):
        """Handle progressive ladder tournament logic"""
        tournament = self.current_tournament
        config = tournament["config"]
        
        if match_result.winner == "human":
            print(f"🎉 Defeated {match_result.ai_difficulty} AI!")
            
            # Unlock next difficulty
            current_difficulty = Difficulty(match_result.ai_difficulty)
            self._unlock_next_difficulty(current_difficulty)
            
            # Advance to next difficulty
            tournament["difficulty_index"] += 1
            
            if tournament["difficulty_index"] >= len(config.difficulties):
                # Tournament complete!
                self._complete_tournament()
            else:
                # Move to next difficulty
                tournament["current_difficulty"] = config.difficulties[tournament["difficulty_index"]]
                tournament["current_series"] = []
                print(f"⬆️  Advanced to {tournament['current_difficulty'].value}")
        else:
            print(f"💔 Lost to {match_result.ai_difficulty} AI")
            
            # In progressive ladder, losing resets to beginning
            if config.name == "Championship Ladder":
                tournament["difficulty_index"] = 0
                tournament["current_difficulty"] = config.difficulties[0]
                tournament["current_series"] = []
                print("🔄 Reset to beginning of ladder")
    
    def _handle_best_of_series(self, match_result: MatchResult):
        """Handle best-of-series tournament logic"""
        tournament = self.current_tournament
        config = tournament["config"]
        
        series_length = config.series_length
        series_matches = tournament["current_series"]
        
        # Check if series is complete
        wins = sum(1 for m in series_matches if m.winner == "human")
        losses = len(series_matches) - wins
        
        wins_needed = (series_length // 2) + 1
        
        if wins >= wins_needed:
            tournament["series_wins"] += 1
            print(f"🏆 Series won! ({wins}-{losses})")
            
            # Check if tournament is complete
            if tournament["series_wins"] >= len(config.difficulties):
                self._complete_tournament()
            else:
                # Next series
                tournament["difficulty_index"] += 1
                tournament["current_difficulty"] = config.difficulties[tournament["difficulty_index"]]
                tournament["current_series"] = []
        
        elif losses >= wins_needed:
            tournament["series_losses"] += 1
            print(f"💔 Series lost ({wins}-{losses})")
            
            # Tournament ends on series loss in best-of format
            self._complete_tournament()
    
    def _handle_survival(self, match_result: MatchResult):
        """Handle survival tournament logic"""
        tournament = self.current_tournament
        config = tournament["config"]
        
        if match_result.winner == "ai":
            # Survival ends on first loss
            print("💀 Survival tournament ended!")
            self._complete_tournament()
        else:
            # Advance to next difficulty or random difficulty
            if tournament["difficulty_index"] + 1 < len(config.difficulties):
                tournament["difficulty_index"] += 1
                tournament["current_difficulty"] = config.difficulties[tournament["difficulty_index"]]
            else:
                # Loop back to random difficulty
                import random
                tournament["current_difficulty"] = random.choice(config.difficulties)
            
            tournament["current_series"] = []
            print(f"🔄 Next opponent: {tournament['current_difficulty'].value}")
    
    def _complete_tournament(self):
        """Complete current tournament"""
        tournament = self.current_tournament
        config = tournament["config"]
        
        tournament["completed"] = True
        tournament["end_time"] = datetime.now().isoformat()
        
        # Calculate final stats
        total_matches = len(tournament["all_matches"])
        total_wins = sum(1 for m in tournament["all_matches"] if m.winner == "human")
        total_losses = total_matches - total_wins
        
        # Create tournament result
        result = TournamentResult(
            tournament_id=tournament["id"],
            config=config,
            start_time=tournament["start_time"],
            end_time=tournament["end_time"],
            completed=True,
            final_difficulty=tournament.get("current_difficulty"),
            total_matches=total_matches,
            total_wins=total_wins,
            total_losses=total_losses,
            achievements_earned=self._get_recently_unlocked_achievements(),
            match_results=tournament["all_matches"]
        )
        
        # Save tournament result
        self._save_tournament_result(result)
        
        # Check tournament completion achievement
        self._unlock_achievement("tournament_complete")
        
        print(f"🏆 Tournament Complete: {config.name}")
        print(f"   Final record: {total_wins}W - {total_losses}L")
        print(f"   Final difficulty: {tournament['current_difficulty'].value if tournament['current_difficulty'] else 'N/A'}")
        
        self.current_tournament = None
    
    def _unlock_next_difficulty(self, completed_difficulty: Difficulty):
        """Unlock next difficulty level"""
        difficulty_order = [Difficulty.BEGINNER, Difficulty.INTERMEDIATE, 
                          Difficulty.EXPERT, Difficulty.IMPOSSIBLE]
        
        try:
            current_index = difficulty_order.index(completed_difficulty)
            if current_index + 1 < len(difficulty_order):
                next_difficulty = difficulty_order[current_index + 1]
                
                if next_difficulty not in self.unlocked_difficulties:
                    self.unlocked_difficulties.add(next_difficulty)
                    print(f"🔓 Unlocked difficulty: {next_difficulty.value}")
                    
                    # Unlock related achievement
                    achievement_map = {
                        Difficulty.BEGINNER: "beginner_graduate",
                        Difficulty.INTERMEDIATE: "intermediate_challenger", 
                        Difficulty.EXPERT: "expert_slayer",
                        Difficulty.IMPOSSIBLE: "impossible_legend"
                    }
                    
                    if completed_difficulty in achievement_map:
                        self._unlock_achievement(achievement_map[completed_difficulty])
                    
                    self._save_progress()
        except ValueError:
            pass  # Difficulty not in order list
    
    def _check_achievements(self, match_result: MatchResult):
        """Check and unlock achievements based on match result"""
        # First win
        if match_result.winner == "human":
            self._unlock_achievement("first_blood")
        
        # Perfect game
        if match_result.winner == "human" and match_result.ai_score == 0:
            self._unlock_achievement("perfect_game")
        
        # Comeback
        if match_result.winner == "human" and match_result.human_score == 11 and match_result.ai_score >= 10:
            self._unlock_achievement("comeback_king")
        
        # Check win streaks
        if self.current_tournament:
            recent_matches = self.current_tournament["all_matches"][-10:]  # Last 10 matches
            
            # Count consecutive wins from the end
            win_streak = 0
            for match in reversed(recent_matches):
                if match.winner == "human":
                    win_streak += 1
                else:
                    break
            
            if win_streak >= 3:
                self._unlock_achievement("win_streak_3")
            if win_streak >= 5:
                self._unlock_achievement("win_streak_5")
            if win_streak >= 10:
                self._unlock_achievement("win_streak_10")
    
    def _unlock_achievement(self, achievement_id: str):
        """Unlock a specific achievement"""
        if achievement_id in self.achievements and not self.achievements[achievement_id].unlocked:
            achievement = self.achievements[achievement_id]
            achievement.unlocked = True
            achievement.unlock_date = datetime.now().isoformat()
            
            print(f"🎖️  Achievement Unlocked: {achievement.name}")
            print(f"    {achievement.description}")
            
            self._save_progress()
    
    def _get_recently_unlocked_achievements(self) -> List[str]:
        """Get achievements unlocked in current tournament"""
        # This would track which achievements were unlocked during this tournament
        # For now, return empty list
        return []
    
    def get_tournament_status(self) -> Dict[str, Any]:
        """Get current tournament status"""
        if not self.current_tournament:
            return {"active": False}
        
        tournament = self.current_tournament
        config = tournament["config"]
        
        # Calculate progress based on tournament type
        progress = 0
        if config.tournament_type == TournamentType.PROGRESSIVE_LADDER:
            progress = tournament["difficulty_index"] / len(config.difficulties)
        elif config.tournament_type == TournamentType.BEST_OF_SERIES:
            progress = tournament["series_wins"] / len(config.difficulties)
        elif config.tournament_type == TournamentType.SURVIVAL:
            progress = min(1.0, tournament["matches_played"] / 20)  # Arbitrary survival progress
        
        return {
            "active": True,
            "name": config.name,
            "type": config.tournament_type.value,
            "current_difficulty": tournament["current_difficulty"].value,
            "progress": progress * 100,
            "matches_played": tournament["matches_played"],
            "series_record": f"{tournament.get('series_wins', 0)}W - {tournament.get('series_losses', 0)}L"
        }
    
    def get_achievements(self) -> Dict[str, Achievement]:
        """Get all achievements with unlock status"""
        return self.achievements.copy()
    
    def get_unlocked_difficulties(self) -> set:
        """Get set of unlocked difficulties"""
        return self.unlocked_difficulties.copy()
    
    def _save_tournament_result(self, result: TournamentResult):
        """Save tournament result to file"""
        result_file = self.stats_dir / f"{result.tournament_id}.json"
        
        # Convert result to dictionary (need to handle dataclasses)
        result_dict = {
            "tournament_id": result.tournament_id,
            "config": {
                "name": result.config.name,
                "tournament_type": result.config.tournament_type.value,
                "target_score": result.config.target_score,
                "series_length": result.config.series_length,
                "difficulties": [d.value for d in result.config.difficulties]
            },
            "start_time": result.start_time,
            "end_time": result.end_time,
            "completed": result.completed,
            "final_difficulty": result.final_difficulty.value if result.final_difficulty else None,
            "total_matches": result.total_matches,
            "total_wins": result.total_wins,
            "total_losses": result.total_losses,
            "achievements_earned": result.achievements_earned,
            "match_results": [m.to_dict() for m in result.match_results]
        }
        
        with open(result_file, 'w') as f:
            json.dump(result_dict, f, indent=2)
        
        print(f"💾 Tournament result saved: {result_file.name}")
    
    def _save_progress(self):
        """Save tournament progress and unlocked content"""
        progress_data = {
            "unlocked_difficulties": [d.value for d in self.unlocked_difficulties],
            "achievements": {
                aid: {
                    "unlocked": a.unlocked,
                    "unlock_date": a.unlock_date
                } for aid, a in self.achievements.items()
            }
        }
        
        progress_file = self.stats_dir / "progress.json"
        with open(progress_file, 'w') as f:
            json.dump(progress_data, f, indent=2)
    
    def _load_progress(self):
        """Load saved tournament progress"""
        progress_file = self.stats_dir / "progress.json"
        
        if not progress_file.exists():
            return
        
        try:
            with open(progress_file, 'r') as f:
                progress_data = json.load(f)
            
            # Load unlocked difficulties
            unlocked = progress_data.get("unlocked_difficulties", ["beginner"])
            self.unlocked_difficulties = {Difficulty(d) for d in unlocked}
            
            # Load achievement progress
            achievements_data = progress_data.get("achievements", {})
            for aid, data in achievements_data.items():
                if aid in self.achievements:
                    self.achievements[aid].unlocked = data.get("unlocked", False)
                    self.achievements[aid].unlock_date = data.get("unlock_date")
            
            print(f"📁 Progress loaded: {len(self.unlocked_difficulties)} difficulties unlocked")
            
        except Exception as e:
            print(f"⚠️  Could not load progress: {e}")


def test_tournament():
    """Test tournament functionality"""
    print("Testing Tournament System...")
    
    try:
        # Create tournament manager
        tournament_manager = TournamentManager("test_tournaments")
        print("✓ Tournament Manager created")
        
        # Get available tournaments
        tournaments = tournament_manager.get_available_tournaments()
        print(f"✓ Available tournaments: {len(tournaments)}")
        
        # Start tournament
        from match_tracker import MatchTracker
        match_tracker = MatchTracker("test_stats")
        
        tournament_config = tournaments[0]  # Use first available
        tournament_id = tournament_manager.start_tournament(tournament_config, match_tracker)
        print(f"✓ Tournament started: {tournament_id}")
        
        # Simulate match results
        from ai_opponent import Difficulty
        from match_tracker import MatchResult
        
        # Create a winning match result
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
        print("✓ Match result recorded")
        
        # Check tournament status
        status = tournament_manager.get_tournament_status()
        print(f"✓ Tournament status: {status['progress']:.1f}% complete")
        
        # Check achievements
        achievements = tournament_manager.get_achievements()
        unlocked_count = sum(1 for a in achievements.values() if a.unlocked)
        print(f"✓ Achievements: {unlocked_count}/{len(achievements)} unlocked")
        
        # Cleanup
        import shutil
        shutil.rmtree("test_tournaments")
        shutil.rmtree("test_stats")
        
        print("✅ Tournament system test completed successfully!")
        return True
        
    except Exception as e:
        print(f"❌ Tournament system test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    print("🏆 Tournament System Implementation Test")
    print("=" * 50)
    
    success = test_tournament()
    
    if success:
        print("\n🎉 Tournament System implementation completed successfully!")
    else:
        print("\n❌ Tournament System implementation has issues.")