import os
import json
import gzip
import pickle
import cv2
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, asdict
from collections import deque

@dataclass
class GameFrame:
    """Single game frame data"""
    timestamp: float
    ball_position: Tuple[float, float]
    ball_velocity: Tuple[float, float]
    left_paddle_y: float
    right_paddle_y: float
    score: Tuple[int, int]
    rally_count: int
    human_input: float
    ai_input: float

@dataclass
class ReplayMetadata:
    """Replay file metadata"""
    replay_id: str
    timestamp: str
    duration: float
    final_score: Tuple[int, int]
    winner: str
    ai_difficulty: str
    total_rallies: int
    longest_rally: int
    highlight_moments: List[float]  # Timestamps of interesting moments
    file_size: int
    frame_count: int

class ReplayRecorder:
    """Records gameplay for replay analysis"""
    
    def __init__(self, replay_dir: str = "replays", max_fps: int = 30):
        self.replay_dir = Path(replay_dir)
        self.replay_dir.mkdir(parents=True, exist_ok=True)
        
        self.max_fps = max_fps
        self.frame_interval = 1.0 / max_fps
        
        # Recording state
        self.is_recording = False
        self.current_replay = None
        self.frames = []
        self.last_frame_time = 0
        self.start_time = 0
        
        # Frame capture for video
        self.video_frames = []
        self.capture_video = True
        
        # Automatic highlight detection
        self.highlight_detector = HighlightDetector()
        
        print(f"📹 Replay Recorder initialized")
        print(f"   Directory: {replay_dir}")
        print(f"   Max FPS: {max_fps}")
    
    def start_recording(self, ai_difficulty: str, metadata: Dict[str, Any] = None):
        """Start recording a new replay"""
        self.replay_id = f"replay_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        self.current_replay = {
            "replay_id": self.replay_id,
            "start_time": datetime.now().isoformat(),
            "ai_difficulty": ai_difficulty,
            "metadata": metadata or {}
        }
        
        self.frames = []
        self.video_frames = []
        self.start_time = time.time()
        self.last_frame_time = 0
        self.is_recording = True
        
        # Reset highlight detector
        self.highlight_detector.reset()
        
        print(f"🎬 Recording started: {self.replay_id}")
    
    def record_frame(self, game_state: Dict[str, Any], human_input: float, ai_input: float, 
                    screen_surface=None):
        """Record a single frame of gameplay"""
        if not self.is_recording:
            return
        
        current_time = time.time()
        
        # Check if enough time has passed since last frame
        if current_time - self.last_frame_time < self.frame_interval:
            return
        
        # Create frame data
        frame = GameFrame(
            timestamp=current_time - self.start_time,
            ball_position=(game_state["ball"]["x"], game_state["ball"]["y"]),
            ball_velocity=(game_state["ball"]["vx"], game_state["ball"]["vy"]),
            left_paddle_y=game_state["left_paddle"]["y"],
            right_paddle_y=game_state["right_paddle"]["y"],
            score=(game_state["score"]["left"], game_state["score"]["right"]),
            rally_count=game_state["rally_count"],
            human_input=human_input,
            ai_input=ai_input
        )
        
        self.frames.append(frame)
        self.last_frame_time = current_time
        
        # Capture video frame if available
        if screen_surface and self.capture_video:
            # Convert pygame surface to numpy array
            frame_array = pygame.surfarray.array3d(screen_surface)
            frame_array = np.transpose(frame_array, (1, 0, 2))  # Correct orientation
            self.video_frames.append(frame_array)
        
        # Check for highlight moments
        self.highlight_detector.analyze_frame(frame, game_state.get("events", []))
    
    def stop_recording(self, final_score: Tuple[int, int], winner: str) -> str:
        """
        Stop recording and save replay
        
        Returns:
            Path to saved replay file
        """
        if not self.is_recording:
            print("⚠️  No active recording to stop")
            return ""
        
        self.is_recording = False
        duration = time.time() - self.start_time
        
        # Get highlight moments
        highlights = self.highlight_detector.get_highlights()
        
        # Calculate statistics
        total_rallies = max(f.rally_count for f in self.frames) if self.frames else 0
        
        # Create metadata
        metadata = ReplayMetadata(
            replay_id=self.replay_id,
            timestamp=self.current_replay["start_time"],
            duration=duration,
            final_score=final_score,
            winner=winner,
            ai_difficulty=self.current_replay["ai_difficulty"],
            total_rallies=total_rallies,
            longest_rally=0,  # Would need to calculate from rally events
            highlight_moments=[h["timestamp"] for h in highlights],
            file_size=0,  # Will be set after saving
            frame_count=len(self.frames)
        )
        
        # Save replay data
        replay_path = self._save_replay_data(metadata)
        
        # Save video if captured
        if self.video_frames:
            video_path = self._save_video()
            print(f"🎥 Video saved: {video_path}")
        
        print(f"💾 Replay saved: {replay_path}")
        print(f"   Duration: {duration:.1f}s")
        print(f"   Frames: {len(self.frames)}")
        print(f"   Highlights: {len(highlights)}")
        
        return replay_path
    
    def _save_replay_data(self, metadata: ReplayMetadata) -> str:
        """Save replay data to compressed file"""
        replay_data = {
            "metadata": asdict(metadata),
            "frames": [asdict(f) for f in self.frames],
            "highlights": self.highlight_detector.get_highlights()
        }
        
        # Save as compressed JSON
        replay_file = self.replay_dir / f"{self.replay_id}.replay"
        
        with gzip.open(replay_file, 'wt', encoding='utf-8') as f:
            json.dump(replay_data, f)
        
        # Update file size in metadata
        metadata.file_size = replay_file.stat().st_size
        
        # Save metadata separately for quick access
        metadata_file = self.replay_dir / f"{self.replay_id}.json"
        with open(metadata_file, 'w') as f:
            json.dump(asdict(metadata), f, indent=2)
        
        return str(replay_file)
    
    def _save_video(self) -> str:
        """Save video frames as MP4"""
        if not self.video_frames:
            return ""
        
        video_file = self.replay_dir / f"{self.replay_id}.mp4"
        
        try:
            # Get video dimensions from first frame
            height, width, channels = self.video_frames[0].shape
            
            # Create video writer
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(str(video_file), fourcc, self.max_fps, (width, height))
            
            for frame in self.video_frames:
                # Convert RGB to BGR for OpenCV
                bgr_frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                out.write(bgr_frame)
            
            out.release()
            return str(video_file)
            
        except Exception as e:
            print(f"⚠️  Could not save video: {e}")
            return ""

class HighlightDetector:
    """Detects interesting moments during gameplay"""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        """Reset detector state"""
        self.highlights = []
        self.last_score = (0, 0)
        self.rally_lengths = []
        self.ball_speeds = []
        self.close_calls = []
    
    def analyze_frame(self, frame: GameFrame, events: List[Dict[str, Any]]):
        """Analyze frame for highlight-worthy moments"""
        # Score changes (goals)
        if frame.score != self.last_score:
            self._add_highlight(frame.timestamp, "goal", {
                "scorer": "human" if frame.score[0] > self.last_score[0] else "ai",
                "score": frame.score
            })
            self.last_score = frame.score
        
        # Long rallies
        if frame.rally_count > 0:
            if len(self.rally_lengths) == 0 or frame.rally_count > max(self.rally_lengths):
                if frame.rally_count >= 10:  # Highlight rallies of 10+ hits
                    self._add_highlight(frame.timestamp, "long_rally", {
                        "rally_length": frame.rally_count
                    })
        
        # Close calls (ball near paddle)
        ball_x, ball_y = frame.ball_position
        left_paddle_center = frame.left_paddle_y + 40  # Assuming 80px paddle height
        right_paddle_center = frame.right_paddle_y + 40
        
        # Check if ball is very close to paddles
        if ball_x < 100:  # Near left paddle
            distance = abs(ball_y - left_paddle_center)
            if distance < 50:  # Very close
                self._add_highlight(frame.timestamp, "close_call", {
                    "paddle": "human",
                    "distance": distance
                })
        elif ball_x > 700:  # Near right paddle
            distance = abs(ball_y - right_paddle_center)
            if distance < 50:
                self._add_highlight(frame.timestamp, "close_call", {
                    "paddle": "ai", 
                    "distance": distance
                })
        
        # Process game events
        for event in events:
            if event["type"] == "paddle_hit":
                ball_speed = event.get("ball_speed", 0)
                if ball_speed > 500:  # High-speed hits
                    self._add_highlight(frame.timestamp, "fast_hit", {
                        "speed": ball_speed,
                        "player": event["side"]
                    })
    
    def _add_highlight(self, timestamp: float, highlight_type: str, data: Dict[str, Any]):
        """Add a highlight moment"""
        # Avoid duplicate highlights too close together
        if self.highlights:
            last_highlight = self.highlights[-1]
            if abs(timestamp - last_highlight["timestamp"]) < 2.0:  # Less than 2 seconds apart
                return
        
        highlight = {
            "timestamp": timestamp,
            "type": highlight_type,
            "data": data
        }
        
        self.highlights.append(highlight)
    
    def get_highlights(self) -> List[Dict[str, Any]]:
        """Get all detected highlights"""
        return self.highlights.copy()

class ReplayViewer:
    """Views and analyzes saved replays"""
    
    def __init__(self, replay_dir: str = "replays"):
        self.replay_dir = Path(replay_dir)
        
    def get_available_replays(self) -> List[ReplayMetadata]:
        """Get list of available replay files"""
        replays = []
        
        for metadata_file in self.replay_dir.glob("*.json"):
            try:
                with open(metadata_file, 'r') as f:
                    metadata_dict = json.load(f)
                
                # Convert back to dataclass
                metadata = ReplayMetadata(**metadata_dict)
                replays.append(metadata)
                
            except Exception as e:
                print(f"⚠️  Could not load replay metadata {metadata_file}: {e}")
        
        # Sort by timestamp (newest first)
        replays.sort(key=lambda r: r.timestamp, reverse=True)
        return replays
    
    def load_replay(self, replay_id: str) -> Optional[Dict[str, Any]]:
        """Load complete replay data"""
        replay_file = self.replay_dir / f"{replay_id}.replay"
        
        if not replay_file.exists():
            print(f"❌ Replay file not found: {replay_file}")
            return None
        
        try:
            with gzip.open(replay_file, 'rt', encoding='utf-8') as f:
                replay_data = json.load(f)
            
            print(f"📁 Loaded replay: {replay_id}")
            print(f"   Frames: {len(replay_data['frames'])}")
            print(f"   Duration: {replay_data['metadata']['duration']:.1f}s")
            
            return replay_data
            
        except Exception as e:
            print(f"❌ Could not load replay: {e}")
            return None
    
    def analyze_replay(self, replay_data: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze replay for insights"""
        frames = replay_data["frames"]
        metadata = replay_data["metadata"]
        
        if not frames:
            return {}
        
        # Calculate statistics
        ball_speeds = []
        rally_lengths = []
        human_movements = []
        ai_movements = []
        
        for frame in frames:
            # Ball speed calculation
            vx, vy = frame["ball_velocity"]
            speed = (vx**2 + vy**2)**0.5
            ball_speeds.append(speed)
            
            # Movement analysis
            human_movements.append(abs(frame["human_input"]))
            ai_movements.append(abs(frame["ai_input"]))
        
        analysis = {
            "performance": {
                "average_ball_speed": np.mean(ball_speeds),
                "max_ball_speed": np.max(ball_speeds),
                "human_activity": np.mean(human_movements),
                "ai_activity": np.mean(ai_movements)
            },
            "patterns": {
                "most_active_period": self._find_most_active_period(frames),
                "reaction_patterns": self._analyze_reaction_patterns(frames)
            },
            "highlights": replay_data.get("highlights", [])
        }
        
        return analysis
    
    def _find_most_active_period(self, frames: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Find the most active period in the match"""
        if len(frames) < 60:  # Need at least 2 seconds of data
            return {}
        
        # Calculate activity in 5-second windows
        window_size = 150  # 5 seconds at 30 FPS
        max_activity = 0
        best_period = {}
        
        for i in range(0, len(frames) - window_size, window_size // 2):
            window = frames[i:i + window_size]
            
            # Calculate activity score
            ball_speed_changes = 0
            input_activity = 0
            
            for j in range(1, len(window)):
                # Ball speed changes
                prev_speed = (window[j-1]["ball_velocity"][0]**2 + window[j-1]["ball_velocity"][1]**2)**0.5
                curr_speed = (window[j]["ball_velocity"][0]**2 + window[j]["ball_velocity"][1]**2)**0.5
                ball_speed_changes += abs(curr_speed - prev_speed)
                
                # Input activity
                input_activity += abs(window[j]["human_input"]) + abs(window[j]["ai_input"])
            
            activity_score = ball_speed_changes + input_activity * 100
            
            if activity_score > max_activity:
                max_activity = activity_score
                best_period = {
                    "start_time": window[0]["timestamp"],
                    "end_time": window[-1]["timestamp"],
                    "activity_score": activity_score
                }
        
        return best_period
    
    def _analyze_reaction_patterns(self, frames: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Analyze player reaction patterns"""
        human_reactions = []
        ai_reactions = []
        
        # Look for reaction delays after ball direction changes
        for i in range(1, len(frames)):
            prev_vx = frames[i-1]["ball_velocity"][0]
            curr_vx = frames[i]["ball_velocity"][0]
            
            # Ball changed direction (bounced off paddle)
            if (prev_vx > 0 and curr_vx < 0) or (prev_vx < 0 and curr_vx > 0):
                # Look for input changes in next few frames
                for j in range(i, min(i + 30, len(frames))):  # Look ahead 1 second
                    if abs(frames[j]["human_input"]) > 0.1:
                        reaction_time = frames[j]["timestamp"] - frames[i]["timestamp"]
                        human_reactions.append(reaction_time)
                        break
                
                for j in range(i, min(i + 30, len(frames))):
                    if abs(frames[j]["ai_input"]) > 0.1:
                        reaction_time = frames[j]["timestamp"] - frames[i]["timestamp"]
                        ai_reactions.append(reaction_time)
                        break
        
        return {
            "human_avg_reaction": np.mean(human_reactions) if human_reactions else 0,
            "ai_avg_reaction": np.mean(ai_reactions) if ai_reactions else 0,
            "human_reaction_consistency": 1 - (np.std(human_reactions) / np.mean(human_reactions)) if human_reactions else 0,
            "ai_reaction_consistency": 1 - (np.std(ai_reactions) / np.mean(ai_reactions)) if ai_reactions else 0
        }
    
    def create_highlight_reel(self, replay_data: Dict[str, Any], output_file: str = None) -> str:
        """Create highlight reel from replay"""
        highlights = replay_data.get("highlights", [])
        
        if not highlights:
            print("⚠️  No highlights found in replay")
            return ""
        
        if output_file is None:
            replay_id = replay_data["metadata"]["replay_id"]
            output_file = str(self.replay_dir / f"{replay_id}_highlights.json")
        
        # Create highlight summary
        highlight_summary = {
            "replay_id": replay_data["metadata"]["replay_id"],
            "total_highlights": len(highlights),
            "highlight_types": {},
            "best_moments": []
        }
        
        # Count highlight types
        for highlight in highlights:
            h_type = highlight["type"]
            if h_type not in highlight_summary["highlight_types"]:
                highlight_summary["highlight_types"][h_type] = 0
            highlight_summary["highlight_types"][h_type] += 1
        
        # Select best moments
        priority_types = ["goal", "long_rally", "fast_hit", "close_call"]
        
        for p_type in priority_types:
            type_highlights = [h for h in highlights if h["type"] == p_type]
            if type_highlights:
                # Take best of this type
                best = type_highlights[0]  # Could rank by additional criteria
                highlight_summary["best_moments"].append(best)
        
        # Save highlight reel
        with open(output_file, 'w') as f:
            json.dump(highlight_summary, f, indent=2)
        
        print(f"🎬 Highlight reel created: {output_file}")
        return output_file


def test_replay_system():
    """Test replay system functionality"""
    print("Testing Replay System...")
    
    try:
        # Create replay recorder
        recorder = ReplayRecorder("test_replays", max_fps=10)  # Low FPS for testing
        print("✓ Replay Recorder created")
        
        # Start recording
        recorder.start_recording("beginner", {"test_data": True})
        print("✓ Recording started")
        
        # Simulate game frames
        import time
        for i in range(50):  # Simulate 5 seconds at 10 FPS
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
            
            human_input = np.sin(i * 0.2)
            ai_input = np.cos(i * 0.15) * 0.8
            
            recorder.record_frame(game_state, human_input, ai_input)
            time.sleep(0.05)  # Small delay to simulate real-time
        
        print("✓ Frames recorded")
        
        # Stop recording
        replay_path = recorder.stop_recording((5, 3), "human")
        print(f"✓ Recording stopped: {Path(replay_path).name}")
        
        # Test replay viewer
        viewer = ReplayViewer("test_replays")
        
        # Get available replays
        replays = viewer.get_available_replays()
        print(f"✓ Found {len(replays)} replays")
        
        if replays:
            # Load first replay
            replay_data = viewer.load_replay(replays[0].replay_id)
            print("✓ Replay loaded")
            
            # Analyze replay
            analysis = viewer.analyze_replay(replay_data)
            print(f"✓ Analysis complete: {len(analysis)} categories")
            
            # Create highlight reel
            highlight_file = viewer.create_highlight_reel(replay_data)
            print(f"✓ Highlight reel: {Path(highlight_file).name}")
        
        # Cleanup
        import shutil
        shutil.rmtree("test_replays")
        
        print("✅ Replay System test completed successfully!")
        return True
        
    except Exception as e:
        print(f"❌ Replay System test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    print("🎬 Replay System Implementation Test")
    print("=" * 50)
    
    success = test_replay_system()
    
    if success:
        print("\n🎉 Replay System implementation completed successfully!")
    else:
        print("\n❌ Replay System implementation has issues.")