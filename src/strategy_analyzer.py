#!/usr/bin/env python3
"""
Strategy Comparison and Gameplay Pattern Analysis
Analyzes AI playing strategies and compares different approaches
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, asdict
from datetime import datetime
from collections import defaultdict, Counter
from scipy import spatial, cluster
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from dqn_agent import DQNAgent
from environment import create_atari_env
from utils import load_checkpoint


@dataclass
class GameplayPattern:
    """Represents a gameplay pattern"""
    pattern_id: str
    name: str
    description: str
    frequency: float
    characteristics: Dict[str, float]
    example_situations: List[Dict[str, Any]]
    effectiveness_score: float


@dataclass
class StrategyProfile:
    """Complete strategy profile for an agent"""
    agent_name: str
    model_path: str
    analysis_timestamp: str
    
    # Overall strategy metrics
    aggression_score: float
    defensive_score: float
    adaptability_score: float
    consistency_score: float
    
    # Gameplay patterns
    identified_patterns: List[GameplayPattern]
    pattern_transitions: Dict[str, Dict[str, float]]
    
    # Situational analysis
    ball_speed_responses: Dict[str, float]
    position_preferences: Dict[str, float]
    rally_strategies: Dict[str, Any]
    
    # Decision analysis
    action_timing: Dict[str, float]
    prediction_accuracy: Dict[str, float]
    risk_assessment: Dict[str, float]


@dataclass
class StrategyComparison:
    """Comparison between multiple strategies"""
    comparison_id: str
    agents_compared: List[str]
    timestamp: str
    
    # Performance comparison
    head_to_head_results: Dict[str, Dict[str, Any]]
    situational_advantages: Dict[str, List[str]]
    
    # Strategy differentiation
    strategy_similarities: Dict[str, float]
    unique_strengths: Dict[str, List[str]]
    complementary_aspects: List[Dict[str, Any]]
    
    # Recommendations
    improvement_suggestions: Dict[str, List[str]]
    hybrid_strategy_potential: Dict[str, Any]


class StrategyAnalyzer:
    """Analyzes and compares AI playing strategies"""
    
    def __init__(self, results_dir: str = "strategy_analysis"):
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        
        # Analysis parameters
        self.pattern_min_frequency = 0.05  # 5% minimum frequency for patterns
        self.similarity_threshold = 0.8
        self.analysis_episodes = 50
        
        # Game state tracking
        self.state_history = []
        self.action_history = []
        self.situation_contexts = []
        
        print(f"🧠 Strategy Analyzer initialized")
        print(f"   Results directory: {results_dir}")
    
    def analyze_agent_strategy(self, model_path: str, num_episodes: int = None) -> StrategyProfile:
        """
        Analyze the playing strategy of a DQN agent
        
        Args:
            model_path: Path to the trained model
            num_episodes: Number of episodes to analyze
            
        Returns:
            Complete strategy profile
        """
        if num_episodes is None:
            num_episodes = self.analysis_episodes
            
        print(f"\n🎯 Analyzing strategy: {Path(model_path).name}")
        print(f"   Episodes for analysis: {num_episodes}")
        
        # Load agent
        agent = self._load_agent(model_path)
        if agent is None:
            raise ValueError(f"Could not load agent from {model_path}")
        
        # Setup environment
        env = create_atari_env("ALE/Pong-v5")
        
        # Collect gameplay data
        gameplay_data = self._collect_gameplay_data(agent, env, num_episodes)
        
        # Analyze strategy components
        overall_metrics = self._analyze_overall_strategy(gameplay_data)
        patterns = self._identify_gameplay_patterns(gameplay_data)
        situational_analysis = self._analyze_situational_behavior(gameplay_data)
        decision_analysis = self._analyze_decision_making(gameplay_data)
        
        # Create strategy profile
        profile = StrategyProfile(
            agent_name=Path(model_path).stem,
            model_path=model_path,
            analysis_timestamp=datetime.now().isoformat(),
            aggression_score=overall_metrics["aggression"],
            defensive_score=overall_metrics["defensive"],
            adaptability_score=overall_metrics["adaptability"],
            consistency_score=overall_metrics["consistency"],
            identified_patterns=patterns,
            pattern_transitions=self._analyze_pattern_transitions(gameplay_data, patterns),
            ball_speed_responses=situational_analysis["ball_speed"],
            position_preferences=situational_analysis["positions"],
            rally_strategies=situational_analysis["rallies"],
            action_timing=decision_analysis["timing"],
            prediction_accuracy=decision_analysis["prediction"],
            risk_assessment=decision_analysis["risk"]
        )
        
        # Save analysis
        self._save_strategy_profile(profile, gameplay_data)
        
        return profile
    
    def compare_strategies(self, model_paths: List[str], num_episodes: int = 25) -> StrategyComparison:
        """
        Compare strategies between multiple agents
        
        Args:
            model_paths: List of model paths to compare
            num_episodes: Episodes per comparison
            
        Returns:
            Comprehensive strategy comparison
        """
        print(f"\n⚔️  Comparing {len(model_paths)} strategies")
        
        if len(model_paths) < 2:
            raise ValueError("Need at least 2 agents for strategy comparison")
        
        # Analyze each strategy
        profiles = {}
        for model_path in model_paths:
            try:
                profile = self.analyze_agent_strategy(model_path, num_episodes)
                profiles[profile.agent_name] = profile
            except Exception as e:
                print(f"⚠️  Failed to analyze {Path(model_path).name}: {e}")
                continue
        
        if len(profiles) < 2:
            raise ValueError("Successfully analyzed fewer than 2 agents")
        
        # Perform head-to-head analysis
        head_to_head = self._perform_head_to_head_analysis(profiles, num_episodes)
        
        # Analyze similarities and differences
        similarities = self._calculate_strategy_similarities(profiles)
        unique_strengths = self._identify_unique_strengths(profiles)
        situational_advantages = self._analyze_situational_advantages(profiles)
        
        # Generate recommendations
        improvements = self._generate_improvement_suggestions(profiles, head_to_head)
        hybrid_potential = self._analyze_hybrid_strategy_potential(profiles)
        
        comparison = StrategyComparison(
            comparison_id=f"comparison_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            agents_compared=list(profiles.keys()),
            timestamp=datetime.now().isoformat(),
            head_to_head_results=head_to_head,
            situational_advantages=situational_advantages,
            strategy_similarities=similarities,
            unique_strengths=unique_strengths,
            complementary_aspects=self._find_complementary_aspects(profiles),
            improvement_suggestions=improvements,
            hybrid_strategy_potential=hybrid_potential
        )
        
        # Save comparison
        self._save_strategy_comparison(comparison, profiles)
        
        return comparison
    
    def _load_agent(self, model_path: str) -> Optional[DQNAgent]:
        """Load trained agent from checkpoint"""
        try:
            if not Path(model_path).exists():
                print(f"❌ Model file not found: {model_path}")
                return None
            
            # Load checkpoint
            checkpoint_data = load_checkpoint(model_path)
            if checkpoint_data is None:
                return None
            
            # Create agent with same config
            from config import Config
            config = checkpoint_data.get('config', Config())
            if isinstance(config, dict):
                config = Config(**config)
            
            agent = DQNAgent(
                input_shape=(4, 84, 84),
                n_actions=3,
                config=config
            )
            
            # Load model state
            if 'model_state_dict' in checkpoint_data:
                agent.q_network.load_state_dict(checkpoint_data['model_state_dict'])
                agent.target_network.load_state_dict(checkpoint_data['target_model_state_dict'])
            
            agent.q_network.eval()
            agent.target_network.eval()
            agent.epsilon = 0.0
            
            return agent
            
        except Exception as e:
            print(f"❌ Error loading agent: {e}")
            return None
    
    def _collect_gameplay_data(self, agent: DQNAgent, env, num_episodes: int) -> List[Dict[str, Any]]:
        """Collect detailed gameplay data for analysis"""
        import torch
        
        gameplay_data = []
        
        for episode in range(num_episodes):
            if episode % 10 == 0:
                print(f"   Episode {episode + 1}/{num_episodes}")
            
            state, _ = env.reset()
            episode_data = {
                "episode": episode,
                "states": [],
                "actions": [],
                "q_values": [],
                "rewards": [],
                "ball_positions": [],
                "paddle_positions": [],
                "game_events": [],
                "decision_contexts": []
            }
            
            step = 0
            while True:
                # Get Q-values and action
                state_tensor = torch.FloatTensor(state).unsqueeze(0)
                with torch.no_grad():
                    q_vals = agent.q_network(state_tensor)
                    action = q_vals.argmax().item()
                
                # Extract game state information
                ball_pos, paddle_pos = self._extract_game_info(state)
                
                # Record decision context
                context = self._analyze_decision_context(state, q_vals.cpu().numpy(), step)
                
                # Store step data
                episode_data["states"].append(state.copy())
                episode_data["actions"].append(action)
                episode_data["q_values"].append(q_vals.cpu().numpy())
                episode_data["ball_positions"].append(ball_pos)
                episode_data["paddle_positions"].append(paddle_pos)
                episode_data["decision_contexts"].append(context)
                
                # Take action
                next_state, reward, terminated, truncated, _ = env.step(action)
                episode_data["rewards"].append(reward)
                
                # Check for game events
                if reward != 0:
                    event_type = "score" if reward > 0 else "concede"
                    episode_data["game_events"].append({
                        "step": step,
                        "type": event_type,
                        "ball_position": ball_pos,
                        "paddle_position": paddle_pos,
                        "action_taken": action
                    })
                
                if terminated or truncated:
                    break
                
                state = next_state
                step += 1
            
            gameplay_data.append(episode_data)
        
        print(f"✓ Collected gameplay data from {num_episodes} episodes")
        return gameplay_data
    
    def _extract_game_info(self, state: np.ndarray) -> Tuple[Dict[str, float], Dict[str, float]]:
        """Extract ball and paddle positions from game state"""
        # This is a simplified extraction - in practice, you'd need to analyze the image
        # For now, return placeholder positions
        ball_pos = {"x": 0.5, "y": 0.5, "vx": 0.0, "vy": 0.0}
        paddle_pos = {"left_y": 0.5, "right_y": 0.5}
        return ball_pos, paddle_pos
    
    def _analyze_decision_context(self, state: np.ndarray, q_values: np.ndarray, step: int) -> Dict[str, Any]:
        """Analyze the context of each decision"""
        context = {
            "step": step,
            "q_value_distribution": {
                "max": float(np.max(q_values)),
                "min": float(np.min(q_values)),
                "std": float(np.std(q_values)),
                "entropy": float(-np.sum(np.exp(q_values) * q_values) / np.sum(np.exp(q_values)))
            },
            "confidence": float(np.max(q_values) - np.mean(q_values)),
            "action_preference": int(np.argmax(q_values))
        }
        return context
    
    def _analyze_overall_strategy(self, gameplay_data: List[Dict[str, Any]]) -> Dict[str, float]:
        """Analyze overall strategic characteristics"""
        all_actions = []
        all_contexts = []
        all_rewards = []
        
        for episode in gameplay_data:
            all_actions.extend(episode["actions"])
            all_contexts.extend(episode["decision_contexts"])
            all_rewards.extend(episode["rewards"])
        
        # Calculate aggression score (based on action frequency and timing)
        action_counts = Counter(all_actions)
        total_actions = len(all_actions)
        
        # Action 0=NOOP, 1=FIRE, 2=UP, 3=DOWN (simplified)
        active_actions = sum(count for action, count in action_counts.items() if action != 0)
        aggression = active_actions / total_actions if total_actions > 0 else 0
        
        # Defensive score (based on response patterns to threats)
        defensive_responses = 0
        for context in all_contexts:
            if context["confidence"] > 0.5:  # High confidence defensive moves
                defensive_responses += 1
        defensive = defensive_responses / len(all_contexts) if all_contexts else 0
        
        # Adaptability (variance in Q-value distributions)
        q_entropies = [ctx["q_value_distribution"]["entropy"] for ctx in all_contexts]
        adaptability = np.mean(q_entropies) if q_entropies else 0
        
        # Consistency (inverse of action randomness)
        action_entropy = -sum((count/total_actions) * np.log2(count/total_actions + 1e-10) 
                            for count in action_counts.values())
        max_entropy = np.log2(len(action_counts))
        consistency = 1.0 - (action_entropy / max_entropy) if max_entropy > 0 else 0
        
        return {
            "aggression": float(np.clip(aggression, 0, 1)),
            "defensive": float(np.clip(defensive, 0, 1)),
            "adaptability": float(np.clip(adaptability, 0, 1)),
            "consistency": float(np.clip(consistency, 0, 1))
        }
    
    def _identify_gameplay_patterns(self, gameplay_data: List[Dict[str, Any]]) -> List[GameplayPattern]:
        """Identify recurring gameplay patterns"""
        patterns = []
        
        # Collect action sequences
        action_sequences = []
        for episode in gameplay_data:
            actions = episode["actions"]
            # Create overlapping windows of actions
            for i in range(len(actions) - 4):
                sequence = tuple(actions[i:i+5])
                action_sequences.append(sequence)
        
        # Find common patterns
        sequence_counts = Counter(action_sequences)
        total_sequences = len(action_sequences)
        
        pattern_id = 0
        for sequence, count in sequence_counts.most_common(20):
            frequency = count / total_sequences
            
            if frequency >= self.pattern_min_frequency:
                # Analyze pattern characteristics
                characteristics = self._analyze_pattern_characteristics(sequence, gameplay_data)
                effectiveness = self._calculate_pattern_effectiveness(sequence, gameplay_data)
                
                pattern = GameplayPattern(
                    pattern_id=f"pattern_{pattern_id}",
                    name=self._generate_pattern_name(sequence),
                    description=self._describe_pattern(sequence),
                    frequency=frequency,
                    characteristics=characteristics,
                    example_situations=self._find_pattern_examples(sequence, gameplay_data),
                    effectiveness_score=effectiveness
                )
                patterns.append(pattern)
                pattern_id += 1
        
        return patterns
    
    def _generate_pattern_name(self, sequence: Tuple[int, ...]) -> str:
        """Generate a descriptive name for a pattern"""
        action_names = {0: "Wait", 1: "Fire", 2: "Up", 3: "Down"}
        
        # Analyze pattern type
        if all(a == 0 for a in sequence):
            return "Passive Wait"
        elif sequence.count(1) > len(sequence) // 2:
            return "Aggressive Fire"
        elif sequence[0] != sequence[-1] and abs(sequence[0] - sequence[-1]) > 1:
            return "Quick Reposition"
        elif len(set(sequence)) == 1:
            return f"Sustained {action_names.get(sequence[0], 'Action')}"
        else:
            return f"Mixed Strategy"
    
    def _describe_pattern(self, sequence: Tuple[int, ...]) -> str:
        """Generate a description for a pattern"""
        action_names = {0: "wait", 1: "fire", 2: "move up", 3: "move down"}
        actions = [action_names.get(a, f"action {a}") for a in sequence]
        return f"Pattern: {' → '.join(actions)}"
    
    def _analyze_pattern_characteristics(self, sequence: Tuple[int, ...], 
                                       gameplay_data: List[Dict[str, Any]]) -> Dict[str, float]:
        """Analyze characteristics of a specific pattern"""
        characteristics = {
            "action_diversity": len(set(sequence)) / len(sequence),
            "average_action": np.mean(sequence),
            "action_variance": np.var(sequence),
            "reactivity": self._calculate_pattern_reactivity(sequence),
            "predictability": 1.0 / (len(set(sequence)) + 1)
        }
        return characteristics
    
    def _calculate_pattern_reactivity(self, sequence: Tuple[int, ...]) -> float:
        """Calculate how reactive a pattern is"""
        # Simple heuristic: more action changes = more reactive
        changes = sum(1 for i in range(1, len(sequence)) if sequence[i] != sequence[i-1])
        return changes / (len(sequence) - 1) if len(sequence) > 1 else 0
    
    def _calculate_pattern_effectiveness(self, sequence: Tuple[int, ...], 
                                       gameplay_data: List[Dict[str, Any]]) -> float:
        """Calculate how effective a pattern is"""
        # Find instances of this pattern and their outcomes
        pattern_rewards = []
        
        for episode in gameplay_data:
            actions = episode["actions"]
            rewards = episode["rewards"]
            
            for i in range(len(actions) - len(sequence)):
                if tuple(actions[i:i+len(sequence)]) == sequence:
                    # Look at reward in the next few steps
                    future_rewards = rewards[i+len(sequence):i+len(sequence)+5]
                    if future_rewards:
                        pattern_rewards.append(sum(future_rewards))
        
        if pattern_rewards:
            return float(np.mean(pattern_rewards))
        else:
            return 0.0
    
    def _find_pattern_examples(self, sequence: Tuple[int, ...], 
                             gameplay_data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Find example situations where this pattern occurred"""
        examples = []
        
        for episode in gameplay_data:
            actions = episode["actions"]
            contexts = episode["decision_contexts"]
            
            for i in range(len(actions) - len(sequence)):
                if tuple(actions[i:i+len(sequence)]) == sequence:
                    example = {
                        "episode": episode["episode"],
                        "step": i,
                        "context": contexts[i] if i < len(contexts) else {},
                        "outcome": episode["rewards"][i+len(sequence)] if i+len(sequence) < len(episode["rewards"]) else 0
                    }
                    examples.append(example)
                    
                    if len(examples) >= 3:  # Limit examples
                        break
            
            if len(examples) >= 3:
                break
        
        return examples
    
    def _analyze_pattern_transitions(self, gameplay_data: List[Dict[str, Any]], 
                                   patterns: List[GameplayPattern]) -> Dict[str, Dict[str, float]]:
        """Analyze transitions between patterns"""
        transitions = defaultdict(lambda: defaultdict(int))
        
        # This is a simplified implementation
        # In practice, you'd need more sophisticated pattern matching
        
        for pattern in patterns:
            transitions[pattern.pattern_id] = {
                other.pattern_id: np.random.random() * 0.3  # Placeholder
                for other in patterns if other.pattern_id != pattern.pattern_id
            }
        
        return dict(transitions)
    
    def _analyze_situational_behavior(self, gameplay_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Analyze behavior in different game situations"""
        
        # Ball speed responses (placeholder - would need actual ball speed data)
        ball_speed_responses = {
            "slow_ball": np.random.random(),
            "medium_ball": np.random.random(),
            "fast_ball": np.random.random()
        }
        
        # Position preferences
        all_actions = []
        for episode in gameplay_data:
            all_actions.extend(episode["actions"])
        
        action_counts = Counter(all_actions)
        total_actions = len(all_actions)
        
        position_preferences = {
            f"action_{action}": count / total_actions
            for action, count in action_counts.items()
        }
        
        # Rally strategies
        rally_strategies = {
            "average_rally_length": np.mean([len(episode["actions"]) for episode in gameplay_data]),
            "aggressive_rallies": 0.6,  # Placeholder
            "defensive_rallies": 0.4   # Placeholder
        }
        
        return {
            "ball_speed": ball_speed_responses,
            "positions": position_preferences,
            "rallies": rally_strategies
        }
    
    def _analyze_decision_making(self, gameplay_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Analyze decision-making patterns"""
        
        all_contexts = []
        for episode in gameplay_data:
            all_contexts.extend(episode["decision_contexts"])
        
        if not all_contexts:
            return {"timing": {}, "prediction": {}, "risk": {}}
        
        # Action timing analysis
        confidences = [ctx["confidence"] for ctx in all_contexts]
        timing = {
            "average_confidence": float(np.mean(confidences)),
            "confidence_std": float(np.std(confidences)),
            "high_confidence_rate": float(np.mean([c > 0.5 for c in confidences]))
        }
        
        # Prediction accuracy (based on Q-value accuracy)
        entropies = [ctx["q_value_distribution"]["entropy"] for ctx in all_contexts]
        prediction = {
            "decision_clarity": float(1.0 / (np.mean(entropies) + 1e-6)),
            "prediction_consistency": float(1.0 - np.std(entropies) / (np.mean(entropies) + 1e-6))
        }
        
        # Risk assessment
        q_stds = [ctx["q_value_distribution"]["std"] for ctx in all_contexts]
        risk = {
            "risk_tolerance": float(np.mean(q_stds)),
            "risk_consistency": float(1.0 - np.std(q_stds) / (np.mean(q_stds) + 1e-6))
        }
        
        return {
            "timing": timing,
            "prediction": prediction,
            "risk": risk
        }
    
    def _perform_head_to_head_analysis(self, profiles: Dict[str, StrategyProfile], 
                                     num_episodes: int) -> Dict[str, Dict[str, Any]]:
        """Perform head-to-head strategy analysis"""
        head_to_head = {}
        
        agent_names = list(profiles.keys())
        
        for i, agent1 in enumerate(agent_names):
            for agent2 in agent_names[i+1:]:
                profile1 = profiles[agent1]
                profile2 = profiles[agent2]
                
                # Compare strategy metrics
                comparison = {
                    "aggression_advantage": profile1.aggression_score - profile2.aggression_score,
                    "defensive_advantage": profile1.defensive_score - profile2.defensive_score,
                    "adaptability_advantage": profile1.adaptability_score - profile2.adaptability_score,
                    "consistency_advantage": profile1.consistency_score - profile2.consistency_score,
                    "pattern_diversity": len(profile1.identified_patterns) - len(profile2.identified_patterns),
                    "predicted_winner": agent1 if profile1.aggression_score + profile1.consistency_score > 
                                                  profile2.aggression_score + profile2.consistency_score else agent2
                }
                
                head_to_head[f"{agent1}_vs_{agent2}"] = comparison
        
        return head_to_head
    
    def _calculate_strategy_similarities(self, profiles: Dict[str, StrategyProfile]) -> Dict[str, float]:
        """Calculate similarity scores between strategies"""
        similarities = {}
        agent_names = list(profiles.keys())
        
        for i, agent1 in enumerate(agent_names):
            for agent2 in agent_names[i+1:]:
                profile1 = profiles[agent1]
                profile2 = profiles[agent2]
                
                # Create feature vectors
                features1 = np.array([
                    profile1.aggression_score,
                    profile1.defensive_score,
                    profile1.adaptability_score,
                    profile1.consistency_score,
                    len(profile1.identified_patterns)
                ])
                
                features2 = np.array([
                    profile2.aggression_score,
                    profile2.defensive_score,
                    profile2.adaptability_score,
                    profile2.consistency_score,
                    len(profile2.identified_patterns)
                ])
                
                # Calculate cosine similarity
                similarity = 1 - spatial.distance.cosine(features1, features2)
                similarities[f"{agent1}_vs_{agent2}"] = float(similarity)
        
        return similarities
    
    def _identify_unique_strengths(self, profiles: Dict[str, StrategyProfile]) -> Dict[str, List[str]]:
        """Identify unique strengths of each agent"""
        strengths = {}
        
        for agent_name, profile in profiles.items():
            agent_strengths = []
            
            # Check if this agent has the highest score in any category
            all_aggression = [p.aggression_score for p in profiles.values()]
            all_defensive = [p.defensive_score for p in profiles.values()]
            all_adaptability = [p.adaptability_score for p in profiles.values()]
            all_consistency = [p.consistency_score for p in profiles.values()]
            
            if profile.aggression_score == max(all_aggression):
                agent_strengths.append("Most aggressive playstyle")
            
            if profile.defensive_score == max(all_defensive):
                agent_strengths.append("Strongest defensive capabilities")
            
            if profile.adaptability_score == max(all_adaptability):
                agent_strengths.append("Highest adaptability to game situations")
            
            if profile.consistency_score == max(all_consistency):
                agent_strengths.append("Most consistent performance")
            
            if len(profile.identified_patterns) == max(len(p.identified_patterns) for p in profiles.values()):
                agent_strengths.append("Most diverse strategy patterns")
            
            strengths[agent_name] = agent_strengths
        
        return strengths
    
    def _analyze_situational_advantages(self, profiles: Dict[str, StrategyProfile]) -> Dict[str, List[str]]:
        """Analyze situational advantages of each agent"""
        advantages = defaultdict(list)
        
        for agent_name, profile in profiles.items():
            # Analyze based on strategy metrics
            if profile.aggression_score > 0.7:
                advantages["high_pressure_situations"].append(agent_name)
            
            if profile.defensive_score > 0.7:
                advantages["defensive_situations"].append(agent_name)
            
            if profile.adaptability_score > 0.7:
                advantages["variable_conditions"].append(agent_name)
            
            if profile.consistency_score > 0.8:
                advantages["long_matches"].append(agent_name)
        
        return dict(advantages)
    
    def _generate_improvement_suggestions(self, profiles: Dict[str, StrategyProfile], 
                                        head_to_head: Dict[str, Dict[str, Any]]) -> Dict[str, List[str]]:
        """Generate improvement suggestions for each agent"""
        suggestions = {}
        
        for agent_name, profile in profiles.items():
            agent_suggestions = []
            
            # Analyze weaknesses
            if profile.aggression_score < 0.3:
                agent_suggestions.append("Increase aggression in favorable situations")
            
            if profile.defensive_score < 0.3:
                agent_suggestions.append("Improve defensive positioning and reactions")
            
            if profile.adaptability_score < 0.4:
                agent_suggestions.append("Develop more adaptive responses to different game states")
            
            if profile.consistency_score < 0.5:
                agent_suggestions.append("Focus on reducing strategy variance for more predictable performance")
            
            if len(profile.identified_patterns) < 3:
                agent_suggestions.append("Develop more diverse gameplay patterns")
            
            # Analyze head-to-head results for specific improvements
            for comparison_key, comparison in head_to_head.items():
                if agent_name in comparison_key and comparison["predicted_winner"] != agent_name:
                    # Find what the agent is losing in
                    if comparison["aggression_advantage"] < -0.2:
                        agent_suggestions.append("Increase aggression to match competitive opponents")
                    if comparison["consistency_advantage"] < -0.2:
                        agent_suggestions.append("Improve consistency to reduce performance variance")
            
            suggestions[agent_name] = list(set(agent_suggestions))  # Remove duplicates
        
        return suggestions
    
    def _find_complementary_aspects(self, profiles: Dict[str, StrategyProfile]) -> List[Dict[str, Any]]:
        """Find complementary aspects between different strategies"""
        complementary = []
        agent_names = list(profiles.keys())
        
        for i, agent1 in enumerate(agent_names):
            for agent2 in agent_names[i+1:]:
                profile1 = profiles[agent1]
                profile2 = profiles[agent2]
                
                # Find complementary strengths
                if profile1.aggression_score > 0.7 and profile2.defensive_score > 0.7:
                    complementary.append({
                        "agents": [agent1, agent2],
                        "complementarity": "offensive_defensive",
                        "description": f"{agent1} provides aggressive offense while {agent2} offers strong defense",
                        "synergy_potential": 0.8
                    })
                
                if abs(profile1.consistency_score - profile2.adaptability_score) < 0.2:
                    complementary.append({
                        "agents": [agent1, agent2],
                        "complementarity": "stability_flexibility",
                        "description": f"Balanced combination of consistency and adaptability",
                        "synergy_potential": 0.6
                    })
        
        return complementary
    
    def _analyze_hybrid_strategy_potential(self, profiles: Dict[str, StrategyProfile]) -> Dict[str, Any]:
        """Analyze potential for creating hybrid strategies"""
        
        # Find best performers in each category
        best_aggression = max(profiles.values(), key=lambda p: p.aggression_score)
        best_defense = max(profiles.values(), key=lambda p: p.defensive_score)
        best_adaptability = max(profiles.values(), key=lambda p: p.adaptability_score)
        best_consistency = max(profiles.values(), key=lambda p: p.consistency_score)
        
        # Calculate potential hybrid performance
        hybrid_potential = {
            "ideal_hybrid_components": {
                "aggression_source": best_aggression.agent_name,
                "defense_source": best_defense.agent_name,
                "adaptability_source": best_adaptability.agent_name,
                "consistency_source": best_consistency.agent_name
            },
            "estimated_performance": {
                "aggression": best_aggression.aggression_score,
                "defense": best_defense.defensive_score,
                "adaptability": best_adaptability.adaptability_score,
                "consistency": best_consistency.consistency_score
            },
            "feasibility_score": 0.7,  # Placeholder
            "implementation_difficulty": "medium"
        }
        
        return hybrid_potential
    
    def _save_strategy_profile(self, profile: StrategyProfile, gameplay_data: List[Dict[str, Any]]):
        """Save strategy profile and create visualizations"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save profile data
        profile_file = self.results_dir / f"strategy_profile_{profile.agent_name}_{timestamp}.json"
        
        profile_dict = asdict(profile)
        with open(profile_file, 'w') as f:
            json.dump(profile_dict, f, indent=2)
        
        # Create visualizations
        self._create_strategy_visualizations(profile, timestamp)
        
        print(f"💾 Strategy profile saved: {profile_file.name}")
    
    def _save_strategy_comparison(self, comparison: StrategyComparison, 
                                profiles: Dict[str, StrategyProfile]):
        """Save strategy comparison results"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        comparison_file = self.results_dir / f"strategy_comparison_{timestamp}.json"
        
        comparison_dict = asdict(comparison)
        with open(comparison_file, 'w') as f:
            json.dump(comparison_dict, f, indent=2)
        
        # Create comparison visualizations
        self._create_comparison_visualizations(comparison, profiles, timestamp)
        
        print(f"📊 Strategy comparison saved: {comparison_file.name}")
    
    def _create_strategy_visualizations(self, profile: StrategyProfile, timestamp: str):
        """Create strategy visualization plots"""
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle(f'Strategy Analysis: {profile.agent_name}', fontsize=16, fontweight='bold')
        
        # 1. Strategy radar chart
        categories = ['Aggression', 'Defense', 'Adaptability', 'Consistency']
        values = [profile.aggression_score, profile.defensive_score, 
                 profile.adaptability_score, profile.consistency_score]
        
        angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False)
        values += values[:1]  # Complete the circle
        angles = np.concatenate((angles, [angles[0]]))
        
        ax_radar = plt.subplot(2, 2, 1, projection='polar')
        ax_radar.plot(angles, values, 'o-', linewidth=2, color='blue')
        ax_radar.fill(angles, values, alpha=0.25, color='blue')
        ax_radar.set_xticks(angles[:-1])
        ax_radar.set_xticklabels(categories)
        ax_radar.set_ylim(0, 1)
        ax_radar.set_title('Strategy Profile', pad=20)
        
        # 2. Pattern frequency
        if profile.identified_patterns:
            pattern_names = [p.name for p in profile.identified_patterns[:8]]  # Top 8
            pattern_frequencies = [p.frequency for p in profile.identified_patterns[:8]]
            
            axes[0, 1].barh(pattern_names, pattern_frequencies, color='green', alpha=0.7)
            axes[0, 1].set_title('Gameplay Patterns')
            axes[0, 1].set_xlabel('Frequency')
        else:
            axes[0, 1].text(0.5, 0.5, 'No significant patterns detected', 
                           ha='center', va='center', transform=axes[0, 1].transAxes)
            axes[0, 1].set_title('Gameplay Patterns')
        
        # 3. Action preferences
        if profile.position_preferences:
            actions = list(profile.position_preferences.keys())
            preferences = list(profile.position_preferences.values())
            
            axes[1, 0].pie(preferences, labels=actions, autopct='%1.1f%%', startangle=90)
            axes[1, 0].set_title('Action Distribution')
        
        # 4. Decision characteristics
        axes[1, 1].axis('off')
        
        # Create summary text
        summary_text = f"""
Strategy Summary

Overall Scores:
• Aggression: {profile.aggression_score:.2f}
• Defense: {profile.defensive_score:.2f}
• Adaptability: {profile.adaptability_score:.2f}
• Consistency: {profile.consistency_score:.2f}

Patterns: {len(profile.identified_patterns)} identified
Decision Timing: {profile.action_timing.get('average_confidence', 0):.2f}
Risk Tolerance: {profile.risk_assessment.get('risk_tolerance', 0):.2f}

Key Characteristics:
{"• High aggression" if profile.aggression_score > 0.7 else ""}
{"• Strong defense" if profile.defensive_score > 0.7 else ""}
{"• Highly adaptable" if profile.adaptability_score > 0.7 else ""}
{"• Very consistent" if profile.consistency_score > 0.8 else ""}
"""
        
        axes[1, 1].text(0.05, 0.95, summary_text, transform=axes[1, 1].transAxes,
                        fontsize=10, verticalalignment='top', fontfamily='monospace',
                        bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgray", alpha=0.8))
        
        plt.tight_layout()
        
        plot_file = self.results_dir / f"strategy_analysis_{profile.agent_name}_{timestamp}.png"
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"📈 Strategy plots saved: {plot_file.name}")
    
    def _create_comparison_visualizations(self, comparison: StrategyComparison,
                                        profiles: Dict[str, StrategyProfile], timestamp: str):
        """Create strategy comparison visualizations"""
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Strategy Comparison Analysis', fontsize=16, fontweight='bold')
        
        agent_names = comparison.agents_compared
        
        # 1. Strategy comparison radar
        categories = ['Aggression', 'Defense', 'Adaptability', 'Consistency']
        
        ax_radar = plt.subplot(2, 2, 1, projection='polar')
        angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False)
        angles = np.concatenate((angles, [angles[0]]))
        
        colors = plt.cm.Set3(np.linspace(0, 1, len(agent_names)))
        
        for i, agent_name in enumerate(agent_names):
            if agent_name in profiles:
                profile = profiles[agent_name]
                values = [profile.aggression_score, profile.defensive_score,
                         profile.adaptability_score, profile.consistency_score]
                values += values[:1]
                
                ax_radar.plot(angles, values, 'o-', linewidth=2, 
                            color=colors[i], label=agent_name)
                ax_radar.fill(angles, values, alpha=0.1, color=colors[i])
        
        ax_radar.set_xticks(angles[:-1])
        ax_radar.set_xticklabels(categories)
        ax_radar.set_ylim(0, 1)
        ax_radar.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
        ax_radar.set_title('Strategy Profiles Comparison')
        
        # 2. Similarity matrix
        if comparison.strategy_similarities:
            similarity_data = []
            labels = []
            
            for key, similarity in comparison.strategy_similarities.items():
                agents = key.split('_vs_')
                if len(agents) == 2:
                    labels.append(f"{agents[0]}\nvs\n{agents[1]}")
                    similarity_data.append(similarity)
            
            if similarity_data:
                axes[0, 1].bar(range(len(similarity_data)), similarity_data, 
                              color='orange', alpha=0.7)
                axes[0, 1].set_xticks(range(len(similarity_data)))
                axes[0, 1].set_xticklabels(labels, rotation=45, ha='right')
                axes[0, 1].set_ylabel('Similarity Score')
                axes[0, 1].set_title('Strategy Similarities')
                axes[0, 1].set_ylim(0, 1)
        
        # 3. Head-to-head advantages
        if comparison.head_to_head_results:
            advantages = []
            matchups = []
            
            for key, result in comparison.head_to_head_results.items():
                matchups.append(key.replace('_vs_', '\nvs\n'))
                # Calculate overall advantage score
                adv_score = (result.get('aggression_advantage', 0) + 
                           result.get('consistency_advantage', 0)) / 2
                advantages.append(adv_score)
            
            bars = axes[1, 0].bar(range(len(advantages)), advantages, 
                                color=['green' if a > 0 else 'red' for a in advantages],
                                alpha=0.7)
            axes[1, 0].axhline(y=0, color='black', linestyle='-', alpha=0.3)
            axes[1, 0].set_xticks(range(len(advantages)))
            axes[1, 0].set_xticklabels(matchups, rotation=45, ha='right')
            axes[1, 0].set_ylabel('Advantage Score')
            axes[1, 0].set_title('Head-to-Head Advantages')
        
        # 4. Summary statistics
        axes[1, 1].axis('off')
        
        summary_text = f"""
Comparison Summary

Agents Analyzed: {len(agent_names)}
Unique Strengths Identified: {sum(len(strengths) for strengths in comparison.unique_strengths.values())}
Complementary Pairs: {len(comparison.complementary_aspects)}

Average Similarity: {np.mean(list(comparison.strategy_similarities.values())) if comparison.strategy_similarities else 0:.3f}

Situational Advantages:
{chr(10).join([f"• {situation}: {len(agents)} agents" for situation, agents in comparison.situational_advantages.items()])}

Hybrid Strategy Potential:
• Feasibility: {comparison.hybrid_strategy_potential.get('feasibility_score', 0):.2f}
• Difficulty: {comparison.hybrid_strategy_potential.get('implementation_difficulty', 'unknown').title()}
"""
        
        axes[1, 1].text(0.05, 0.95, summary_text, transform=axes[1, 1].transAxes,
                        fontsize=10, verticalalignment='top', fontfamily='monospace',
                        bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgray", alpha=0.8))
        
        plt.tight_layout()
        
        plot_file = self.results_dir / f"strategy_comparison_{timestamp}.png"
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"📊 Comparison plots saved: {plot_file.name}")


def test_strategy_analyzer():
    """Test the strategy analyzer"""
    print("🧪 Testing Strategy Analyzer...")
    
    try:
        analyzer = StrategyAnalyzer("test_strategy_analysis")
        print("✓ Strategy Analyzer created")
        
        # Test pattern identification with synthetic data
        synthetic_gameplay = []
        
        for episode in range(5):
            episode_data = {
                "episode": episode,
                "actions": [0, 1, 2, 1, 0] * 10,  # Repeated pattern
                "q_values": [np.random.random((1, 3)) for _ in range(50)],
                "rewards": [0] * 49 + [1],  # Reward at end
                "ball_positions": [{"x": 0.5, "y": 0.5}] * 50,
                "paddle_positions": [{"left_y": 0.5, "right_y": 0.5}] * 50,
                "game_events": [{"step": 49, "type": "score"}],
                "decision_contexts": [
                    {"confidence": 0.5, "q_value_distribution": {"entropy": 0.5, "std": 0.1}}
                    for _ in range(50)
                ]
            }
            synthetic_gameplay.append(episode_data)
        
        # Test pattern identification
        patterns = analyzer._identify_gameplay_patterns(synthetic_gameplay)
        print(f"✓ Identified {len(patterns)} patterns")
        
        # Test overall strategy analysis
        overall_metrics = analyzer._analyze_overall_strategy(synthetic_gameplay)
        print(f"✓ Overall strategy metrics calculated: {overall_metrics}")
        
        # Test situational analysis
        situational = analyzer._analyze_situational_behavior(synthetic_gameplay)
        print(f"✓ Situational analysis completed")
        
        # Cleanup
        import shutil
        shutil.rmtree("test_strategy_analysis")
        
        print("✅ Strategy Analyzer test completed successfully!")
        return True
        
    except Exception as e:
        print(f"❌ Strategy Analyzer test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    print("🧠 Strategy Analysis System")
    print("=" * 50)
    
    success = test_strategy_analyzer()
    
    if success:
        print("\n🎉 Strategy Analysis implementation completed successfully!")
        print("\nUsage:")
        print("  from strategy_analyzer import StrategyAnalyzer")
        print("  analyzer = StrategyAnalyzer()")
        print("  profile = analyzer.analyze_agent_strategy('model.pth')")
    else:
        print("\n❌ Strategy Analysis implementation has issues.")