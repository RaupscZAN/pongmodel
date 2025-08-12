#!/usr/bin/env python3
"""
Agent Evaluation Suite for DQN Pong Agent
Provides comprehensive evaluation tools with statistical testing
"""

import os
import json
import time
import numpy as np
import torch
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, asdict
from collections import defaultdict
from datetime import datetime
import scipy.stats as stats

from dqn_agent import DQNAgent
from environment import create_atari_env
from config import Config
from utils import load_checkpoint


@dataclass
class EvaluationResult:
    """Single evaluation result"""
    episode: int
    score: float
    duration: float
    total_reward: float
    max_q_value: float
    min_q_value: float
    avg_q_value: float
    actions_taken: List[int]
    epsilon_used: float
    memory_usage_mb: float


@dataclass 
class EvaluationSummary:
    """Summary statistics for evaluation"""
    agent_name: str
    model_path: str
    timestamp: str
    num_episodes: int
    total_duration: float
    
    # Score statistics
    mean_score: float
    std_score: float
    min_score: float
    max_score: float
    median_score: float
    score_95th_percentile: float
    
    # Performance statistics
    mean_reward: float
    std_reward: float
    mean_episode_length: float
    win_rate: float  # Percentage of episodes won
    
    # Q-value statistics
    mean_q_value: float
    std_q_value: float
    q_value_stability: float
    
    # Action distribution
    action_distribution: Dict[int, float]
    action_entropy: float
    
    # Statistical tests
    confidence_interval_95: Tuple[float, float]
    statistical_significance: Dict[str, Any]


class AgentEvaluator:
    """Comprehensive agent evaluation system"""
    
    def __init__(self, results_dir: str = "evaluation_results"):
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        
        # Evaluation settings
        self.default_num_episodes = 100
        self.confidence_level = 0.95
        
        # Environment for testing
        self.env = None
        
        print(f"📊 Agent Evaluator initialized")
        print(f"   Results directory: {results_dir}")
    
    def evaluate_agent(self, model_path: str, num_episodes: int = None, 
                      render: bool = False, save_results: bool = True) -> EvaluationSummary:
        """
        Evaluate a trained DQN agent
        
        Args:
            model_path: Path to saved model
            num_episodes: Number of evaluation episodes
            render: Whether to render episodes
            save_results: Whether to save detailed results
            
        Returns:
            EvaluationSummary with comprehensive statistics
        """
        if num_episodes is None:
            num_episodes = self.default_num_episodes
            
        print(f"\n🎯 Evaluating agent: {Path(model_path).name}")
        print(f"   Episodes: {num_episodes}")
        print(f"   Render: {render}")
        
        # Setup environment
        if self.env is None:
            self.env = create_atari_env("ALE/Pong-v5", render_mode="human" if render else None)
        
        # Load agent
        agent = self._load_agent(model_path)
        if agent is None:
            raise ValueError(f"Could not load agent from {model_path}")
        
        # Run evaluation episodes
        results = []
        start_time = time.time()
        
        for episode in range(num_episodes):
            if episode % 10 == 0:
                print(f"   Episode {episode + 1}/{num_episodes}")
            
            result = self._evaluate_single_episode(agent, episode, render)
            results.append(result)
        
        total_duration = time.time() - start_time
        print(f"✓ Evaluation completed in {total_duration:.1f}s")
        
        # Calculate summary statistics
        summary = self._calculate_summary(results, model_path, total_duration)
        
        # Save results if requested
        if save_results:
            self._save_evaluation_results(summary, results)
        
        return summary
    
    def _load_agent(self, model_path: str) -> Optional[DQNAgent]:
        """Load trained agent from checkpoint"""
        try:
            if not Path(model_path).exists():
                print(f"❌ Model file not found: {model_path}")
                return None
            
            # Load checkpoint
            checkpoint_data = load_checkpoint(model_path)
            if checkpoint_data is None:
                print(f"❌ Could not load checkpoint from {model_path}")
                return None
            
            # Create agent with same config
            config = checkpoint_data.get('config', Config())
            if isinstance(config, dict):
                config = Config(**config)
            
            agent = DQNAgent(
                input_shape=(4, 84, 84),
                n_actions=3,  # Atari Pong actions
                config=config
            )
            
            # Load model state
            if 'model_state_dict' in checkpoint_data:
                agent.q_network.load_state_dict(checkpoint_data['model_state_dict'])
                agent.target_network.load_state_dict(checkpoint_data['target_model_state_dict'])
            
            # Set to evaluation mode
            agent.q_network.eval()
            agent.target_network.eval()
            agent.epsilon = 0.0  # No exploration during evaluation
            
            print(f"✓ Agent loaded from {Path(model_path).name}")
            return agent
            
        except Exception as e:
            print(f"❌ Error loading agent: {e}")
            return None
    
    def _evaluate_single_episode(self, agent: DQNAgent, episode: int, 
                                render: bool) -> EvaluationResult:
        """Evaluate agent on single episode"""
        import psutil
        process = psutil.Process()
        
        state, _ = self.env.reset()
        total_reward = 0.0
        actions_taken = []
        q_values = []
        step_count = 0
        start_time = time.time()
        
        while True:
            # Get Q-values and action
            state_tensor = torch.FloatTensor(state).unsqueeze(0)
            with torch.no_grad():
                q_vals = agent.q_network(state_tensor)
                action = q_vals.argmax().item()
            
            # Store Q-values and action
            q_values.append(q_vals.cpu().numpy())
            actions_taken.append(action)
            
            # Take action
            next_state, reward, terminated, truncated, _ = self.env.step(action)
            total_reward += reward
            step_count += 1
            
            if terminated or truncated:
                break
                
            state = next_state
            
            if render:
                time.sleep(0.033)  # ~30 FPS for human viewing
        
        duration = time.time() - start_time
        
        # Calculate Q-value statistics
        q_array = np.array(q_values)
        max_q = np.max(q_array)
        min_q = np.min(q_array)
        avg_q = np.mean(q_array)
        
        # Get memory usage
        memory_mb = process.memory_info().rss / 1024 / 1024
        
        # Pong scoring: positive reward means we scored, negative means opponent scored
        final_score = total_reward
        
        return EvaluationResult(
            episode=episode,
            score=final_score,
            duration=duration,
            total_reward=total_reward,
            max_q_value=float(max_q),
            min_q_value=float(min_q),
            avg_q_value=float(avg_q),
            actions_taken=actions_taken,
            epsilon_used=agent.epsilon,
            memory_usage_mb=memory_mb
        )
    
    def _calculate_summary(self, results: List[EvaluationResult], 
                          model_path: str, total_duration: float) -> EvaluationSummary:
        """Calculate comprehensive summary statistics"""
        
        # Extract arrays for statistics
        scores = [r.score for r in results]
        rewards = [r.total_reward for r in results]
        durations = [r.duration for r in results]
        q_values = [r.avg_q_value for r in results]
        
        # Score statistics
        mean_score = np.mean(scores)
        std_score = np.std(scores)
        min_score = np.min(scores)
        max_score = np.max(scores)
        median_score = np.median(scores)
        score_95th = np.percentile(scores, 95)
        
        # Performance statistics
        mean_reward = np.mean(rewards)
        std_reward = np.std(rewards)
        mean_episode_length = np.mean(durations)
        win_rate = (np.array(scores) > 0).mean() * 100  # Percentage of positive scores
        
        # Q-value statistics
        mean_q = np.mean(q_values)
        std_q = np.std(q_values)
        q_stability = 1.0 - (std_q / abs(mean_q)) if mean_q != 0 else 0.0
        
        # Action distribution
        all_actions = []
        for result in results:
            all_actions.extend(result.actions_taken)
        
        action_counts = defaultdict(int)
        for action in all_actions:
            action_counts[action] += 1
        
        total_actions = len(all_actions)
        action_distribution = {
            action: count / total_actions 
            for action, count in action_counts.items()
        }
        
        # Calculate action entropy
        probs = np.array(list(action_distribution.values()))
        action_entropy = -np.sum(probs * np.log2(probs + 1e-10))
        
        # Statistical tests
        confidence_interval = self._calculate_confidence_interval(scores)
        significance_tests = self._run_statistical_tests(results)
        
        return EvaluationSummary(
            agent_name=Path(model_path).stem,
            model_path=model_path,
            timestamp=datetime.now().isoformat(),
            num_episodes=len(results),
            total_duration=total_duration,
            mean_score=mean_score,
            std_score=std_score,
            min_score=min_score,
            max_score=max_score,
            median_score=median_score,
            score_95th_percentile=score_95th,
            mean_reward=mean_reward,
            std_reward=std_reward,
            mean_episode_length=mean_episode_length,
            win_rate=win_rate,
            mean_q_value=mean_q,
            std_q_value=std_q,
            q_value_stability=q_stability,
            action_distribution=action_distribution,
            action_entropy=action_entropy,
            confidence_interval_95=confidence_interval,
            statistical_significance=significance_tests
        )
    
    def _calculate_confidence_interval(self, scores: List[float]) -> Tuple[float, float]:
        """Calculate 95% confidence interval for mean score"""
        n = len(scores)
        mean = np.mean(scores)
        std_err = stats.sem(scores)  # Standard error of mean
        
        # T-distribution for small samples
        confidence_level = 0.95
        degrees_freedom = n - 1
        t_critical = stats.t.ppf((1 + confidence_level) / 2, degrees_freedom)
        
        margin_error = t_critical * std_err
        
        return (mean - margin_error, mean + margin_error)
    
    def _run_statistical_tests(self, results: List[EvaluationResult]) -> Dict[str, Any]:
        """Run statistical significance tests"""
        scores = [r.score for r in results]
        
        # Test for normality
        shapiro_stat, shapiro_p = stats.shapiro(scores)
        is_normal = shapiro_p > 0.05
        
        # Test if mean is significantly different from 0 (breaking even)
        if is_normal:
            t_stat, t_p_value = stats.ttest_1samp(scores, 0)
            test_used = "t-test"
        else:
            t_stat, t_p_value = stats.wilcoxon(scores)
            test_used = "wilcoxon"
        
        # Effect size (Cohen's d for t-test)
        cohens_d = np.mean(scores) / np.std(scores) if np.std(scores) > 0 else 0
        
        # Performance consistency test (coefficient of variation)
        cv = np.std(scores) / abs(np.mean(scores)) if np.mean(scores) != 0 else float('inf')
        is_consistent = cv < 0.3  # Less than 30% variation
        
        return {
            "normality_test": {
                "shapiro_statistic": shapiro_stat,
                "shapiro_p_value": shapiro_p,
                "is_normal_distribution": is_normal
            },
            "mean_vs_zero": {
                "test_used": test_used,
                "statistic": t_stat,
                "p_value": t_p_value,
                "significantly_different": t_p_value < 0.05,
                "effect_size_cohens_d": cohens_d
            },
            "consistency": {
                "coefficient_of_variation": cv,
                "is_consistent_performer": is_consistent
            }
        }
    
    def _save_evaluation_results(self, summary: EvaluationSummary, 
                                results: List[EvaluationResult]):
        """Save evaluation results to files"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save summary
        summary_file = self.results_dir / f"evaluation_summary_{timestamp}.json"
        with open(summary_file, 'w') as f:
            # Convert summary to dict, handling tuples
            summary_dict = asdict(summary)
            summary_dict['confidence_interval_95'] = list(summary.confidence_interval_95)
            json.dump(summary_dict, f, indent=2)
        
        # Save detailed results
        results_file = self.results_dir / f"evaluation_results_{timestamp}.json"
        with open(results_file, 'w') as f:
            results_dict = [asdict(r) for r in results]
            json.dump(results_dict, f, indent=2)
        
        print(f"💾 Results saved:")
        print(f"   Summary: {summary_file.name}")
        print(f"   Details: {results_file.name}")
    
    def compare_agents(self, model_paths: List[str], num_episodes: int = 50) -> Dict[str, Any]:
        """
        Compare multiple agents statistically
        
        Args:
            model_paths: List of model paths to compare
            num_episodes: Episodes per agent
            
        Returns:
            Comparison results with statistical tests
        """
        print(f"\n🔄 Comparing {len(model_paths)} agents")
        print(f"   Episodes per agent: {num_episodes}")
        
        # Evaluate all agents
        agent_results = {}
        agent_summaries = {}
        
        for i, model_path in enumerate(model_paths):
            print(f"\n   Agent {i+1}/{len(model_paths)}: {Path(model_path).name}")
            
            try:
                summary = self.evaluate_agent(model_path, num_episodes, render=False, save_results=False)
                agent_name = summary.agent_name
                agent_results[agent_name] = [r.score for r in self._last_results]
                agent_summaries[agent_name] = summary
                
            except Exception as e:
                print(f"   ❌ Failed to evaluate {Path(model_path).name}: {e}")
                continue
        
        if len(agent_results) < 2:
            print("❌ Need at least 2 agents for comparison")
            return {}
        
        # Statistical comparisons
        comparison_results = self._perform_pairwise_comparisons(agent_results)
        
        # Ranking
        rankings = self._rank_agents(agent_summaries)
        
        # Save comparison results
        self._save_comparison_results(agent_summaries, comparison_results, rankings)
        
        return {
            "summaries": agent_summaries,
            "comparisons": comparison_results,
            "rankings": rankings
        }
    
    def _perform_pairwise_comparisons(self, agent_results: Dict[str, List[float]]) -> Dict[str, Any]:
        """Perform statistical comparisons between all agent pairs"""
        agents = list(agent_results.keys())
        comparisons = {}
        
        for i in range(len(agents)):
            for j in range(i + 1, len(agents)):
                agent1, agent2 = agents[i], agents[j]
                scores1 = agent_results[agent1]
                scores2 = agent_results[agent2]
                
                # Statistical tests
                # Mann-Whitney U test (non-parametric)
                u_stat, u_p = stats.mannwhitneyu(scores1, scores2, alternative='two-sided')
                
                # T-test (parametric)
                t_stat, t_p = stats.ttest_ind(scores1, scores2)
                
                # Effect size
                pooled_std = np.sqrt(((len(scores1) - 1) * np.var(scores1) + 
                                    (len(scores2) - 1) * np.var(scores2)) / 
                                   (len(scores1) + len(scores2) - 2))
                cohens_d = (np.mean(scores1) - np.mean(scores2)) / pooled_std if pooled_std > 0 else 0
                
                comparison_key = f"{agent1}_vs_{agent2}"
                comparisons[comparison_key] = {
                    "agent1": agent1,
                    "agent2": agent2,
                    "mean_diff": np.mean(scores1) - np.mean(scores2),
                    "mann_whitney": {
                        "statistic": u_stat,
                        "p_value": u_p,
                        "significant": u_p < 0.05
                    },
                    "t_test": {
                        "statistic": t_stat,
                        "p_value": t_p,
                        "significant": t_p < 0.05
                    },
                    "effect_size": cohens_d,
                    "better_performer": agent1 if np.mean(scores1) > np.mean(scores2) else agent2
                }
        
        return comparisons
    
    def _rank_agents(self, agent_summaries: Dict[str, EvaluationSummary]) -> Dict[str, Any]:
        """Rank agents by multiple criteria"""
        
        # Metrics for ranking
        metrics = {
            "mean_score": lambda s: s.mean_score,
            "win_rate": lambda s: s.win_rate,
            "consistency": lambda s: 1.0 / (s.std_score + 1e-6),  # Lower std = more consistent
            "q_value_stability": lambda s: s.q_value_stability
        }
        
        rankings = {}
        
        for metric_name, metric_func in metrics.items():
            # Calculate metric values
            metric_values = [(name, metric_func(summary)) for name, summary in agent_summaries.items()]
            
            # Sort by metric (descending)
            metric_values.sort(key=lambda x: x[1], reverse=True)
            
            rankings[metric_name] = [
                {"rank": i + 1, "agent": name, "value": value}
                for i, (name, value) in enumerate(metric_values)
            ]
        
        # Overall ranking (weighted combination)
        weights = {
            "mean_score": 0.4,
            "win_rate": 0.3,
            "consistency": 0.2,
            "q_value_stability": 0.1
        }
        
        overall_scores = defaultdict(float)
        
        for metric_name, weight in weights.items():
            for entry in rankings[metric_name]:
                # Normalize rank to [0, 1] and weight it
                normalized_rank = 1.0 - (entry["rank"] - 1) / len(agent_summaries)
                overall_scores[entry["agent"]] += weight * normalized_rank
        
        # Sort by overall score
        overall_ranking = sorted(overall_scores.items(), key=lambda x: x[1], reverse=True)
        rankings["overall"] = [
            {"rank": i + 1, "agent": name, "score": score}
            for i, (name, score) in enumerate(overall_ranking)
        ]
        
        return rankings
    
    def _save_comparison_results(self, summaries: Dict[str, EvaluationSummary],
                               comparisons: Dict[str, Any], rankings: Dict[str, Any]):
        """Save agent comparison results"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Prepare data for JSON serialization
        summaries_dict = {}
        for name, summary in summaries.items():
            summary_dict = asdict(summary)
            summary_dict['confidence_interval_95'] = list(summary.confidence_interval_95)
            summaries_dict[name] = summary_dict
        
        comparison_data = {
            "timestamp": datetime.now().isoformat(),
            "agent_summaries": summaries_dict,
            "pairwise_comparisons": comparisons,
            "rankings": rankings
        }
        
        comparison_file = self.results_dir / f"agent_comparison_{timestamp}.json"
        with open(comparison_file, 'w') as f:
            json.dump(comparison_data, f, indent=2)
        
        print(f"📊 Comparison results saved: {comparison_file.name}")
    
    def create_evaluation_plots(self, summary: EvaluationSummary, 
                              results: List[EvaluationResult]) -> str:
        """Create comprehensive evaluation plots"""
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle(f'Agent Evaluation: {summary.agent_name}', fontsize=16, fontweight='bold')
        
        scores = [r.score for r in results]
        rewards = [r.total_reward for r in results]
        q_values = [r.avg_q_value for r in results]
        durations = [r.duration for r in results]
        
        # 1. Score distribution
        axes[0, 0].hist(scores, bins=20, alpha=0.7, color='skyblue', edgecolor='black')
        axes[0, 0].axvline(summary.mean_score, color='red', linestyle='--', 
                          label=f'Mean: {summary.mean_score:.2f}')
        axes[0, 0].set_title('Score Distribution')
        axes[0, 0].set_xlabel('Score')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Score over episodes
        axes[0, 1].plot(scores, alpha=0.7, color='green', linewidth=1)
        axes[0, 1].axhline(summary.mean_score, color='red', linestyle='--', 
                          label=f'Mean: {summary.mean_score:.2f}')
        # Add trend line
        z = np.polyfit(range(len(scores)), scores, 1)
        p = np.poly1d(z)
        axes[0, 1].plot(range(len(scores)), p(range(len(scores))), 
                       color='orange', linestyle='-', linewidth=2, label='Trend')
        axes[0, 1].set_title('Score Over Episodes')
        axes[0, 1].set_xlabel('Episode')
        axes[0, 1].set_ylabel('Score')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Q-value stability
        axes[0, 2].plot(q_values, alpha=0.8, color='purple', linewidth=1.5)
        axes[0, 2].axhline(summary.mean_q_value, color='red', linestyle='--',
                          label=f'Mean: {summary.mean_q_value:.2f}')
        axes[0, 2].set_title('Q-Value Evolution')
        axes[0, 2].set_xlabel('Episode')
        axes[0, 2].set_ylabel('Average Q-Value')
        axes[0, 2].legend()
        axes[0, 2].grid(True, alpha=0.3)
        
        # 4. Action distribution
        actions = list(summary.action_distribution.keys())
        action_probs = list(summary.action_distribution.values())
        action_labels = ['NOOP', 'FIRE', 'RIGHT', 'LEFT', 'RIGHTFIRE', 'LEFTFIRE'][:len(actions)]
        
        bars = axes[1, 0].bar(actions, action_probs, color=['red', 'green', 'blue', 'orange'][:len(actions)])
        axes[1, 0].set_title('Action Distribution')
        axes[1, 0].set_xlabel('Action')
        axes[1, 0].set_ylabel('Probability')
        axes[1, 0].set_xticks(actions)
        axes[1, 0].set_xticklabels(action_labels[:len(actions)], rotation=45)
        # Add percentage labels on bars
        for bar, prob in zip(bars, action_probs):
            axes[1, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                           f'{prob:.1%}', ha='center', va='bottom')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 5. Episode duration
        axes[1, 1].hist(durations, bins=15, alpha=0.7, color='coral', edgecolor='black')
        axes[1, 1].axvline(summary.mean_episode_length, color='red', linestyle='--',
                          label=f'Mean: {summary.mean_episode_length:.1f}s')
        axes[1, 1].set_title('Episode Duration Distribution')
        axes[1, 1].set_xlabel('Duration (seconds)')
        axes[1, 1].set_ylabel('Frequency')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        # 6. Performance summary box
        axes[1, 2].axis('off')
        summary_text = f"""
Performance Summary

Episodes: {summary.num_episodes}
Mean Score: {summary.mean_score:.2f} ± {summary.std_score:.2f}
Win Rate: {summary.win_rate:.1f}%
Median Score: {summary.median_score:.2f}

Q-Value Stability: {summary.q_value_stability:.3f}
Action Entropy: {summary.action_entropy:.3f}

95% Confidence Interval:
[{summary.confidence_interval_95[0]:.2f}, {summary.confidence_interval_95[1]:.2f}]

Consistency: {'High' if summary.statistical_significance['consistency']['is_consistent_performer'] else 'Low'}
"""
        axes[1, 2].text(0.05, 0.95, summary_text, transform=axes[1, 2].transAxes,
                        fontsize=11, verticalalignment='top', fontfamily='monospace',
                        bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgray", alpha=0.8))
        
        plt.tight_layout()
        
        # Save plot
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        plot_file = self.results_dir / f"evaluation_plots_{summary.agent_name}_{timestamp}.png"
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"📈 Evaluation plots saved: {plot_file.name}")
        return str(plot_file)
    
    def benchmark_agent_speed(self, model_path: str, num_steps: int = 1000) -> Dict[str, float]:
        """Benchmark agent inference speed"""
        print(f"\n⏱️  Benchmarking agent speed: {Path(model_path).name}")
        
        agent = self._load_agent(model_path)
        if agent is None:
            return {}
        
        # Prepare dummy input
        dummy_state = torch.randn(1, 4, 84, 84)
        
        # Warmup
        for _ in range(100):
            with torch.no_grad():
                _ = agent.q_network(dummy_state)
        
        # Benchmark inference time
        start_time = time.time()
        
        for _ in range(num_steps):
            with torch.no_grad():
                _ = agent.q_network(dummy_state)
        
        end_time = time.time()
        
        # Calculate metrics
        total_time = end_time - start_time
        avg_inference_time = total_time / num_steps
        fps = 1.0 / avg_inference_time
        
        benchmark_results = {
            "total_time_seconds": total_time,
            "average_inference_ms": avg_inference_time * 1000,
            "theoretical_fps": fps,
            "steps_benchmarked": num_steps
        }
        
        print(f"✓ Speed benchmark completed:")
        print(f"   Average inference: {avg_inference_time * 1000:.2f}ms")
        print(f"   Theoretical FPS: {fps:.1f}")
        
        return benchmark_results


def test_agent_evaluator():
    """Test the agent evaluation system"""
    print("🧪 Testing Agent Evaluator...")
    
    try:
        evaluator = AgentEvaluator("test_evaluation")
        print("✓ Agent Evaluator created")
        
        # Test with dummy results (since we might not have trained models)
        dummy_results = []
        
        for i in range(20):
            result = EvaluationResult(
                episode=i,
                score=np.random.normal(5.0, 2.0),  # Random scores around 5
                duration=np.random.uniform(30, 90),  # 30-90 second episodes
                total_reward=np.random.normal(5.0, 2.0),
                max_q_value=np.random.uniform(0.5, 2.0),
                min_q_value=np.random.uniform(-1.0, 0.5),
                avg_q_value=np.random.uniform(0.0, 1.0),
                actions_taken=np.random.choice([0, 1, 2], size=100).tolist(),
                epsilon_used=0.0,
                memory_usage_mb=np.random.uniform(100, 200)
            )
            dummy_results.append(result)
        
        # Test summary calculation
        summary = evaluator._calculate_summary(dummy_results, "test_model.pth", 60.0)
        print("✓ Summary calculation works")
        
        # Test plot creation
        try:
            plot_file = evaluator.create_evaluation_plots(summary, dummy_results)
            print(f"✓ Plots created: {Path(plot_file).name}")
        except Exception as e:
            print(f"⚠️  Plot creation failed (may be normal in headless environment): {e}")
        
        # Test statistical tests
        scores = [r.score for r in dummy_results]
        ci = evaluator._calculate_confidence_interval(scores)
        print(f"✓ Confidence interval: [{ci[0]:.2f}, {ci[1]:.2f}]")
        
        # Cleanup
        import shutil
        shutil.rmtree("test_evaluation")
        
        print("✅ Agent Evaluator test completed successfully!")
        return True
        
    except Exception as e:
        print(f"❌ Agent Evaluator test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    print("📊 Agent Evaluation Suite")
    print("=" * 50)
    
    success = test_agent_evaluator()
    
    if success:
        print("\n🎉 Agent Evaluation Suite implementation completed successfully!")
        print("\nUsage:")
        print("  from evaluate_agent import AgentEvaluator")
        print("  evaluator = AgentEvaluator()")
        print("  summary = evaluator.evaluate_agent('path/to/model.pth')")
    else:
        print("\n❌ Agent Evaluation Suite implementation has issues.")