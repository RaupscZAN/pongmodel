#!/usr/bin/env python3
"""
Learning Curve Analysis and Milestone Tracking
Analyzes training progress and identifies key learning milestones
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
from scipy import signal
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans


@dataclass
class LearningMilestone:
    """Represents a significant learning milestone"""
    step: int
    episode: int
    milestone_type: str
    description: str
    metrics: Dict[str, float]
    timestamp: str
    significance_score: float


@dataclass
class LearningPhase:
    """Represents a phase in the learning process"""
    phase_id: int
    name: str
    start_step: int
    end_step: int
    duration_steps: int
    characteristics: Dict[str, Any]
    performance_metrics: Dict[str, float]


@dataclass
class LearningAnalysis:
    """Complete learning curve analysis"""
    model_name: str
    analysis_timestamp: str
    total_steps: int
    total_episodes: int
    training_duration_hours: float
    
    # Learning phases
    phases: List[LearningPhase]
    milestones: List[LearningMilestone]
    
    # Performance trends
    convergence_analysis: Dict[str, Any]
    stability_metrics: Dict[str, float]
    learning_efficiency: Dict[str, float]
    
    # Key insights
    key_insights: List[str]
    recommendations: List[str]


class LearningCurveAnalyzer:
    """Analyzes learning curves and identifies training milestones"""
    
    def __init__(self, results_dir: str = "learning_analysis"):
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        
        # Analysis parameters
        self.smoothing_window = 100
        self.milestone_threshold = 0.15  # 15% improvement threshold
        self.stability_window = 500
        
        print(f"📈 Learning Curve Analyzer initialized")
        print(f"   Results directory: {results_dir}")
    
    def analyze_training_log(self, log_path: str, model_name: str = None) -> LearningAnalysis:
        """
        Analyze training log for learning patterns and milestones
        
        Args:
            log_path: Path to training log file or directory
            model_name: Name for the model being analyzed
            
        Returns:
            LearningAnalysis with comprehensive insights
        """
        print(f"\n📊 Analyzing training log: {Path(log_path).name}")
        
        # Load training data
        training_data = self._load_training_data(log_path)
        if training_data.empty:
            print("❌ No training data found")
            return None
        
        model_name = model_name or Path(log_path).stem
        
        print(f"✓ Loaded {len(training_data)} training records")
        print(f"   Steps: {training_data['step'].min()} - {training_data['step'].max()}")
        print(f"   Episodes: {training_data['episode'].min()} - {training_data['episode'].max()}")
        
        # Analyze learning phases
        phases = self._identify_learning_phases(training_data)
        
        # Detect milestones
        milestones = self._detect_milestones(training_data)
        
        # Analyze convergence
        convergence = self._analyze_convergence(training_data)
        
        # Calculate stability metrics
        stability = self._calculate_stability_metrics(training_data)
        
        # Measure learning efficiency
        efficiency = self._calculate_learning_efficiency(training_data)
        
        # Generate insights
        insights, recommendations = self._generate_insights(
            training_data, phases, milestones, convergence, stability, efficiency
        )
        
        # Create analysis summary
        analysis = LearningAnalysis(
            model_name=model_name,
            analysis_timestamp=datetime.now().isoformat(),
            total_steps=int(training_data['step'].max()),
            total_episodes=int(training_data['episode'].max()),
            training_duration_hours=self._estimate_training_duration(training_data),
            phases=phases,
            milestones=milestones,
            convergence_analysis=convergence,
            stability_metrics=stability,
            learning_efficiency=efficiency,
            key_insights=insights,
            recommendations=recommendations
        )
        
        # Save analysis
        self._save_analysis(analysis, training_data)
        
        return analysis
    
    def _load_training_data(self, log_path: str) -> pd.DataFrame:
        """Load and parse training data from various sources"""
        path = Path(log_path)
        
        try:
            if path.is_file():
                # Single file
                if path.suffix == '.json':
                    return self._load_json_log(path)
                elif path.suffix == '.csv':
                    return pd.read_csv(path)
                elif path.name == 'progress.txt':
                    return self._parse_progress_file(path)
            elif path.is_dir():
                # Directory with multiple files
                return self._load_directory_logs(path)
            
        except Exception as e:
            print(f"⚠️  Error loading training data: {e}")
        
        return pd.DataFrame()
    
    def _load_json_log(self, file_path: Path) -> pd.DataFrame:
        """Load training data from JSON log file"""
        with open(file_path, 'r') as f:
            data = json.load(f)
        
        # Convert to DataFrame
        if isinstance(data, list):
            return pd.DataFrame(data)
        elif isinstance(data, dict) and 'training_log' in data:
            return pd.DataFrame(data['training_log'])
        else:
            # Try to extract relevant fields
            records = []
            for key, value in data.items():
                if isinstance(value, dict) and 'step' in value:
                    records.append(value)
            return pd.DataFrame(records)
    
    def _parse_progress_file(self, file_path: Path) -> pd.DataFrame:
        """Parse text-based progress log"""
        records = []
        
        with open(file_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                
                # Parse common formats
                if 'Episode:' in line and 'Score:' in line:
                    record = self._parse_progress_line(line)
                    if record:
                        records.append(record)
        
        return pd.DataFrame(records)
    
    def _parse_progress_line(self, line: str) -> Optional[Dict[str, Any]]:
        """Parse a single progress log line"""
        try:
            record = {}
            
            # Extract common metrics
            import re
            
            # Episode
            episode_match = re.search(r'Episode:\s*(\d+)', line)
            if episode_match:
                record['episode'] = int(episode_match.group(1))
            
            # Step
            step_match = re.search(r'Step:\s*(\d+)', line)
            if step_match:
                record['step'] = int(step_match.group(1))
            
            # Score/Reward
            score_match = re.search(r'Score:\s*([-+]?\d*\.?\d+)', line)
            if score_match:
                record['episode_reward'] = float(score_match.group(1))
            
            # Loss
            loss_match = re.search(r'Loss:\s*([-+]?\d*\.?\d+)', line)
            if loss_match:
                record['loss'] = float(loss_match.group(1))
            
            # Epsilon
            eps_match = re.search(r'Epsilon:\s*([-+]?\d*\.?\d+)', line)
            if eps_match:
                record['epsilon'] = float(eps_match.group(1))
            
            # Q-value
            q_match = re.search(r'Q-value:\s*([-+]?\d*\.?\d+)', line)
            if q_match:
                record['avg_q_value'] = float(q_match.group(1))
            
            return record if record else None
            
        except Exception:
            return None
    
    def _load_directory_logs(self, dir_path: Path) -> pd.DataFrame:
        """Load training data from directory containing multiple log files"""
        all_data = []
        
        # Look for various log files
        for log_file in dir_path.glob("*.json"):
            data = self._load_json_log(log_file)
            if not data.empty:
                all_data.append(data)
        
        for log_file in dir_path.glob("*.csv"):
            data = pd.read_csv(log_file)
            if not data.empty:
                all_data.append(data)
        
        for log_file in dir_path.glob("progress.txt"):
            data = self._parse_progress_file(log_file)
            if not data.empty:
                all_data.append(data)
        
        if all_data:
            combined = pd.concat(all_data, ignore_index=True)
            return combined.sort_values('step' if 'step' in combined.columns else 'episode')
        
        return pd.DataFrame()
    
    def _identify_learning_phases(self, data: pd.DataFrame) -> List[LearningPhase]:
        """Identify distinct learning phases in the training"""
        if 'episode_reward' not in data.columns:
            return []
        
        # Smooth the reward signal
        rewards = data['episode_reward'].values
        smoothed = signal.savgol_filter(rewards, 
                                      min(len(rewards) // 10, 101), 3)
        
        # Find change points using gradient analysis
        gradients = np.gradient(smoothed)
        gradient_changes = np.gradient(gradients)
        
        # Identify significant change points
        change_threshold = np.std(gradient_changes) * 2
        change_points = np.where(np.abs(gradient_changes) > change_threshold)[0]
        
        # Add start and end points
        all_points = [0] + list(change_points) + [len(data) - 1]
        all_points = sorted(set(all_points))
        
        phases = []
        phase_names = self._generate_phase_names(len(all_points) - 1)
        
        for i in range(len(all_points) - 1):
            start_idx = all_points[i]
            end_idx = all_points[i + 1]
            
            phase_data = data.iloc[start_idx:end_idx + 1]
            
            # Calculate phase characteristics
            characteristics = self._analyze_phase_characteristics(phase_data)
            performance = self._calculate_phase_performance(phase_data)
            
            phase = LearningPhase(
                phase_id=i + 1,
                name=phase_names[i],
                start_step=int(phase_data['step'].iloc[0]) if 'step' in data.columns else start_idx,
                end_step=int(phase_data['step'].iloc[-1]) if 'step' in data.columns else end_idx,
                duration_steps=end_idx - start_idx,
                characteristics=characteristics,
                performance_metrics=performance
            )
            phases.append(phase)
        
        return phases
    
    def _generate_phase_names(self, num_phases: int) -> List[str]:
        """Generate meaningful names for learning phases"""
        if num_phases <= 3:
            return ["Early Learning", "Improvement", "Stabilization"][:num_phases]
        elif num_phases <= 5:
            return ["Initialization", "Early Learning", "Rapid Improvement", 
                   "Refinement", "Stabilization"][:num_phases]
        else:
            # Generate numbered phases
            base_names = ["Initialization", "Early Learning", "Improvement", "Refinement"]
            names = base_names[:min(4, num_phases)]
            for i in range(4, num_phases):
                names.append(f"Phase {i + 1}")
            return names
    
    def _analyze_phase_characteristics(self, phase_data: pd.DataFrame) -> Dict[str, Any]:
        """Analyze characteristics of a learning phase"""
        characteristics = {}
        
        if 'episode_reward' in phase_data.columns:
            rewards = phase_data['episode_reward']
            
            characteristics.update({
                "reward_trend": self._calculate_trend(rewards.values),
                "reward_volatility": float(rewards.std()),
                "reward_improvement": float(rewards.iloc[-1] - rewards.iloc[0]),
                "best_performance": float(rewards.max()),
                "worst_performance": float(rewards.min())
            })
        
        if 'loss' in phase_data.columns and not phase_data['loss'].isna().all():
            losses = phase_data['loss'].dropna()
            characteristics.update({
                "loss_trend": self._calculate_trend(losses.values),
                "loss_stability": float(1.0 / (losses.std() + 1e-6)),
                "final_loss": float(losses.iloc[-1]) if len(losses) > 0 else 0
            })
        
        if 'epsilon' in phase_data.columns:
            epsilon_values = phase_data['epsilon']
            characteristics.update({
                "exploration_level": float(epsilon_values.mean()),
                "exploration_decay": float(epsilon_values.iloc[0] - epsilon_values.iloc[-1])
            })
        
        return characteristics
    
    def _calculate_trend(self, values: np.ndarray) -> str:
        """Calculate trend direction of values"""
        if len(values) < 2:
            return "stable"
        
        # Linear regression
        x = np.arange(len(values))
        slope = np.polyfit(x, values, 1)[0]
        
        if slope > 0.01:
            return "increasing"
        elif slope < -0.01:
            return "decreasing"
        else:
            return "stable"
    
    def _calculate_phase_performance(self, phase_data: pd.DataFrame) -> Dict[str, float]:
        """Calculate performance metrics for a phase"""
        metrics = {}
        
        if 'episode_reward' in phase_data.columns:
            rewards = phase_data['episode_reward']
            metrics.update({
                "mean_reward": float(rewards.mean()),
                "median_reward": float(rewards.median()),
                "reward_std": float(rewards.std()),
                "success_rate": float((rewards > 0).mean()) if len(rewards) > 0 else 0.0
            })
        
        return metrics
    
    def _detect_milestones(self, data: pd.DataFrame) -> List[LearningMilestone]:
        """Detect significant learning milestones"""
        milestones = []
        
        if 'episode_reward' not in data.columns:
            return milestones
        
        rewards = data['episode_reward'].values
        steps = data['step'].values if 'step' in data.columns else np.arange(len(data))
        episodes = data['episode'].values if 'episode' in data.columns else np.arange(len(data))
        
        # Smooth rewards for trend analysis
        smoothed_rewards = signal.savgol_filter(rewards, 
                                              min(len(rewards) // 20, 51), 3)
        
        # Milestone 1: First positive performance
        first_positive = np.where(smoothed_rewards > 0)[0]
        if len(first_positive) > 0:
            idx = first_positive[0]
            milestones.append(LearningMilestone(
                step=int(steps[idx]),
                episode=int(episodes[idx]),
                milestone_type="breakthrough",
                description="First positive performance achieved",
                metrics={"reward": float(rewards[idx])},
                timestamp=datetime.now().isoformat(),
                significance_score=0.8
            ))
        
        # Milestone 2: Performance peaks
        peaks, _ = signal.find_peaks(smoothed_rewards, 
                                   height=np.percentile(smoothed_rewards, 75),
                                   distance=len(rewards) // 10)
        
        for peak_idx in peaks:
            if peak_idx < len(rewards):
                milestones.append(LearningMilestone(
                    step=int(steps[peak_idx]),
                    episode=int(episodes[peak_idx]),
                    milestone_type="peak_performance",
                    description=f"Performance peak reached: {rewards[peak_idx]:.2f}",
                    metrics={"reward": float(rewards[peak_idx])},
                    timestamp=datetime.now().isoformat(),
                    significance_score=0.6
                ))
        
        # Milestone 3: Stability achievement
        stability_window = min(100, len(rewards) // 4)
        if len(rewards) >= stability_window:
            # Check last portion for stability
            recent_rewards = smoothed_rewards[-stability_window:]
            stability_score = 1.0 / (np.std(recent_rewards) + 1e-6)
            
            if stability_score > 5.0:  # Relatively stable
                idx = len(rewards) - stability_window // 2
                milestones.append(LearningMilestone(
                    step=int(steps[idx]),
                    episode=int(episodes[idx]),
                    milestone_type="stability",
                    description="Training stabilized with consistent performance",
                    metrics={
                        "stability_score": float(stability_score),
                        "mean_reward": float(np.mean(recent_rewards))
                    },
                    timestamp=datetime.now().isoformat(),
                    significance_score=0.7
                ))
        
        # Milestone 4: Learning rate changes (if loss data available)
        if 'loss' in data.columns and not data['loss'].isna().all():
            losses = data['loss'].dropna()
            if len(losses) > 50:
                # Find significant loss reductions
                smoothed_loss = signal.savgol_filter(losses.values, 
                                                   min(len(losses) // 10, 31), 3)
                loss_gradient = -np.gradient(smoothed_loss)  # Negative because we want reductions
                
                significant_improvements = np.where(loss_gradient > np.std(loss_gradient) * 2)[0]
                
                for imp_idx in significant_improvements[:3]:  # Top 3 improvements
                    original_idx = losses.index[imp_idx]
                    data_idx = data.index[data.index == original_idx][0]
                    
                    milestones.append(LearningMilestone(
                        step=int(steps[data_idx]),
                        episode=int(episodes[data_idx]),
                        milestone_type="learning_acceleration",
                        description="Significant learning rate improvement detected",
                        metrics={"loss_improvement": float(loss_gradient[imp_idx])},
                        timestamp=datetime.now().isoformat(),
                        significance_score=0.5
                    ))
        
        # Sort milestones by step
        milestones.sort(key=lambda m: m.step)
        
        return milestones
    
    def _analyze_convergence(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Analyze training convergence characteristics"""
        convergence = {}
        
        if 'episode_reward' not in data.columns:
            return convergence
        
        rewards = data['episode_reward'].values
        steps = data['step'].values if 'step' in data.columns else np.arange(len(data))
        
        # Smooth rewards
        smoothed_rewards = signal.savgol_filter(rewards, 
                                              min(len(rewards) // 20, 51), 3)
        
        # Check for convergence
        convergence_window = min(200, len(rewards) // 3)
        if len(rewards) >= convergence_window:
            recent_rewards = smoothed_rewards[-convergence_window:]
            
            # Calculate convergence metrics
            trend_slope = np.polyfit(range(len(recent_rewards)), recent_rewards, 1)[0]
            volatility = np.std(recent_rewards)
            
            # Determine convergence status
            is_converged = abs(trend_slope) < 0.01 and volatility < np.std(smoothed_rewards) * 0.5
            
            convergence.update({
                "is_converged": is_converged,
                "convergence_step": int(steps[-convergence_window]) if is_converged else None,
                "final_trend_slope": float(trend_slope),
                "final_volatility": float(volatility),
                "convergence_score": float(1.0 / (abs(trend_slope) + volatility + 1e-6))
            })
        
        # Estimate convergence quality
        if len(rewards) > 100:
            final_third = smoothed_rewards[-len(rewards) // 3:]
            middle_third = smoothed_rewards[len(rewards) // 3:2 * len(rewards) // 3]
            
            convergence["improvement_rate"] = float(np.mean(final_third) - np.mean(middle_third))
            convergence["performance_plateau"] = float(np.mean(final_third))
        
        return convergence
    
    def _calculate_stability_metrics(self, data: pd.DataFrame) -> Dict[str, float]:
        """Calculate training stability metrics"""
        stability = {}
        
        if 'episode_reward' not in data.columns:
            return stability
        
        rewards = data['episode_reward'].values
        
        # Overall stability
        stability["reward_coefficient_of_variation"] = float(np.std(rewards) / (abs(np.mean(rewards)) + 1e-6))
        
        # Rolling stability
        window_size = min(100, len(rewards) // 5)
        if len(rewards) >= window_size:
            rolling_std = pd.Series(rewards).rolling(window_size).std()
            stability["average_rolling_volatility"] = float(rolling_std.mean())
            stability["volatility_trend"] = float(rolling_std.iloc[-1] - rolling_std.iloc[window_size])
        
        # Performance consistency
        if len(rewards) > 50:
            # Divide into quartiles and check consistency
            quartile_size = len(rewards) // 4
            quartile_means = [
                np.mean(rewards[i * quartile_size:(i + 1) * quartile_size])
                for i in range(4)
            ]
            stability["quartile_consistency"] = float(1.0 / (np.std(quartile_means) + 1e-6))
        
        return stability
    
    def _calculate_learning_efficiency(self, data: pd.DataFrame) -> Dict[str, float]:
        """Calculate learning efficiency metrics"""
        efficiency = {}
        
        if 'episode_reward' not in data.columns:
            return efficiency
        
        rewards = data['episode_reward'].values
        steps = data['step'].values if 'step' in data.columns else np.arange(len(data))
        
        # Sample efficiency (performance per step)
        if len(steps) > 0:
            efficiency["final_performance_per_step"] = float(rewards[-1] / (steps[-1] + 1))
            efficiency["cumulative_reward_per_step"] = float(np.sum(rewards) / (steps[-1] + 1))
        
        # Learning speed (time to reach milestones)
        if len(rewards) > 20:
            # Time to positive performance
            positive_indices = np.where(rewards > 0)[0]
            if len(positive_indices) > 0:
                efficiency["steps_to_positive"] = float(steps[positive_indices[0]])
            
            # Time to good performance (75th percentile)
            good_threshold = np.percentile(rewards, 75)
            good_indices = np.where(rewards > good_threshold)[0]
            if len(good_indices) > 0:
                efficiency["steps_to_good_performance"] = float(steps[good_indices[0]])
        
        # Data efficiency
        if len(rewards) >= 100:
            # Compare early vs late performance
            early_performance = np.mean(rewards[:len(rewards) // 4])
            late_performance = np.mean(rewards[-len(rewards) // 4:])
            
            efficiency["learning_improvement_ratio"] = float(
                late_performance / (abs(early_performance) + 1e-6)
            )
        
        return efficiency
    
    def _estimate_training_duration(self, data: pd.DataFrame) -> float:
        """Estimate total training duration in hours"""
        if 'timestamp' in data.columns:
            # Use actual timestamps if available
            try:
                timestamps = pd.to_datetime(data['timestamp'])
                duration = (timestamps.max() - timestamps.min()).total_seconds() / 3600
                return float(duration)
            except:
                pass
        
        # Estimate based on episodes and typical episode length
        num_episodes = len(data)
        estimated_seconds = num_episodes * 30  # Assume 30 seconds per episode
        return estimated_seconds / 3600
    
    def _generate_insights(self, data: pd.DataFrame, phases: List[LearningPhase],
                          milestones: List[LearningMilestone], convergence: Dict[str, Any],
                          stability: Dict[str, float], efficiency: Dict[str, float]) -> Tuple[List[str], List[str]]:
        """Generate insights and recommendations"""
        insights = []
        recommendations = []
        
        # Phase insights
        if phases:
            best_phase = max(phases, key=lambda p: p.performance_metrics.get('mean_reward', 0))
            insights.append(f"Best learning phase: {best_phase.name} with mean reward {best_phase.performance_metrics.get('mean_reward', 0):.2f}")
            
            if len(phases) > 2:
                early_phase = phases[0]
                late_phase = phases[-1]
                improvement = late_phase.performance_metrics.get('mean_reward', 0) - early_phase.performance_metrics.get('mean_reward', 0)
                insights.append(f"Overall improvement: {improvement:.2f} reward units from early to late training")
        
        # Milestone insights
        if milestones:
            breakthrough_milestones = [m for m in milestones if m.milestone_type == "breakthrough"]
            if breakthrough_milestones:
                first_breakthrough = breakthrough_milestones[0]
                insights.append(f"First breakthrough at step {first_breakthrough.step}: {first_breakthrough.description}")
        
        # Convergence insights
        if convergence.get('is_converged'):
            insights.append(f"Training converged at step {convergence.get('convergence_step')} with convergence score {convergence.get('convergence_score', 0):.2f}")
        else:
            insights.append("Training has not fully converged - performance may still be improving")
            recommendations.append("Consider extending training duration to achieve better convergence")
        
        # Stability insights
        cv = stability.get('reward_coefficient_of_variation', 0)
        if cv < 0.3:
            insights.append("Training shows high stability with low performance variance")
        elif cv > 0.8:
            insights.append("Training shows high volatility - performance is inconsistent")
            recommendations.append("Consider reducing learning rate or increasing batch size for more stable training")
        
        # Efficiency insights
        if efficiency.get('steps_to_positive'):
            insights.append(f"Agent achieved positive performance after {efficiency['steps_to_positive']:,.0f} training steps")
        
        improvement_ratio = efficiency.get('learning_improvement_ratio', 1)
        if improvement_ratio > 3:
            insights.append("Strong learning progression - performance improved significantly over training")
        elif improvement_ratio < 1.5:
            insights.append("Limited learning progression - early performance was relatively similar to final performance")
            recommendations.append("Consider adjusting hyperparameters or network architecture to improve learning capacity")
        
        # Data-driven recommendations
        if len(data) < 1000:
            recommendations.append("Consider training for more episodes to achieve better performance")
        
        if 'loss' in data.columns and not data['loss'].isna().all():
            final_loss = data['loss'].dropna().iloc[-1]
            if final_loss > 1.0:
                recommendations.append("Final loss is relatively high - consider reducing learning rate for fine-tuning")
        
        return insights, recommendations
    
    def _save_analysis(self, analysis: LearningAnalysis, training_data: pd.DataFrame):
        """Save complete learning analysis"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save analysis summary
        analysis_file = self.results_dir / f"learning_analysis_{analysis.model_name}_{timestamp}.json"
        
        # Convert to serializable format
        analysis_dict = asdict(analysis)
        
        with open(analysis_file, 'w') as f:
            json.dump(analysis_dict, f, indent=2)
        
        # Create visualization
        self._create_analysis_plots(analysis, training_data, timestamp)
        
        print(f"📊 Learning analysis saved: {analysis_file.name}")
    
    def _create_analysis_plots(self, analysis: LearningAnalysis, 
                             training_data: pd.DataFrame, timestamp: str):
        """Create comprehensive learning curve visualizations"""
        
        # Set up the plotting style
        plt.style.use('seaborn-v0_8')
        fig = plt.figure(figsize=(20, 14))
        
        # Create subplots
        gs = fig.add_gridspec(3, 4, hspace=0.3, wspace=0.3)
        
        # Main learning curve
        ax1 = fig.add_subplot(gs[0, :2])
        if 'episode_reward' in training_data.columns:
            episodes = training_data['episode'] if 'episode' in training_data.columns else range(len(training_data))
            rewards = training_data['episode_reward']
            
            ax1.plot(episodes, rewards, alpha=0.3, color='lightblue', linewidth=0.5)
            
            # Smoothed curve
            smoothed = signal.savgol_filter(rewards, min(len(rewards) // 20, 51), 3)
            ax1.plot(episodes, smoothed, color='darkblue', linewidth=2, label='Smoothed')
            
            # Mark milestones
            for milestone in analysis.milestones:
                if milestone.milestone_type == "breakthrough":
                    ax1.axvline(x=milestone.episode, color='red', linestyle='--', alpha=0.7)
                    ax1.text(milestone.episode, ax1.get_ylim()[1] * 0.9, 
                            'Breakthrough', rotation=90, ha='right')
            
            ax1.set_title('Learning Curve with Milestones', fontsize=14, fontweight='bold')
            ax1.set_xlabel('Episode')
            ax1.set_ylabel('Reward')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
        
        # Phase analysis
        ax2 = fig.add_subplot(gs[0, 2:])
        if analysis.phases:
            phase_names = [p.name for p in analysis.phases]
            phase_rewards = [p.performance_metrics.get('mean_reward', 0) for p in analysis.phases]
            phase_stds = [p.performance_metrics.get('reward_std', 0) for p in analysis.phases]
            
            bars = ax2.bar(phase_names, phase_rewards, yerr=phase_stds, 
                          capsize=5, alpha=0.7, color='green')
            ax2.set_title('Performance by Learning Phase', fontsize=14, fontweight='bold')
            ax2.set_ylabel('Mean Reward')
            plt.setp(ax2.get_xticklabels(), rotation=45, ha='right')
            ax2.grid(True, alpha=0.3)
        
        # Loss curve (if available)
        ax3 = fig.add_subplot(gs[1, :2])
        if 'loss' in training_data.columns and not training_data['loss'].isna().all():
            loss_data = training_data['loss'].dropna()
            episodes_loss = training_data.loc[loss_data.index, 'episode'] if 'episode' in training_data.columns else loss_data.index
            
            ax3.plot(episodes_loss, loss_data, alpha=0.6, color='orange', linewidth=1)
            
            # Smoothed loss
            if len(loss_data) > 20:
                smoothed_loss = signal.savgol_filter(loss_data, min(len(loss_data) // 10, 21), 3)
                ax3.plot(episodes_loss, smoothed_loss, color='red', linewidth=2, label='Smoothed Loss')
            
            ax3.set_title('Training Loss', fontsize=14, fontweight='bold')
            ax3.set_xlabel('Episode')
            ax3.set_ylabel('Loss')
            ax3.set_yscale('log')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
        else:
            ax3.text(0.5, 0.5, 'Loss data not available', ha='center', va='center', 
                    transform=ax3.transAxes, fontsize=12)
            ax3.set_title('Training Loss', fontsize=14, fontweight='bold')
        
        # Stability analysis
        ax4 = fig.add_subplot(gs[1, 2:])
        if 'episode_reward' in training_data.columns:
            rewards = training_data['episode_reward']
            window_size = min(50, len(rewards) // 10)
            
            if len(rewards) >= window_size:
                rolling_std = pd.Series(rewards).rolling(window_size).std()
                episodes = training_data['episode'] if 'episode' in training_data.columns else range(len(training_data))
                
                ax4.plot(episodes, rolling_std, color='purple', linewidth=2)
                ax4.set_title(f'Performance Stability (Rolling Std, window={window_size})', 
                            fontsize=14, fontweight='bold')
                ax4.set_xlabel('Episode')
                ax4.set_ylabel('Rolling Standard Deviation')
                ax4.grid(True, alpha=0.3)
        
        # Milestone timeline
        ax5 = fig.add_subplot(gs[2, :2])
        if analysis.milestones:
            milestone_steps = [m.step for m in analysis.milestones]
            milestone_types = [m.milestone_type for m in analysis.milestones]
            milestone_scores = [m.significance_score for m in analysis.milestones]
            
            colors = {'breakthrough': 'red', 'peak_performance': 'blue', 
                     'stability': 'green', 'learning_acceleration': 'orange'}
            
            for i, (step, mtype, score) in enumerate(zip(milestone_steps, milestone_types, milestone_scores)):
                color = colors.get(mtype, 'gray')
                ax5.scatter(step, i, c=color, s=score*200, alpha=0.7, label=mtype if mtype not in [m.milestone_type for m in analysis.milestones[:i]] else "")
                ax5.text(step, i + 0.1, f"{mtype}\n(step {step})", ha='center', va='bottom', fontsize=8)
            
            ax5.set_title('Milestone Timeline', fontsize=14, fontweight='bold')
            ax5.set_xlabel('Training Step')
            ax5.set_ylabel('Milestone Index')
            ax5.legend()
            ax5.grid(True, alpha=0.3)
        
        # Summary statistics
        ax6 = fig.add_subplot(gs[2, 2:])
        ax6.axis('off')
        
        summary_text = f"""
Learning Analysis Summary

Model: {analysis.model_name}
Total Episodes: {analysis.total_episodes:,}
Training Duration: {analysis.training_duration_hours:.1f} hours

Convergence: {'✓' if analysis.convergence_analysis.get('is_converged') else '✗'}
Stability Score: {analysis.stability_metrics.get('quartile_consistency', 0):.2f}

Key Milestones: {len(analysis.milestones)}
Learning Phases: {len(analysis.phases)}

Final Performance: {training_data['episode_reward'].iloc[-1] if 'episode_reward' in training_data.columns else 'N/A'}
Best Performance: {training_data['episode_reward'].max() if 'episode_reward' in training_data.columns else 'N/A'}

Top Insights:
{chr(10).join(['• ' + insight for insight in analysis.key_insights[:3]])}
"""
        
        ax6.text(0.05, 0.95, summary_text, transform=ax6.transAxes,
                fontsize=10, verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgray", alpha=0.8))
        
        plt.suptitle(f'Learning Curve Analysis: {analysis.model_name}', 
                    fontsize=16, fontweight='bold')
        
        # Save plot
        plot_file = self.results_dir / f"learning_analysis_plots_{analysis.model_name}_{timestamp}.png"
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"📈 Learning analysis plots saved: {plot_file.name}")


def test_learning_analyzer():
    """Test the learning curve analyzer"""
    print("🧪 Testing Learning Curve Analyzer...")
    
    try:
        analyzer = LearningCurveAnalyzer("test_learning_analysis")
        print("✓ Learning Analyzer created")
        
        # Generate synthetic training data
        np.random.seed(42)
        num_episodes = 1000
        
        # Simulate learning curve with different phases
        base_rewards = []
        for i in range(num_episodes):
            if i < 200:  # Early learning
                reward = np.random.normal(-5, 3)
            elif i < 500:  # Improvement phase
                progress = (i - 200) / 300
                reward = np.random.normal(-5 + progress * 8, 2)
            elif i < 800:  # Good performance
                reward = np.random.normal(3, 1.5)
            else:  # Stability
                reward = np.random.normal(4, 1)
            
            base_rewards.append(reward)
        
        # Create synthetic DataFrame
        synthetic_data = pd.DataFrame({
            'episode': range(num_episodes),
            'step': range(0, num_episodes * 1000, 1000),
            'episode_reward': base_rewards,
            'loss': np.exp(-np.arange(num_episodes) / 200) + np.random.normal(0, 0.1, num_episodes),
            'epsilon': np.maximum(0.01, 1.0 - np.arange(num_episodes) / 800)
        })
        
        # Save synthetic data
        test_log_file = Path("test_learning_analysis") / "synthetic_log.csv"
        test_log_file.parent.mkdir(exist_ok=True)
        synthetic_data.to_csv(test_log_file, index=False)
        
        # Test analysis
        analysis = analyzer.analyze_training_log(str(test_log_file), "test_model")
        
        print("✓ Analysis completed")
        print(f"   Phases detected: {len(analysis.phases)}")
        print(f"   Milestones found: {len(analysis.milestones)}")
        print(f"   Insights generated: {len(analysis.key_insights)}")
        
        # Cleanup
        import shutil
        shutil.rmtree("test_learning_analysis")
        
        print("✅ Learning Curve Analyzer test completed successfully!")
        return True
        
    except Exception as e:
        print(f"❌ Learning Analyzer test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    print("📈 Learning Curve Analysis System")
    print("=" * 50)
    
    success = test_learning_analyzer()
    
    if success:
        print("\n🎉 Learning Analysis implementation completed successfully!")
        print("\nUsage:")
        print("  from learning_analysis import LearningCurveAnalyzer")
        print("  analyzer = LearningCurveAnalyzer()")
        print("  analysis = analyzer.analyze_training_log('training_log.json')")
    else:
        print("\n❌ Learning Analysis implementation has issues.")