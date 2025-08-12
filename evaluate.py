#!/usr/bin/env python3
"""
Evaluation Launcher for DQN Pong Agent
Unified command-line interface for all evaluation and analysis tools
"""

import os
import sys
import argparse
import time
from pathlib import Path
from typing import List, Optional

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

def print_banner():
    """Print evaluation system banner"""
    print("""
🎯 DQN PONG AGENT EVALUATION SYSTEM 🎯
=====================================

Comprehensive evaluation and analysis toolkit for Deep Q-Network agents
- Agent Performance Evaluation with Statistical Testing
- Learning Curve Analysis with Milestone Detection  
- Strategy Pattern Analysis and Comparison
- Technical Performance Profiling
- Interactive Web Dashboard
- Standardized Benchmark Suite

Choose your evaluation approach below:
""")

def check_dependencies():
    """Check if evaluation dependencies are available"""
    missing = []
    
    required_packages = [
        ('torch', 'PyTorch'),
        ('numpy', 'NumPy'), 
        ('matplotlib', 'Matplotlib'),
        ('pandas', 'Pandas'),
        ('scipy', 'SciPy'),
        ('sklearn', 'Scikit-learn')
    ]
    
    optional_packages = [
        ('flask', 'Flask (for web dashboard)'),
        ('plotly', 'Plotly (for interactive plots)'),
        ('psutil', 'PSUtil (for system monitoring)')
    ]
    
    for package, name in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing.append(name)
    
    if missing:
        print(f"❌ Missing required dependencies: {', '.join(missing)}")
        print("   Install with: pip install -r requirements.txt")
        return False
    
    # Check optional packages
    optional_missing = []
    for package, name in optional_packages:
        try:
            __import__(package)
        except ImportError:
            optional_missing.append(name)
    
    if optional_missing:
        print(f"⚠️  Optional packages not available: {', '.join(optional_missing)}")
        print("   Some features may be limited")
    
    return True

def find_models(models_dir: str = "models") -> List[str]:
    """Find available model files"""
    models_path = Path(models_dir)
    
    if not models_path.exists():
        return []
    
    model_files = list(models_path.glob("*.pth"))
    return [str(f) for f in model_files]

def select_model(models: List[str], prompt: str = "Select a model") -> Optional[str]:
    """Interactive model selection"""
    if not models:
        print("❌ No trained models found in 'models/' directory")
        print("   Train a model first with: python train.py")
        return None
    
    print(f"\n{prompt}:")
    for i, model in enumerate(models, 1):
        model_path = Path(model)
        size_mb = model_path.stat().st_size / 1024 / 1024
        print(f"  {i}. {model_path.name} ({size_mb:.1f}MB)")
    
    while True:
        try:
            choice = input(f"\nEnter choice (1-{len(models)}): ").strip()
            if not choice:
                return None
            
            idx = int(choice) - 1
            if 0 <= idx < len(models):
                return models[idx]
            else:
                print(f"Please enter a number between 1 and {len(models)}")
        except ValueError:
            print("Please enter a valid number")
        except KeyboardInterrupt:
            return None

def evaluate_single_agent(args):
    """Evaluate a single agent comprehensively"""
    from evaluate_agent import AgentEvaluator
    
    models = find_models()
    model_path = select_model(models, "Select model to evaluate")
    
    if not model_path:
        return
    
    print(f"\n🎯 Evaluating agent: {Path(model_path).name}")
    
    evaluator = AgentEvaluator()
    
    try:
        # Run evaluation
        episodes = args.episodes if hasattr(args, 'episodes') else 100
        summary = evaluator.evaluate_agent(model_path, num_episodes=episodes, save_results=True)
        
        # Display results
        print(f"\n📊 EVALUATION RESULTS")
        print(f"=" * 50)
        print(f"Agent: {summary.agent_name}")
        print(f"Episodes: {summary.num_episodes}")
        print(f"Mean Score: {summary.mean_score:.2f} ± {summary.std_score:.2f}")
        print(f"Win Rate: {summary.win_rate:.1f}%")
        print(f"Best Score: {summary.max_score:.2f}")
        print(f"Worst Score: {summary.min_score:.2f}")
        print(f"95% CI: [{summary.confidence_interval_95[0]:.2f}, {summary.confidence_interval_95[1]:.2f}]")
        
        # Statistical significance
        significance = summary.statistical_significance
        if significance["mean_vs_zero"]["significantly_different"]:
            print(f"✅ Performance is statistically significant (p < 0.05)")
        else:
            print(f"⚠️  Performance not statistically significant")
        
        print(f"\n🎯 Evaluation completed successfully!")
        
    except Exception as e:
        print(f"❌ Evaluation failed: {e}")

def compare_agents(args):
    """Compare multiple agents"""
    from evaluate_agent import AgentEvaluator
    
    models = find_models()
    
    if len(models) < 2:
        print("❌ Need at least 2 models for comparison")
        return
    
    print("\nSelect models to compare (enter multiple numbers separated by spaces):")
    for i, model in enumerate(models, 1):
        model_path = Path(model)
        size_mb = model_path.stat().st_size / 1024 / 1024
        print(f"  {i}. {model_path.name} ({size_mb:.1f}MB)")
    
    while True:
        try:
            choices = input(f"\nEnter choices (e.g., '1 3 5'): ").strip().split()
            if not choices or len(choices) < 2:
                print("Please select at least 2 models")
                continue
            
            selected_models = []
            for choice in choices:
                idx = int(choice) - 1
                if 0 <= idx < len(models):
                    selected_models.append(models[idx])
                else:
                    print(f"Invalid choice: {choice}")
                    break
            else:
                break
                
        except ValueError:
            print("Please enter valid numbers")
        except KeyboardInterrupt:
            return
    
    print(f"\n⚔️  Comparing {len(selected_models)} agents...")
    
    evaluator = AgentEvaluator()
    
    try:
        episodes = args.episodes if hasattr(args, 'episodes') else 50
        comparison = evaluator.compare_agents(selected_models, num_episodes=episodes)
        
        if not comparison:
            print("❌ Comparison failed")
            return
        
        # Display comparison results
        print(f"\n📊 COMPARISON RESULTS")
        print(f"=" * 50)
        
        summaries = comparison["summaries"]
        
        # Performance table
        print(f"{'Agent':<20} {'Mean Score':<12} {'Win Rate':<10} {'Consistency':<12}")
        print("-" * 60)
        
        for agent_name, summary in summaries.items():
            consistency = 1.0 / (summary.std_score + 1e-6)
            print(f"{agent_name:<20} {summary.mean_score:<12.2f} {summary.win_rate:<10.1f}% {consistency:<12.2f}")
        
        # Rankings
        if "rankings" in comparison and "overall" in comparison["rankings"]:
            print(f"\n🏆 OVERALL RANKING")
            print("-" * 30)
            for i, entry in enumerate(comparison["rankings"]["overall"], 1):
                agent_name, score = entry["agent"], entry["score"]
                print(f"{i}. {agent_name} (Score: {score:.3f})")
        
        print(f"\n⚔️  Agent comparison completed!")
        
    except Exception as e:
        print(f"❌ Comparison failed: {e}")

def analyze_learning_curve(args):
    """Analyze learning curve for a model"""
    from learning_analysis import LearningCurveAnalyzer
    
    models = find_models()
    model_path = select_model(models, "Select model for learning analysis")
    
    if not model_path:
        return
    
    # Look for training logs
    model_name = Path(model_path).stem
    
    log_paths = [
        f"logs/{model_name}_training.json",
        f"training_logs/{model_name}.log", 
        f"tensorboard_logs/{model_name}",
        "progress.txt"
    ]
    
    log_path = None
    for path in log_paths:
        if Path(path).exists():
            log_path = path
            break
    
    if not log_path:
        print("❌ No training logs found")
        print("   Expected locations:")
        for path in log_paths:
            print(f"   - {path}")
        return
    
    print(f"\n📈 Analyzing learning curve for: {model_name}")
    print(f"   Using log: {log_path}")
    
    analyzer = LearningCurveAnalyzer()
    
    try:
        analysis = analyzer.analyze_training_log(log_path, model_name)
        
        if not analysis:
            print("❌ Learning analysis failed")
            return
        
        # Display results
        print(f"\n📈 LEARNING ANALYSIS RESULTS")
        print(f"=" * 50)
        print(f"Model: {analysis.model_name}")
        print(f"Total Episodes: {analysis.total_episodes:,}")
        print(f"Training Duration: {analysis.training_duration_hours:.1f} hours")
        print(f"Learning Phases: {len(analysis.phases)}")
        print(f"Milestones Detected: {len(analysis.milestones)}")
        print(f"Converged: {'✅ Yes' if analysis.convergence_analysis.get('is_converged') else '❌ No'}")
        
        # Key insights
        if analysis.key_insights:
            print(f"\n🔍 KEY INSIGHTS:")
            for insight in analysis.key_insights[:5]:
                print(f"   • {insight}")
        
        # Recommendations  
        if analysis.recommendations:
            print(f"\n💡 RECOMMENDATIONS:")
            for rec in analysis.recommendations[:5]:
                print(f"   • {rec}")
        
        print(f"\n📈 Learning analysis completed!")
        
    except Exception as e:
        print(f"❌ Learning analysis failed: {e}")

def analyze_strategy(args):
    """Analyze playing strategy of an agent"""
    from strategy_analyzer import StrategyAnalyzer
    
    models = find_models()
    model_path = select_model(models, "Select model for strategy analysis")
    
    if not model_path:
        return
    
    print(f"\n🧠 Analyzing strategy for: {Path(model_path).name}")
    print("   This may take a few minutes...")
    
    analyzer = StrategyAnalyzer()
    
    try:
        episodes = args.episodes if hasattr(args, 'episodes') else 30
        profile = analyzer.analyze_agent_strategy(model_path, num_episodes=episodes)
        
        # Display results
        print(f"\n🧠 STRATEGY ANALYSIS RESULTS")
        print(f"=" * 50)
        print(f"Agent: {profile.agent_name}")
        
        # Strategy metrics
        print(f"\n📊 STRATEGY PROFILE:")
        print(f"   Aggression:    {profile.aggression_score:.2f} ({profile.aggression_score*100:.0f}%)")
        print(f"   Defense:       {profile.defensive_score:.2f} ({profile.defensive_score*100:.0f}%)")
        print(f"   Adaptability:  {profile.adaptability_score:.2f} ({profile.adaptability_score*100:.0f}%)")
        print(f"   Consistency:   {profile.consistency_score:.2f} ({profile.consistency_score*100:.0f}%)")
        
        # Strategy classification
        if profile.aggression_score > 0.7:
            strategy_type = "🔥 Aggressive"
        elif profile.defensive_score > 0.7:
            strategy_type = "🛡️  Defensive"
        elif profile.adaptability_score > 0.7:
            strategy_type = "🔄 Adaptive"
        elif profile.consistency_score > 0.8:
            strategy_type = "📊 Consistent"
        else:
            strategy_type = "⚖️  Balanced"
        
        print(f"\n   Strategy Type: {strategy_type}")
        
        # Patterns
        print(f"\n🔍 GAMEPLAY PATTERNS:")
        print(f"   Patterns Identified: {len(profile.identified_patterns)}")
        
        for i, pattern in enumerate(profile.identified_patterns[:5], 1):
            print(f"   {i}. {pattern.name} (frequency: {pattern.frequency:.1%})")
        
        print(f"\n🧠 Strategy analysis completed!")
        
    except Exception as e:
        print(f"❌ Strategy analysis failed: {e}")

def profile_performance(args):
    """Profile agent performance"""
    from performance_profiler import PerformanceProfiler
    
    models = find_models()
    model_path = select_model(models, "Select model for performance profiling")
    
    if not model_path:
        return
    
    print(f"\n⚡ Profiling performance for: {Path(model_path).name}")
    
    profiler = PerformanceProfiler()
    
    try:
        include_training = getattr(args, 'include_training', False)
        profile = profiler.profile_agent(model_path, include_training=include_training)
        
        # Display results
        print(f"\n⚡ PERFORMANCE PROFILE RESULTS")
        print(f"=" * 50)
        print(f"Agent: {profile.agent_name}")
        
        # Performance metrics
        print(f"\n🚀 INFERENCE PERFORMANCE:")
        print(f"   Latency:       {profile.inference_metrics.execution_time_ms:.2f} ms")
        print(f"   Throughput:    {profile.inference_metrics.throughput_ops_per_sec:.0f} ops/sec")
        print(f"   Memory Usage:  {profile.inference_metrics.memory_usage_mb:.1f} MB")
        print(f"   Model Size:    {profile.model_size_mb:.1f} MB")
        
        # Component breakdown
        print(f"\n⏱️  COMPONENT BREAKDOWN:")
        print(f"   Forward Pass:     {profile.network_forward_time_ms:.2f} ms")
        print(f"   Preprocessing:    {profile.preprocessing_time_ms:.2f} ms")
        print(f"   Action Selection: {profile.action_selection_time_ms:.2f} ms")
        
        # System info
        system = profile.system_info
        print(f"\n💻 SYSTEM INFO:")
        print(f"   CPU Cores:      {system.cpu_count}")
        print(f"   RAM Available:  {system.available_ram_gb:.1f} GB")
        print(f"   GPU Available:  {'✅ Yes' if system.gpu_available else '❌ No'}")
        if system.gpu_available:
            print(f"   GPU:           {system.gpu_name}")
        
        # Performance assessment
        if profile.inference_metrics.execution_time_ms < 16:  # 60+ FPS
            perf_rating = "🟢 Excellent (Real-time capable)"
        elif profile.inference_metrics.execution_time_ms < 33:  # 30+ FPS
            perf_rating = "🟡 Good (Game-ready)"
        elif profile.inference_metrics.execution_time_ms < 100:  # 10+ FPS  
            perf_rating = "🟠 Fair (Usable)"
        else:
            perf_rating = "🔴 Poor (Too slow)"
        
        print(f"\n   Performance Rating: {perf_rating}")
        
        # Bottlenecks and suggestions
        if profile.bottlenecks:
            print(f"\n⚠️  BOTTLENECKS DETECTED:")
            for bottleneck in profile.bottlenecks:
                print(f"   • {bottleneck}")
        
        if profile.optimization_suggestions:
            print(f"\n💡 OPTIMIZATION SUGGESTIONS:")
            for suggestion in profile.optimization_suggestions[:5]:
                print(f"   • {suggestion}")
        
        print(f"\n⚡ Performance profiling completed!")
        
    except Exception as e:
        print(f"❌ Performance profiling failed: {e}")

def run_benchmark_suite(args):
    """Run standardized benchmark suite"""
    from benchmark_suite import BenchmarkSuite
    
    models = find_models()
    model_path = select_model(models, "Select model for benchmarking")
    
    if not model_path:
        return
    
    print(f"\n🏁 Running benchmark suite for: {Path(model_path).name}")
    print("   This comprehensive test may take 10-15 minutes...")
    
    suite = BenchmarkSuite()
    
    try:
        results = suite.run_full_benchmark(model_path, "standard")
        
        # Display results
        print(f"\n🏁 BENCHMARK SUITE RESULTS")
        print(f"=" * 50)
        print(f"Agent: {results.agent_name}")
        print(f"Overall Grade: {results.overall_grade} (Score: {results.overall_score:.2f})")
        print(f"Tests Passed: {results.tests_passed}/{results.total_tests}")
        
        # Category breakdown
        print(f"\n📊 CATEGORY BREAKDOWN:")
        for category, score in results.category_scores.items():
            grade = results.category_grades[category]
            print(f"   {category.title():<15} {grade} ({score:.2f})")
        
        # Test results summary
        print(f"\n🧪 TEST RESULTS:")
        for result in results.test_results:
            status = "✅" if result.passed else "❌"
            print(f"   {status} {result.test_name:<25} {result.performance_grade} ({result.score:.2f})")
        
        # Insights
        if results.strengths:
            print(f"\n💪 STRENGTHS:")
            for strength in results.strengths:
                print(f"   • {strength}")
        
        if results.weaknesses:
            print(f"\n⚠️  AREAS FOR IMPROVEMENT:")
            for weakness in results.weaknesses:
                print(f"   • {weakness}")
        
        if results.recommendations:
            print(f"\n💡 RECOMMENDATIONS:")
            for rec in results.recommendations:
                print(f"   • {rec}")
        
        print(f"\n🏁 Benchmark suite completed!")
        
    except Exception as e:
        print(f"❌ Benchmark suite failed: {e}")

def start_dashboard(args):
    """Start interactive web dashboard"""
    try:
        from evaluation_dashboard import EvaluationDashboard
        
        port = getattr(args, 'port', 5000)
        
        print(f"\n🌐 Starting evaluation dashboard on port {port}...")
        print("   The dashboard will open in your web browser")
        print("   Press Ctrl+C to stop the server")
        
        dashboard = EvaluationDashboard(port=port)
        dashboard.start_dashboard(open_browser=True)
        
    except ImportError as e:
        print(f"❌ Dashboard not available: {e}")
        print("   Install required packages: pip install flask plotly")
    except Exception as e:
        print(f"❌ Failed to start dashboard: {e}")

def system_benchmark(args):
    """Run system benchmark"""
    from performance_profiler import PerformanceProfiler
    
    print("\n🔧 Running system benchmark...")
    print("   Testing CPU, memory, and PyTorch performance")
    
    profiler = PerformanceProfiler()
    
    try:
        results = profiler.benchmark_system()
        
        print(f"\n🔧 SYSTEM BENCHMARK RESULTS")
        print(f"=" * 50)
        
        # CPU performance
        cpu_ops = results.get("cpu", {}).get("operations_per_second", 0)
        print(f"CPU Performance:    {cpu_ops:.0f} operations/sec")
        
        # Memory bandwidth
        memory_bw = results.get("memory", {}).get("memory_bandwidth_gb_per_sec", 0)
        print(f"Memory Bandwidth:   {memory_bw:.1f} GB/sec")
        
        # GPU info
        gpu_info = results.get("gpu", {})
        if gpu_info.get("available"):
            gpu_name = gpu_info.get("device_name", "Unknown")
            gpu_memory = gpu_info.get("memory_total_gb", 0)
            print(f"GPU:               {gpu_name} ({gpu_memory:.1f} GB)")
            
            gpu_matrix_perf = gpu_info.get("matrix_multiply_avg_ms", 0)
            print(f"GPU Matrix Perf:   {gpu_matrix_perf:.2f} ms")
        else:
            print(f"GPU:               Not available")
        
        # PyTorch performance
        pytorch_info = results.get("pytorch", {})
        conv_time = pytorch_info.get("conv2d_avg_ms", 0)
        linear_time = pytorch_info.get("linear_avg_ms", 0)
        device = pytorch_info.get("device", "cpu")
        
        print(f"\nPyTorch Performance on {device}:")
        print(f"   Conv2D Layer:    {conv_time:.3f} ms")
        print(f"   Linear Layer:    {linear_time:.3f} ms")
        
        # Performance assessment
        if cpu_ops > 100:
            cpu_rating = "🟢 Excellent"
        elif cpu_ops > 50:
            cpu_rating = "🟡 Good"
        else:
            cpu_rating = "🔴 Slow"
        
        if memory_bw > 10:
            memory_rating = "🟢 Excellent"
        elif memory_bw > 5:
            memory_rating = "🟡 Good"
        else:
            memory_rating = "🔴 Slow"
        
        print(f"\n📊 PERFORMANCE RATINGS:")
        print(f"   CPU:     {cpu_rating}")
        print(f"   Memory:  {memory_rating}")
        
        if gpu_info.get("available"):
            if gpu_matrix_perf < 10:
                gpu_rating = "🟢 Excellent"
            elif gpu_matrix_perf < 50:
                gpu_rating = "🟡 Good"
            else:
                gpu_rating = "🟠 Fair"
            print(f"   GPU:     {gpu_rating}")
        
        print(f"\n🔧 System benchmark completed!")
        
    except Exception as e:
        print(f"❌ System benchmark failed: {e}")

def interactive_menu():
    """Interactive menu for evaluation tools"""
    
    while True:
        print_banner()
        
        print("Choose an evaluation option:")
        print()
        print("📊 SINGLE AGENT ANALYSIS:")
        print("  1. 🎯 Evaluate Agent Performance    - Comprehensive performance testing")
        print("  2. 📈 Analyze Learning Curve        - Training progress and milestones") 
        print("  3. 🧠 Analyze Strategy              - Gameplay patterns and behavior")
        print("  4. ⚡ Profile Performance           - Speed and memory analysis")
        print("  5. 🏁 Run Benchmark Suite           - Standardized testing")
        print()
        print("🔄 MULTI-AGENT COMPARISON:")
        print("  6. ⚔️  Compare Agents               - Head-to-head performance comparison")
        print()
        print("🌐 INTERACTIVE TOOLS:")
        print("  7. 🌐 Start Web Dashboard           - Interactive web interface")
        print()
        print("🔧 SYSTEM:")
        print("  8. 🔧 System Benchmark              - Test hardware capabilities")
        print("  9. ❓ Help & Information           - Usage guide and tips")
        print("  0. 🚪 Exit")
        print()
        
        try:
            choice = input("Enter your choice (0-9): ").strip()
            
            if choice == "0":
                print("\n👋 Thank you for using the DQN Evaluation System!")
                break
                
            elif choice == "1":
                print("\n" + "="*60)
                evaluate_single_agent(None)
                
            elif choice == "2":
                print("\n" + "="*60)
                analyze_learning_curve(None)
                
            elif choice == "3":
                print("\n" + "="*60)
                analyze_strategy(None)
                
            elif choice == "4":
                print("\n" + "="*60)
                profile_performance(None)
                
            elif choice == "5":
                print("\n" + "="*60)
                run_benchmark_suite(None)
                
            elif choice == "6":
                print("\n" + "="*60)
                compare_agents(None)
                
            elif choice == "7":
                print("\n" + "="*60)
                start_dashboard(None)
                
            elif choice == "8":
                print("\n" + "="*60)
                system_benchmark(None)
                
            elif choice == "9":
                show_help()
                
            else:
                print("❌ Invalid choice. Please enter a number between 0-9.")
                
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ An error occurred: {e}")
        
        # Pause before showing menu again
        if choice != "0":
            input("\nPress Enter to continue...")
            print("\033c", end="")  # Clear screen

def show_help():
    """Show help information"""
    print("""
📖 DQN EVALUATION SYSTEM HELP
=============================

This system provides comprehensive evaluation tools for DQN Pong agents:

🎯 AGENT EVALUATION:
   • Statistical analysis of game performance
   • Win rates, scores, confidence intervals
   • Performance consistency testing
   • Saves detailed reports with plots

📈 LEARNING CURVE ANALYSIS:
   • Analyzes training progress from logs
   • Identifies learning phases and milestones  
   • Convergence analysis and recommendations
   • Requires training logs (progress.txt, JSON logs, etc.)

🧠 STRATEGY ANALYSIS:
   • Analyzes gameplay patterns and decision-making
   • Measures aggression, defense, adaptability
   • Identifies recurring behavioral patterns
   • Takes 5-10 minutes for detailed analysis

⚡ PERFORMANCE PROFILING:
   • Measures inference speed and memory usage
   • Identifies performance bottlenecks
   • System compatibility testing
   • Optimization recommendations

🏁 BENCHMARK SUITE:
   • Standardized testing across multiple categories
   • Performance, accuracy, robustness testing
   • Letter grades (A-F) for easy comparison
   • Comprehensive 10-15 minute evaluation

⚔️  AGENT COMPARISON:
   • Head-to-head performance comparison
   • Statistical significance testing
   • Strength and weakness analysis
   • Ranking systems

🌐 WEB DASHBOARD:
   • Interactive browser-based interface
   • Real-time plots and visualizations
   • All evaluation tools in one place
   • Requires Flask and Plotly packages

GETTING STARTED:
1. Train agents using: python train.py
2. Models are saved in models/ directory
3. Use any evaluation tool to analyze performance
4. Results saved in evaluation_results/

For best results:
• Train multiple agents with different configurations
• Keep training logs for learning analysis
• Use benchmark suite for standardized comparison
• Web dashboard for interactive exploration

TROUBLESHOOTING:
• Missing models: Train agents first with train.py
• Missing logs: Enable logging during training
• Slow evaluation: Reduce episode counts
• Dashboard issues: Install flask and plotly

Visit the project documentation for more details!
""")

def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description="DQN Pong Agent Evaluation System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python evaluate.py                          # Interactive menu
  python evaluate.py --evaluate model.pth    # Quick evaluation
  python evaluate.py --compare                # Compare multiple agents
  python evaluate.py --dashboard              # Start web dashboard
  python evaluate.py --benchmark model.pth   # Run benchmark suite
  python evaluate.py --system-benchmark      # Test system performance
        """
    )
    
    parser.add_argument('--evaluate', metavar='MODEL', 
                       help='Evaluate a specific model')
    parser.add_argument('--compare', action='store_true',
                       help='Compare multiple agents')
    parser.add_argument('--learning', metavar='MODEL',
                       help='Analyze learning curve for model')
    parser.add_argument('--strategy', metavar='MODEL', 
                       help='Analyze strategy for model')
    parser.add_argument('--profile', metavar='MODEL',
                       help='Profile performance for model')
    parser.add_argument('--benchmark', metavar='MODEL',
                       help='Run benchmark suite on model')
    parser.add_argument('--dashboard', action='store_true',
                       help='Start interactive web dashboard')
    parser.add_argument('--system-benchmark', action='store_true',
                       help='Run system performance benchmark')
    
    # Options
    parser.add_argument('--episodes', type=int, default=None,
                       help='Number of episodes for evaluation')
    parser.add_argument('--port', type=int, default=5000,
                       help='Port for web dashboard')
    parser.add_argument('--include-training', action='store_true',
                       help='Include training performance profiling')
    parser.add_argument('--no-deps-check', action='store_true',
                       help='Skip dependency checking')
    
    args = parser.parse_args()
    
    # Check dependencies unless skipped
    if not args.no_deps_check and not check_dependencies():
        return 1
    
    # Handle command line arguments
    if args.evaluate:
        if not Path(args.evaluate).exists():
            print(f"❌ Model file not found: {args.evaluate}")
            return 1
        print(f"🎯 Evaluating: {args.evaluate}")
        # Mock args object for consistency
        class MockArgs:
            episodes = args.episodes
        evaluate_single_agent(MockArgs())
        
    elif args.compare:
        compare_agents(args)
        
    elif args.learning:
        if not Path(args.learning).exists():
            print(f"❌ Model file not found: {args.learning}")
            return 1
        print(f"📈 Analyzing learning curve for: {args.learning}")
        # Set model path in a way that analyze_learning_curve can use
        # This is a simplified approach for CLI usage
        analyze_learning_curve(args)
        
    elif args.strategy:
        if not Path(args.strategy).exists():
            print(f"❌ Model file not found: {args.strategy}")
            return 1
        print(f"🧠 Analyzing strategy for: {args.strategy}")
        analyze_strategy(args)
        
    elif args.profile:
        if not Path(args.profile).exists():
            print(f"❌ Model file not found: {args.profile}")
            return 1
        print(f"⚡ Profiling performance for: {args.profile}")
        profile_performance(args)
        
    elif args.benchmark:
        if not Path(args.benchmark).exists():
            print(f"❌ Model file not found: {args.benchmark}")
            return 1
        print(f"🏁 Benchmarking: {args.benchmark}")
        run_benchmark_suite(args)
        
    elif args.dashboard:
        start_dashboard(args)
        
    elif args.system_benchmark:
        system_benchmark(args)
        
    else:
        # No arguments provided - run interactive menu
        interactive_menu()
    
    return 0


if __name__ == "__main__":
    try:
        exit_code = main()
        sys.exit(exit_code)
    except KeyboardInterrupt:
        print("\n\n👋 Goodbye!")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        sys.exit(1)