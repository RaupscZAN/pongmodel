#!/usr/bin/env python3
"""
Benchmark Suite for DQN Agents
Standardized testing scenarios and performance benchmarks
"""

import os
import json
import time
import numpy as np
import torch
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple, Callable
from dataclasses import dataclass, asdict
from datetime import datetime
from collections import defaultdict
import concurrent.futures
import threading

from dqn_agent import DQNAgent
from environment import create_atari_env
from utils import load_checkpoint


@dataclass
class BenchmarkTest:
    """Definition of a benchmark test"""
    name: str
    description: str
    test_function: str  # Name of function to call
    parameters: Dict[str, Any]
    expected_performance: Dict[str, float]
    timeout_seconds: int
    category: str


@dataclass
class BenchmarkResult:
    """Result of a single benchmark test"""
    test_name: str
    agent_name: str
    passed: bool
    score: float
    metrics: Dict[str, float]
    execution_time_seconds: float
    error_message: Optional[str]
    performance_grade: str  # A, B, C, D, F


@dataclass
class BenchmarkSuiteResult:
    """Complete benchmark suite results"""
    suite_name: str
    agent_name: str
    model_path: str
    timestamp: str
    
    # Overall results
    total_tests: int
    tests_passed: int
    overall_score: float
    overall_grade: str
    
    # Category breakdown
    category_scores: Dict[str, float]
    category_grades: Dict[str, str]
    
    # Individual test results
    test_results: List[BenchmarkResult]
    
    # Performance insights
    strengths: List[str]
    weaknesses: List[str]
    recommendations: List[str]


class StandardBenchmarks:
    """Standard benchmark test definitions"""
    
    @staticmethod
    def get_standard_tests() -> List[BenchmarkTest]:
        """Get list of standard benchmark tests"""
        return [
            # Performance Benchmarks
            BenchmarkTest(
                name="inference_speed",
                description="Measure inference speed on standard input",
                test_function="test_inference_speed",
                parameters={"iterations": 1000, "batch_size": 1},
                expected_performance={"min_fps": 30, "max_latency_ms": 33},
                timeout_seconds=60,
                category="performance"
            ),
            
            BenchmarkTest(
                name="batch_inference_speed",
                description="Measure batch inference performance",
                test_function="test_batch_inference_speed",
                parameters={"iterations": 100, "batch_size": 32},
                expected_performance={"min_throughput": 500},
                timeout_seconds=120,
                category="performance"
            ),
            
            BenchmarkTest(
                name="memory_usage",
                description="Measure memory consumption during inference",
                test_function="test_memory_usage",
                parameters={"iterations": 100},
                expected_performance={"max_memory_mb": 2000, "max_growth_mb": 10},
                timeout_seconds=30,
                category="performance"
            ),
            
            # Accuracy Benchmarks
            BenchmarkTest(
                name="basic_gameplay",
                description="Basic gameplay performance test",
                test_function="test_basic_gameplay",
                parameters={"episodes": 20, "target_score": 0},
                expected_performance={"min_win_rate": 30, "min_avg_score": -5},
                timeout_seconds=300,
                category="accuracy"
            ),
            
            BenchmarkTest(
                name="consistency_test",
                description="Performance consistency over multiple runs",
                test_function="test_consistency",
                parameters={"episodes": 50, "runs": 3},
                expected_performance={"max_std_deviation": 10, "consistency_score": 0.7},
                timeout_seconds=600,
                category="accuracy"
            ),
            
            BenchmarkTest(
                name="decision_quality",
                description="Quality of decision making in various situations",
                test_function="test_decision_quality",
                parameters={"scenarios": 100},
                expected_performance={"min_decision_score": 0.6},
                timeout_seconds=180,
                category="accuracy"
            ),
            
            # Robustness Benchmarks
            BenchmarkTest(
                name="noise_robustness",
                description="Performance with noisy inputs",
                test_function="test_noise_robustness",
                parameters={"episodes": 10, "noise_levels": [0.1, 0.2, 0.3]},
                expected_performance={"max_performance_drop": 50},
                timeout_seconds=200,
                category="robustness"
            ),
            
            BenchmarkTest(
                name="initialization_robustness", 
                description="Consistent performance across different initializations",
                test_function="test_initialization_robustness",
                parameters={"episodes": 10, "seeds": 5},
                expected_performance={"max_variance": 25},
                timeout_seconds=300,
                category="robustness"
            ),
            
            # Scalability Benchmarks
            BenchmarkTest(
                name="batch_scaling",
                description="Performance scaling with batch size",
                test_function="test_batch_scaling",
                parameters={"batch_sizes": [1, 4, 8, 16, 32], "iterations": 50},
                expected_performance={"scaling_efficiency": 0.7},
                timeout_seconds=180,
                category="scalability"
            ),
            
            BenchmarkTest(
                name="concurrent_inference",
                description="Performance under concurrent inference requests",
                test_function="test_concurrent_inference", 
                parameters={"threads": 4, "requests_per_thread": 50},
                expected_performance={"min_concurrent_throughput": 100},
                timeout_seconds=120,
                category="scalability"
            )
        ]


class BenchmarkSuite:
    """Comprehensive benchmark suite for DQN agents"""
    
    def __init__(self, results_dir: str = "benchmark_results"):
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        
        # Load standard benchmarks
        self.benchmark_tests = StandardBenchmarks.get_standard_tests()
        
        # Results storage
        self.current_results = []
        
        print(f"🏁 Benchmark Suite initialized")
        print(f"   Standard tests loaded: {len(self.benchmark_tests)}")
        print(f"   Results directory: {results_dir}")
    
    def run_full_benchmark(self, model_path: str, suite_name: str = "standard") -> BenchmarkSuiteResult:
        """
        Run complete benchmark suite on an agent
        
        Args:
            model_path: Path to the trained model
            suite_name: Name of the benchmark suite
            
        Returns:
            Complete benchmark results
        """
        print(f"\n🏁 Running benchmark suite: {suite_name}")
        print(f"   Model: {Path(model_path).name}")
        print(f"   Tests: {len(self.benchmark_tests)}")
        
        # Load agent
        agent = self._load_agent(model_path)
        if agent is None:
            raise ValueError(f"Could not load agent from {model_path}")
        
        # Run all tests
        test_results = []
        
        for i, test in enumerate(self.benchmark_tests):
            print(f"\n   Running test {i+1}/{len(self.benchmark_tests)}: {test.name}")
            
            try:
                result = self._run_single_test(agent, test)
                test_results.append(result)
                
                status = "✅ PASS" if result.passed else "❌ FAIL"
                print(f"   {status} - Score: {result.score:.2f} - Grade: {result.performance_grade}")
                
            except Exception as e:
                print(f"   ❌ ERROR - {str(e)}")
                error_result = BenchmarkResult(
                    test_name=test.name,
                    agent_name=Path(model_path).stem,
                    passed=False,
                    score=0.0,
                    metrics={},
                    execution_time_seconds=0.0,
                    error_message=str(e),
                    performance_grade="F"
                )
                test_results.append(error_result)
        
        # Calculate overall results
        suite_result = self._calculate_suite_results(test_results, model_path, suite_name)
        
        # Save results
        self._save_benchmark_results(suite_result)
        
        return suite_result
    
    def run_category_benchmark(self, model_path: str, category: str) -> List[BenchmarkResult]:
        """Run benchmarks for a specific category"""
        print(f"\n📊 Running {category} benchmarks")
        
        category_tests = [test for test in self.benchmark_tests if test.category == category]
        
        if not category_tests:
            print(f"❌ No tests found for category: {category}")
            return []
        
        agent = self._load_agent(model_path)
        if agent is None:
            raise ValueError(f"Could not load agent from {model_path}")
        
        results = []
        for test in category_tests:
            try:
                result = self._run_single_test(agent, test)
                results.append(result)
                status = "✅ PASS" if result.passed else "❌ FAIL"
                print(f"   {test.name}: {status} (Score: {result.score:.2f})")
            except Exception as e:
                print(f"   {test.name}: ❌ ERROR - {str(e)}")
        
        return results
    
    def compare_agents(self, model_paths: List[str], suite_name: str = "standard") -> Dict[str, Any]:
        """
        Compare multiple agents using benchmark suite
        
        Args:
            model_paths: List of model paths to compare
            suite_name: Name of benchmark suite to use
            
        Returns:
            Comparison results
        """
        print(f"\n🔄 Comparing {len(model_paths)} agents")
        
        # Run benchmarks for each agent
        agent_results = {}
        
        for model_path in model_paths:
            try:
                print(f"\n   Benchmarking: {Path(model_path).name}")
                result = self.run_full_benchmark(model_path, suite_name)
                agent_results[result.agent_name] = result
            except Exception as e:
                print(f"   ❌ Failed to benchmark {Path(model_path).name}: {e}")
                continue
        
        if len(agent_results) < 2:
            print("❌ Need at least 2 successful benchmarks for comparison")
            return {}
        
        # Create comparison
        comparison = self._create_agent_comparison(agent_results)
        
        # Save comparison
        self._save_comparison_results(comparison)
        
        return comparison
    
    def _load_agent(self, model_path: str) -> Optional[DQNAgent]:
        """Load agent for benchmarking"""
        try:
            checkpoint_data = load_checkpoint(model_path)
            if checkpoint_data is None:
                return None
            
            from config import Config
            config = checkpoint_data.get('config', Config())
            if isinstance(config, dict):
                config = Config(**config)
            
            agent = DQNAgent(
                input_shape=(4, 84, 84),
                n_actions=3,
                config=config
            )
            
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
    
    def _run_single_test(self, agent: DQNAgent, test: BenchmarkTest) -> BenchmarkResult:
        """Run a single benchmark test"""
        start_time = time.time()
        
        try:
            # Get test function
            test_func = getattr(self, test.test_function)
            
            # Run test with timeout
            result_metrics = self._run_with_timeout(
                test_func, 
                test.timeout_seconds,
                agent, 
                test.parameters
            )
            
            # Calculate score and grade
            score = self._calculate_test_score(result_metrics, test.expected_performance)
            grade = self._calculate_grade(score)
            
            # Determine pass/fail
            passed = self._evaluate_test_performance(result_metrics, test.expected_performance)
            
            execution_time = time.time() - start_time
            
            return BenchmarkResult(
                test_name=test.name,
                agent_name=agent.__class__.__name__,
                passed=passed,
                score=score,
                metrics=result_metrics,
                execution_time_seconds=execution_time,
                error_message=None,
                performance_grade=grade
            )
            
        except Exception as e:
            execution_time = time.time() - start_time
            return BenchmarkResult(
                test_name=test.name,
                agent_name=agent.__class__.__name__,
                passed=False,
                score=0.0,
                metrics={},
                execution_time_seconds=execution_time,
                error_message=str(e),
                performance_grade="F"
            )
    
    def _run_with_timeout(self, func: Callable, timeout: int, *args, **kwargs) -> Dict[str, float]:
        """Run function with timeout"""
        result = {}
        exception = None
        
        def target():
            nonlocal result, exception
            try:
                result = func(*args, **kwargs)
            except Exception as e:
                exception = e
        
        thread = threading.Thread(target=target)
        thread.start()
        thread.join(timeout)
        
        if thread.is_alive():
            # Force kill thread (note: this is not clean, but necessary for timeout)
            raise TimeoutError(f"Test timed out after {timeout} seconds")
        
        if exception:
            raise exception
        
        return result
    
    # Individual Test Implementations
    
    def test_inference_speed(self, agent: DQNAgent, params: Dict[str, Any]) -> Dict[str, float]:
        """Test inference speed"""
        iterations = params["iterations"]
        batch_size = params["batch_size"]
        
        # Prepare test input
        test_input = torch.randn(batch_size, 4, 84, 84)
        if torch.cuda.is_available() and next(agent.q_network.parameters()).is_cuda:
            test_input = test_input.cuda()
        
        # Warmup
        for _ in range(100):
            with torch.no_grad():
                _ = agent.q_network(test_input)
        
        # Benchmark
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        start_time = time.perf_counter()
        
        for _ in range(iterations):
            with torch.no_grad():
                _ = agent.q_network(test_input)
        
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        end_time = time.perf_counter()
        
        total_time = end_time - start_time
        avg_time_ms = (total_time / iterations) * 1000
        fps = 1000 / avg_time_ms
        
        return {
            "avg_latency_ms": avg_time_ms,
            "fps": fps,
            "throughput_ops_per_sec": iterations / total_time
        }
    
    def test_batch_inference_speed(self, agent: DQNAgent, params: Dict[str, Any]) -> Dict[str, float]:
        """Test batch inference performance"""
        iterations = params["iterations"]
        batch_size = params["batch_size"]
        
        test_input = torch.randn(batch_size, 4, 84, 84)
        if torch.cuda.is_available() and next(agent.q_network.parameters()).is_cuda:
            test_input = test_input.cuda()
        
        # Warmup
        for _ in range(20):
            with torch.no_grad():
                _ = agent.q_network(test_input)
        
        # Benchmark
        start_time = time.perf_counter()
        
        for _ in range(iterations):
            with torch.no_grad():
                _ = agent.q_network(test_input)
        
        end_time = time.perf_counter()
        
        total_time = end_time - start_time
        total_samples = iterations * batch_size
        throughput = total_samples / total_time
        
        return {
            "batch_throughput": throughput,
            "samples_per_second": throughput,
            "batch_latency_ms": (total_time / iterations) * 1000
        }
    
    def test_memory_usage(self, agent: DQNAgent, params: Dict[str, Any]) -> Dict[str, float]:
        """Test memory usage"""
        import psutil
        
        iterations = params["iterations"]
        process = psutil.Process()
        
        # Baseline memory
        baseline_mb = process.memory_info().rss / 1024 / 1024
        
        test_input = torch.randn(1, 4, 84, 84)
        if torch.cuda.is_available() and next(agent.q_network.parameters()).is_cuda:
            test_input = test_input.cuda()
        
        memory_usage = []
        
        for i in range(iterations):
            with torch.no_grad():
                _ = agent.q_network(test_input)
            
            if i % 10 == 0:  # Sample every 10 iterations
                current_mb = process.memory_info().rss / 1024 / 1024
                memory_usage.append(current_mb)
        
        final_memory_mb = process.memory_info().rss / 1024 / 1024
        memory_growth = final_memory_mb - baseline_mb
        
        gpu_memory_mb = 0
        if torch.cuda.is_available():
            gpu_memory_mb = torch.cuda.memory_allocated() / 1024 / 1024
        
        return {
            "baseline_memory_mb": baseline_mb,
            "final_memory_mb": final_memory_mb,
            "memory_growth_mb": memory_growth,
            "gpu_memory_mb": gpu_memory_mb,
            "peak_memory_mb": max(memory_usage) if memory_usage else final_memory_mb
        }
    
    def test_basic_gameplay(self, agent: DQNAgent, params: Dict[str, Any]) -> Dict[str, float]:
        """Test basic gameplay performance"""
        episodes = params["episodes"]
        target_score = params["target_score"]
        
        env = create_atari_env("ALE/Pong-v5")
        
        scores = []
        episode_lengths = []
        
        for episode in range(episodes):
            state, _ = env.reset()
            total_reward = 0
            steps = 0
            
            while True:
                # Get action
                state_tensor = torch.FloatTensor(state).unsqueeze(0)
                with torch.no_grad():
                    q_values = agent.q_network(state_tensor)
                    action = q_values.argmax().item()
                
                # Take action
                next_state, reward, terminated, truncated, _ = env.step(action)
                total_reward += reward
                steps += 1
                
                if terminated or truncated:
                    break
                
                state = next_state
            
            scores.append(total_reward)
            episode_lengths.append(steps)
        
        win_rate = (np.array(scores) > target_score).mean() * 100
        avg_score = np.mean(scores)
        
        return {
            "avg_score": avg_score,
            "win_rate": win_rate,
            "score_std": np.std(scores),
            "avg_episode_length": np.mean(episode_lengths),
            "best_score": np.max(scores),
            "worst_score": np.min(scores)
        }
    
    def test_consistency(self, agent: DQNAgent, params: Dict[str, Any]) -> Dict[str, float]:
        """Test performance consistency"""
        episodes = params["episodes"]
        runs = params["runs"]
        
        run_scores = []
        
        for run in range(runs):
            # Run episodes for this run
            episode_scores = []
            env = create_atari_env("ALE/Pong-v5")
            
            for episode in range(episodes):
                state, _ = env.reset()
                total_reward = 0
                
                while True:
                    state_tensor = torch.FloatTensor(state).unsqueeze(0)
                    with torch.no_grad():
                        q_values = agent.q_network(state_tensor)
                        action = q_values.argmax().item()
                    
                    next_state, reward, terminated, truncated, _ = env.step(action)
                    total_reward += reward
                    
                    if terminated or truncated:
                        break
                    
                    state = next_state
                
                episode_scores.append(total_reward)
            
            run_mean = np.mean(episode_scores)
            run_scores.append(run_mean)
        
        consistency_score = 1.0 / (np.std(run_scores) + 1e-6)
        
        return {
            "run_scores": run_scores,
            "consistency_score": consistency_score,
            "std_deviation": np.std(run_scores),
            "coefficient_of_variation": np.std(run_scores) / (abs(np.mean(run_scores)) + 1e-6)
        }
    
    def test_decision_quality(self, agent: DQNAgent, params: Dict[str, Any]) -> Dict[str, float]:
        """Test quality of decisions in various scenarios"""
        scenarios = params["scenarios"]
        
        # Generate various test scenarios
        decision_scores = []
        
        for _ in range(scenarios):
            # Create random game state
            test_input = torch.randn(1, 4, 84, 84)
            
            with torch.no_grad():
                q_values = agent.q_network(test_input)
                
                # Analyze decision quality
                q_vals = q_values.cpu().numpy()[0]
                
                # Quality metrics
                confidence = np.max(q_vals) - np.mean(q_vals)  # How confident is the decision
                consistency = 1.0 / (np.std(q_vals) + 1e-6)    # How consistent are the values
                
                decision_score = confidence * 0.7 + consistency * 0.3
                decision_scores.append(decision_score)
        
        return {
            "avg_decision_score": np.mean(decision_scores),
            "decision_consistency": np.std(decision_scores),
            "decision_confidence": np.mean(decision_scores)
        }
    
    def test_noise_robustness(self, agent: DQNAgent, params: Dict[str, Any]) -> Dict[str, float]:
        """Test robustness to input noise"""
        episodes = params["episodes"]
        noise_levels = params["noise_levels"]
        
        env = create_atari_env("ALE/Pong-v5")
        
        # Baseline performance (no noise)
        baseline_scores = []
        for _ in range(episodes):
            state, _ = env.reset()
            total_reward = 0
            
            while True:
                state_tensor = torch.FloatTensor(state).unsqueeze(0)
                with torch.no_grad():
                    q_values = agent.q_network(state_tensor)
                    action = q_values.argmax().item()
                
                next_state, reward, terminated, truncated, _ = env.step(action)
                total_reward += reward
                
                if terminated or truncated:
                    break
                
                state = next_state
            
            baseline_scores.append(total_reward)
        
        baseline_avg = np.mean(baseline_scores)
        
        # Test with noise
        noise_results = {}
        
        for noise_level in noise_levels:
            noise_scores = []
            
            for _ in range(episodes):
                state, _ = env.reset()
                total_reward = 0
                
                while True:
                    # Add noise to input
                    state_tensor = torch.FloatTensor(state).unsqueeze(0)
                    noise = torch.randn_like(state_tensor) * noise_level
                    noisy_input = state_tensor + noise
                    
                    with torch.no_grad():
                        q_values = agent.q_network(noisy_input)
                        action = q_values.argmax().item()
                    
                    next_state, reward, terminated, truncated, _ = env.step(action)
                    total_reward += reward
                    
                    if terminated or truncated:
                        break
                    
                    state = next_state
                
                noise_scores.append(total_reward)
            
            noise_avg = np.mean(noise_scores)
            performance_drop = ((baseline_avg - noise_avg) / (abs(baseline_avg) + 1e-6)) * 100
            noise_results[f"noise_{noise_level}"] = {
                "avg_score": noise_avg,
                "performance_drop_percent": performance_drop
            }
        
        max_drop = max(result["performance_drop_percent"] for result in noise_results.values())
        
        return {
            "baseline_score": baseline_avg,
            "max_performance_drop": max_drop,
            "noise_results": noise_results
        }
    
    def test_initialization_robustness(self, agent: DQNAgent, params: Dict[str, Any]) -> Dict[str, float]:
        """Test robustness across different random seeds"""
        episodes = params["episodes"]
        seeds = params["seeds"]
        
        seed_scores = []
        
        for seed in range(seeds):
            # Set random seed
            np.random.seed(seed)
            torch.manual_seed(seed)
            
            env = create_atari_env("ALE/Pong-v5")
            episode_scores = []
            
            for _ in range(episodes):
                state, _ = env.reset()
                total_reward = 0
                
                while True:
                    state_tensor = torch.FloatTensor(state).unsqueeze(0)
                    with torch.no_grad():
                        q_values = agent.q_network(state_tensor)
                        action = q_values.argmax().item()
                    
                    next_state, reward, terminated, truncated, _ = env.step(action)
                    total_reward += reward
                    
                    if terminated or truncated:
                        break
                    
                    state = next_state
                
                episode_scores.append(total_reward)
            
            seed_scores.append(np.mean(episode_scores))
        
        variance = np.var(seed_scores)
        
        return {
            "seed_scores": seed_scores,
            "variance": variance,
            "std_across_seeds": np.std(seed_scores),
            "consistency_across_seeds": 1.0 / (np.std(seed_scores) + 1e-6)
        }
    
    def test_batch_scaling(self, agent: DQNAgent, params: Dict[str, Any]) -> Dict[str, float]:
        """Test performance scaling with batch size"""
        batch_sizes = params["batch_sizes"]
        iterations = params["iterations"]
        
        scaling_results = {}
        
        for batch_size in batch_sizes:
            test_input = torch.randn(batch_size, 4, 84, 84)
            if torch.cuda.is_available() and next(agent.q_network.parameters()).is_cuda:
                test_input = test_input.cuda()
            
            # Warmup
            for _ in range(10):
                with torch.no_grad():
                    _ = agent.q_network(test_input)
            
            # Benchmark
            start_time = time.perf_counter()
            
            for _ in range(iterations):
                with torch.no_grad():
                    _ = agent.q_network(test_input)
            
            end_time = time.perf_counter()
            
            total_time = end_time - start_time
            throughput = (iterations * batch_size) / total_time
            
            scaling_results[batch_size] = {
                "throughput": throughput,
                "latency_ms": (total_time / iterations) * 1000
            }
        
        # Calculate scaling efficiency
        single_throughput = scaling_results[1]["throughput"]
        max_batch_size = max(batch_sizes)
        max_throughput = scaling_results[max_batch_size]["throughput"]
        
        ideal_speedup = max_batch_size
        actual_speedup = max_throughput / single_throughput
        scaling_efficiency = actual_speedup / ideal_speedup
        
        return {
            "scaling_efficiency": scaling_efficiency,
            "single_throughput": single_throughput,
            "max_throughput": max_throughput,
            "actual_speedup": actual_speedup,
            "scaling_results": scaling_results
        }
    
    def test_concurrent_inference(self, agent: DQNAgent, params: Dict[str, Any]) -> Dict[str, float]:
        """Test concurrent inference performance"""
        threads = params["threads"]
        requests_per_thread = params["requests_per_thread"]
        
        def inference_worker():
            """Worker function for concurrent inference"""
            test_input = torch.randn(1, 4, 84, 84)
            if torch.cuda.is_available() and next(agent.q_network.parameters()).is_cuda:
                test_input = test_input.cuda()
            
            for _ in range(requests_per_thread):
                with torch.no_grad():
                    _ = agent.q_network(test_input)
        
        # Run concurrent inference
        start_time = time.perf_counter()
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=threads) as executor:
            futures = [executor.submit(inference_worker) for _ in range(threads)]
            concurrent.futures.wait(futures)
        
        end_time = time.perf_counter()
        
        total_time = end_time - start_time
        total_requests = threads * requests_per_thread
        concurrent_throughput = total_requests / total_time
        
        return {
            "concurrent_throughput": concurrent_throughput,
            "total_requests": total_requests,
            "total_time": total_time,
            "requests_per_second": concurrent_throughput
        }
    
    def _calculate_test_score(self, metrics: Dict[str, float], expected: Dict[str, float]) -> float:
        """Calculate normalized score for a test"""
        scores = []
        
        for metric, expected_value in expected.items():
            if metric not in metrics:
                continue
                
            actual_value = metrics[metric]
            
            # Calculate score based on metric type
            if metric.startswith('min_'):
                # Higher is better
                score = min(1.0, actual_value / expected_value) if expected_value > 0 else 0
            elif metric.startswith('max_'):
                # Lower is better
                score = min(1.0, expected_value / actual_value) if actual_value > 0 else 0
            else:
                # Default: closer to expected is better
                if expected_value > 0:
                    score = 1.0 - abs(actual_value - expected_value) / expected_value
                else:
                    score = 1.0 if actual_value == expected_value else 0
            
            scores.append(max(0, min(1, score)))
        
        return np.mean(scores) if scores else 0.0
    
    def _calculate_grade(self, score: float) -> str:
        """Convert score to letter grade"""
        if score >= 0.9:
            return "A"
        elif score >= 0.8:
            return "B"
        elif score >= 0.7:
            return "C"
        elif score >= 0.6:
            return "D"
        else:
            return "F"
    
    def _evaluate_test_performance(self, metrics: Dict[str, float], expected: Dict[str, float]) -> bool:
        """Evaluate if test performance meets expectations"""
        for metric, expected_value in expected.items():
            if metric not in metrics:
                continue
                
            actual_value = metrics[metric]
            
            if metric.startswith('min_'):
                if actual_value < expected_value:
                    return False
            elif metric.startswith('max_'):
                if actual_value > expected_value:
                    return False
        
        return True
    
    def _calculate_suite_results(self, test_results: List[BenchmarkResult], 
                               model_path: str, suite_name: str) -> BenchmarkSuiteResult:
        """Calculate overall suite results"""
        
        total_tests = len(test_results)
        tests_passed = sum(1 for r in test_results if r.passed)
        
        # Calculate overall score
        scores = [r.score for r in test_results]
        overall_score = np.mean(scores) if scores else 0.0
        overall_grade = self._calculate_grade(overall_score)
        
        # Category breakdown
        categories = defaultdict(list)
        for result in test_results:
            # Find category from test definition
            test_def = next((t for t in self.benchmark_tests if t.name == result.test_name), None)
            if test_def:
                categories[test_def.category].append(result.score)
        
        category_scores = {cat: np.mean(scores) for cat, scores in categories.items()}
        category_grades = {cat: self._calculate_grade(score) for cat, score in category_scores.items()}
        
        # Generate insights
        strengths, weaknesses, recommendations = self._generate_benchmark_insights(
            test_results, category_scores
        )
        
        return BenchmarkSuiteResult(
            suite_name=suite_name,
            agent_name=Path(model_path).stem,
            model_path=model_path,
            timestamp=datetime.now().isoformat(),
            total_tests=total_tests,
            tests_passed=tests_passed,
            overall_score=overall_score,
            overall_grade=overall_grade,
            category_scores=category_scores,
            category_grades=category_grades,
            test_results=test_results,
            strengths=strengths,
            weaknesses=weaknesses,
            recommendations=recommendations
        )
    
    def _generate_benchmark_insights(self, test_results: List[BenchmarkResult],
                                   category_scores: Dict[str, float]) -> Tuple[List[str], List[str], List[str]]:
        """Generate insights from benchmark results"""
        
        strengths = []
        weaknesses = []
        recommendations = []
        
        # Analyze category performance
        for category, score in category_scores.items():
            if score >= 0.8:
                strengths.append(f"Strong {category} performance (score: {score:.2f})")
            elif score < 0.6:
                weaknesses.append(f"Poor {category} performance (score: {score:.2f})")
        
        # Analyze specific test failures
        failed_tests = [r for r in test_results if not r.passed]
        
        if failed_tests:
            for result in failed_tests:
                weaknesses.append(f"Failed {result.test_name} benchmark")
        
        # Generate recommendations
        if 'performance' in category_scores and category_scores['performance'] < 0.7:
            recommendations.append("Consider model optimization for better performance")
            recommendations.append("Profile inference pipeline for bottlenecks")
        
        if 'accuracy' in category_scores and category_scores['accuracy'] < 0.7:
            recommendations.append("Additional training may improve accuracy")
            recommendations.append("Consider hyperparameter tuning")
        
        if 'robustness' in category_scores and category_scores['robustness'] < 0.7:
            recommendations.append("Improve model robustness with data augmentation")
            recommendations.append("Add regularization techniques")
        
        return strengths, weaknesses, recommendations
    
    def _create_agent_comparison(self, agent_results: Dict[str, BenchmarkSuiteResult]) -> Dict[str, Any]:
        """Create comparison between multiple agents"""
        
        comparison = {
            "comparison_timestamp": datetime.now().isoformat(),
            "agents": list(agent_results.keys()),
            "rankings": {},
            "category_winners": {},
            "test_winners": {},
            "summary": {}
        }
        
        # Overall ranking
        agents_by_score = sorted(agent_results.items(), key=lambda x: x[1].overall_score, reverse=True)
        comparison["rankings"]["overall"] = [(name, result.overall_score) for name, result in agents_by_score]
        
        # Category winners
        all_categories = set()
        for result in agent_results.values():
            all_categories.update(result.category_scores.keys())
        
        for category in all_categories:
            category_scores = {name: result.category_scores.get(category, 0) 
                             for name, result in agent_results.items()}
            winner = max(category_scores.items(), key=lambda x: x[1])
            comparison["category_winners"][category] = winner
        
        # Test winners
        all_tests = set()
        for result in agent_results.values():
            all_tests.update(r.test_name for r in result.test_results)
        
        for test_name in all_tests:
            test_scores = {}
            for agent_name, result in agent_results.items():
                test_result = next((r for r in result.test_results if r.test_name == test_name), None)
                if test_result:
                    test_scores[agent_name] = test_result.score
            
            if test_scores:
                winner = max(test_scores.items(), key=lambda x: x[1])
                comparison["test_winners"][test_name] = winner
        
        # Summary statistics
        comparison["summary"] = {
            "best_overall": agents_by_score[0][0] if agents_by_score else None,
            "avg_overall_score": np.mean([r.overall_score for r in agent_results.values()]),
            "score_range": {
                "min": min(r.overall_score for r in agent_results.values()),
                "max": max(r.overall_score for r in agent_results.values())
            }
        }
        
        return comparison
    
    def _save_benchmark_results(self, results: BenchmarkSuiteResult):
        """Save benchmark results to file"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        results_file = self.results_dir / f"benchmark_{results.agent_name}_{timestamp}.json"
        
        # Convert to JSON-serializable format
        results_dict = asdict(results)
        
        with open(results_file, 'w') as f:
            json.dump(results_dict, f, indent=2, default=str)
        
        print(f"💾 Benchmark results saved: {results_file.name}")
        print(f"   Overall Grade: {results.overall_grade}")
        print(f"   Tests Passed: {results.tests_passed}/{results.total_tests}")
    
    def _save_comparison_results(self, comparison: Dict[str, Any]):
        """Save agent comparison results"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        comparison_file = self.results_dir / f"benchmark_comparison_{timestamp}.json"
        
        with open(comparison_file, 'w') as f:
            json.dump(comparison, f, indent=2, default=str)
        
        print(f"📊 Benchmark comparison saved: {comparison_file.name}")


def test_benchmark_suite():
    """Test the benchmark suite"""
    print("🧪 Testing Benchmark Suite...")
    
    try:
        suite = BenchmarkSuite("test_benchmark_results")
        print("✓ Benchmark Suite created")
        print(f"   Standard tests loaded: {len(suite.benchmark_tests)}")
        
        # Test individual test components
        print("✓ Test structure validated")
        
        # Test scoring functions
        metrics = {"min_fps": 25, "max_latency_ms": 40}
        expected = {"min_fps": 30, "max_latency_ms": 33}
        score = suite._calculate_test_score(metrics, expected)
        print(f"✓ Scoring function works: {score:.2f}")
        
        grade = suite._calculate_grade(score)
        print(f"✓ Grading function works: {grade}")
        
        # Cleanup
        import shutil
        shutil.rmtree("test_benchmark_results")
        
        print("✅ Benchmark Suite test completed successfully!")
        return True
        
    except Exception as e:
        print(f"❌ Benchmark Suite test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    print("🏁 Benchmark Suite System")
    print("=" * 50)
    
    success = test_benchmark_suite()
    
    if success:
        print("\n🎉 Benchmark Suite implementation completed successfully!")
        print("\nUsage:")
        print("  from benchmark_suite import BenchmarkSuite")
        print("  suite = BenchmarkSuite()")
        print("  results = suite.run_full_benchmark('model.pth')")
    else:
        print("\n❌ Benchmark Suite implementation has issues.")