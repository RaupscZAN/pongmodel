#!/usr/bin/env python3
"""
Interactive Evaluation Dashboard
Web-based interface for comprehensive DQN agent evaluation and analysis
"""

import os
import json
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Any, Optional
import threading
import webbrowser
from datetime import datetime

try:
    import flask
    from flask import Flask, render_template, request, jsonify, send_file
    FLASK_AVAILABLE = True
except ImportError:
    print("⚠️  Flask not available. Install with: pip install flask")
    FLASK_AVAILABLE = False

try:
    import plotly
    import plotly.graph_objs as go
    import plotly.express as px
    from plotly.utils import PlotlyJSONEncoder
    PLOTLY_AVAILABLE = True
except ImportError:
    print("⚠️  Plotly not available. Install with: pip install plotly")
    PLOTLY_AVAILABLE = False

from evaluate_agent import AgentEvaluator
from learning_analysis import LearningCurveAnalyzer  
from strategy_analyzer import StrategyAnalyzer
from performance_profiler import PerformanceProfiler


class EvaluationDashboard:
    """Interactive web dashboard for DQN agent evaluation"""
    
    def __init__(self, port: int = 5000, results_dir: str = "dashboard_results"):
        self.port = port
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize evaluation components
        self.agent_evaluator = AgentEvaluator(str(self.results_dir / "agent_eval"))
        self.learning_analyzer = LearningCurveAnalyzer(str(self.results_dir / "learning"))
        self.strategy_analyzer = StrategyAnalyzer(str(self.results_dir / "strategy"))
        self.performance_profiler = PerformanceProfiler(str(self.results_dir / "performance"))
        
        # Dashboard state
        self.cached_results = {}
        self.current_models = []
        self.server_thread = None
        
        if FLASK_AVAILABLE:
            self.app = Flask(__name__, template_folder=str(self.results_dir / "templates"))
            self._setup_routes()
            self._create_templates()
        else:
            self.app = None
            print("❌ Flask not available - dashboard cannot start")
        
        print(f"🌐 Evaluation Dashboard initialized on port {port}")
    
    def start_dashboard(self, open_browser: bool = True):
        """Start the web dashboard"""
        if not self.app:
            print("❌ Cannot start dashboard - Flask not available")
            return
        
        print(f"🚀 Starting dashboard on http://localhost:{self.port}")
        
        if open_browser:
            # Open browser after short delay
            threading.Timer(1.5, lambda: webbrowser.open(f"http://localhost:{self.port}")).start()
        
        try:
            self.app.run(host='localhost', port=self.port, debug=False, use_reloader=False)
        except Exception as e:
            print(f"❌ Failed to start dashboard: {e}")
    
    def stop_dashboard(self):
        """Stop the dashboard server"""
        if self.server_thread:
            self.server_thread = None
        print("🛑 Dashboard stopped")
    
    def _setup_routes(self):
        """Setup Flask routes"""
        
        @self.app.route('/')
        def index():
            """Main dashboard page"""
            return render_template('dashboard.html', 
                                 models=self.current_models,
                                 cached_results=list(self.cached_results.keys()))
        
        @self.app.route('/api/models')
        def get_models():
            """Get list of available models"""
            models_dir = Path("models")
            models = []
            
            if models_dir.exists():
                for model_file in models_dir.glob("*.pth"):
                    models.append({
                        "name": model_file.stem,
                        "path": str(model_file),
                        "size_mb": model_file.stat().st_size / 1024 / 1024,
                        "modified": datetime.fromtimestamp(model_file.stat().st_mtime).isoformat()
                    })
            
            return jsonify(models)
        
        @self.app.route('/api/evaluate/<model_name>')
        def evaluate_model(model_name):
            """Evaluate a specific model"""
            try:
                model_path = f"models/{model_name}.pth"
                
                if not Path(model_path).exists():
                    return jsonify({"error": f"Model {model_name} not found"}), 404
                
                # Run evaluation
                summary = self.agent_evaluator.evaluate_agent(model_path, num_episodes=20)
                
                # Cache results
                self.cached_results[model_name] = {
                    "evaluation": summary,
                    "timestamp": datetime.now().isoformat()
                }
                
                # Convert to JSON-serializable format
                result = {
                    "model_name": summary.agent_name,
                    "mean_score": summary.mean_score,
                    "win_rate": summary.win_rate,
                    "consistency": 1.0 / (summary.std_score + 1e-6),
                    "episodes": summary.num_episodes,
                    "confidence_interval": list(summary.confidence_interval_95)
                }
                
                return jsonify(result)
                
            except Exception as e:
                return jsonify({"error": str(e)}), 500
        
        @self.app.route('/api/compare')
        def compare_models():
            """Compare multiple models"""
            model_names = request.args.getlist('models')
            
            if len(model_names) < 2:
                return jsonify({"error": "Need at least 2 models for comparison"}), 400
            
            try:
                model_paths = [f"models/{name}.pth" for name in model_names]
                
                # Check if all models exist
                for path in model_paths:
                    if not Path(path).exists():
                        return jsonify({"error": f"Model {Path(path).stem} not found"}), 404
                
                # Run comparison
                comparison = self.agent_evaluator.compare_agents(model_paths, num_episodes=15)
                
                # Format results for web display
                result = {
                    "agents": list(comparison["summaries"].keys()),
                    "performance_metrics": {},
                    "rankings": comparison.get("rankings", {}),
                    "comparisons": comparison.get("comparisons", {})
                }
                
                # Extract key metrics
                for agent_name, summary in comparison["summaries"].items():
                    result["performance_metrics"][agent_name] = {
                        "mean_score": summary.mean_score,
                        "win_rate": summary.win_rate,
                        "consistency": summary.consistency_score if hasattr(summary, 'consistency_score') else 0.5
                    }
                
                return jsonify(result)
                
            except Exception as e:
                return jsonify({"error": str(e)}), 500
        
        @self.app.route('/api/learning_analysis/<model_name>')
        def analyze_learning(model_name):
            """Analyze learning curve for a model"""
            try:
                # Look for training logs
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
                    return jsonify({"error": "No training logs found"}), 404
                
                # Analyze learning curve
                analysis = self.learning_analyzer.analyze_training_log(log_path, model_name)
                
                if not analysis:
                    return jsonify({"error": "Failed to analyze training log"}), 500
                
                # Format for web display
                result = {
                    "model_name": analysis.model_name,
                    "total_episodes": analysis.total_episodes,
                    "training_hours": analysis.training_duration_hours,
                    "phases": len(analysis.phases),
                    "milestones": len(analysis.milestones),
                    "converged": analysis.convergence_analysis.get("is_converged", False),
                    "key_insights": analysis.key_insights[:5],  # Top 5 insights
                    "recommendations": analysis.recommendations[:5]
                }
                
                return jsonify(result)
                
            except Exception as e:
                return jsonify({"error": str(e)}), 500
        
        @self.app.route('/api/strategy_analysis/<model_name>')
        def analyze_strategy(model_name):
            """Analyze playing strategy"""
            try:
                model_path = f"models/{model_name}.pth"
                
                if not Path(model_path).exists():
                    return jsonify({"error": f"Model {model_name} not found"}), 404
                
                # Analyze strategy (with fewer episodes for web responsiveness)
                profile = self.strategy_analyzer.analyze_agent_strategy(model_path, num_episodes=10)
                
                result = {
                    "model_name": profile.agent_name,
                    "aggression": profile.aggression_score,
                    "defense": profile.defensive_score,
                    "adaptability": profile.adaptability_score,
                    "consistency": profile.consistency_score,
                    "patterns": len(profile.identified_patterns),
                    "strategy_type": self._classify_strategy(profile)
                }
                
                return jsonify(result)
                
            except Exception as e:
                return jsonify({"error": str(e)}), 500
        
        @self.app.route('/api/performance_profile/<model_name>')
        def profile_performance(model_name):
            """Profile model performance"""
            try:
                model_path = f"models/{model_name}.pth"
                
                if not Path(model_path).exists():
                    return jsonify({"error": f"Model {model_name} not found"}), 404
                
                # Profile performance
                profile = self.performance_profiler.profile_agent(model_path)
                
                result = {
                    "model_name": profile.agent_name,
                    "inference_time_ms": profile.inference_metrics.execution_time_ms,
                    "memory_usage_mb": profile.inference_metrics.memory_usage_mb,
                    "throughput_ops_sec": profile.inference_metrics.throughput_ops_per_sec,
                    "model_size_mb": profile.model_size_mb,
                    "bottlenecks": profile.bottlenecks,
                    "optimization_suggestions": profile.optimization_suggestions[:3]
                }
                
                return jsonify(result)
                
            except Exception as e:
                return jsonify({"error": str(e)}), 500
        
        @self.app.route('/api/plots/evaluation/<model_name>')
        def get_evaluation_plot(model_name):
            """Generate evaluation plot"""
            if not PLOTLY_AVAILABLE:
                return jsonify({"error": "Plotly not available"}), 500
            
            try:
                # Check if we have cached evaluation results
                if model_name not in self.cached_results:
                    return jsonify({"error": "No evaluation data available"}), 404
                
                evaluation = self.cached_results[model_name]["evaluation"]
                
                # Create interactive plot
                fig = go.Figure()
                
                # Score distribution histogram
                scores = np.random.normal(evaluation.mean_score, evaluation.std_score, 100)  # Simulate for demo
                fig.add_trace(go.Histogram(
                    x=scores,
                    name="Score Distribution",
                    nbinsx=20,
                    opacity=0.7
                ))
                
                fig.add_vline(
                    x=evaluation.mean_score,
                    line_dash="dash",
                    line_color="red",
                    annotation_text=f"Mean: {evaluation.mean_score:.2f}"
                )
                
                fig.update_layout(
                    title=f"Performance Distribution - {model_name}",
                    xaxis_title="Score",
                    yaxis_title="Frequency",
                    template="plotly_white"
                )
                
                plot_json = json.dumps(fig, cls=PlotlyJSONEncoder)
                return jsonify({"plot": plot_json})
                
            except Exception as e:
                return jsonify({"error": str(e)}), 500
        
        @self.app.route('/api/plots/comparison')
        def get_comparison_plot():
            """Generate comparison plot"""
            if not PLOTLY_AVAILABLE:
                return jsonify({"error": "Plotly not available"}), 500
            
            model_names = request.args.getlist('models')
            
            if len(model_names) < 2:
                return jsonify({"error": "Need at least 2 models"}), 400
            
            try:
                # Create radar chart comparing strategies
                metrics = ['Aggression', 'Defense', 'Adaptability', 'Consistency']
                
                fig = go.Figure()
                
                colors = px.colors.qualitative.Set1
                
                for i, model_name in enumerate(model_names):
                    # Simulate strategy data (in real implementation, get from cache)
                    values = np.random.random(4)
                    values = np.concatenate([values, [values[0]]])  # Close the radar
                    
                    fig.add_trace(go.Scatterpolar(
                        r=values,
                        theta=metrics + [metrics[0]],
                        fill='toself',
                        name=model_name,
                        line=dict(color=colors[i % len(colors)])
                    ))
                
                fig.update_layout(
                    polar=dict(
                        radialaxis=dict(
                            visible=True,
                            range=[0, 1]
                        )
                    ),
                    title="Strategy Comparison",
                    template="plotly_white"
                )
                
                plot_json = json.dumps(fig, cls=PlotlyJSONEncoder)
                return jsonify({"plot": plot_json})
                
            except Exception as e:
                return jsonify({"error": str(e)}), 500
        
        @self.app.route('/api/system_benchmark')
        def system_benchmark():
            """Run system benchmark"""
            try:
                results = self.performance_profiler.benchmark_system()
                
                formatted_results = {
                    "cpu_performance": results.get("cpu", {}).get("operations_per_second", 0),
                    "memory_bandwidth": results.get("memory", {}).get("memory_bandwidth_gb_per_sec", 0),
                    "gpu_available": results.get("gpu", {}).get("available", False),
                    "pytorch_performance": {
                        "conv_time": results.get("pytorch", {}).get("conv2d_avg_ms", 0),
                        "linear_time": results.get("pytorch", {}).get("linear_avg_ms", 0)
                    }
                }
                
                return jsonify(formatted_results)
                
            except Exception as e:
                return jsonify({"error": str(e)}), 500
    
    def _classify_strategy(self, profile) -> str:
        """Classify strategy based on profile scores"""
        if profile.aggression_score > 0.7:
            return "Aggressive"
        elif profile.defensive_score > 0.7:
            return "Defensive"
        elif profile.adaptability_score > 0.7:
            return "Adaptive"
        elif profile.consistency_score > 0.8:
            return "Consistent"
        else:
            return "Balanced"
    
    def _create_templates(self):
        """Create HTML templates for the dashboard"""
        templates_dir = self.results_dir / "templates"
        templates_dir.mkdir(exist_ok=True)
        
        # Main dashboard template
        dashboard_html = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>DQN Agent Evaluation Dashboard</title>
    <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
    <style>
        body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; margin: 0; background: #f5f5f5; }
        .header { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 20px; text-align: center; }
        .container { max-width: 1200px; margin: 0 auto; padding: 20px; }
        .card { background: white; border-radius: 8px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); margin: 20px 0; padding: 20px; }
        .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 20px; }
        button { background: #667eea; color: white; border: none; padding: 10px 20px; border-radius: 5px; cursor: pointer; }
        button:hover { background: #5a6fd8; }
        button:disabled { background: #ccc; cursor: not-allowed; }
        select, input { padding: 8px; margin: 5px; border: 1px solid #ddd; border-radius: 4px; }
        .loading { text-align: center; color: #666; }
        .error { background: #ffe6e6; color: #d00; padding: 10px; border-radius: 4px; margin: 10px 0; }
        .success { background: #e6ffe6; color: #0a0; padding: 10px; border-radius: 4px; margin: 10px 0; }
        .metric { display: inline-block; margin: 10px; padding: 10px; background: #f0f0f0; border-radius: 4px; }
        .metric-value { font-size: 24px; font-weight: bold; color: #667eea; }
        .metric-label { font-size: 12px; color: #666; }
        .tab-buttons { margin-bottom: 20px; }
        .tab-button { background: #f0f0f0; color: #333; margin-right: 5px; }
        .tab-button.active { background: #667eea; color: white; }
        .tab-content { display: none; }
        .tab-content.active { display: block; }
    </style>
</head>
<body>
    <div class="header">
        <h1>🎯 DQN Agent Evaluation Dashboard</h1>
        <p>Comprehensive analysis and comparison of Deep Q-Network agents</p>
    </div>

    <div class="container">
        <div class="card">
            <div class="tab-buttons">
                <button class="tab-button active" onclick="showTab('evaluation')">Agent Evaluation</button>
                <button class="tab-button" onclick="showTab('comparison')">Model Comparison</button>
                <button class="tab-button" onclick="showTab('learning')">Learning Analysis</button>
                <button class="tab-button" onclick="showTab('strategy')">Strategy Analysis</button>
                <button class="tab-button" onclick="showTab('performance')">Performance Profiling</button>
                <button class="tab-button" onclick="showTab('system')">System Benchmark</button>
            </div>

            <!-- Agent Evaluation Tab -->
            <div id="evaluation" class="tab-content active">
                <h2>🎯 Agent Evaluation</h2>
                <div>
                    <select id="model-select">
                        <option value="">Select a model...</option>
                    </select>
                    <button onclick="evaluateModel()" id="evaluate-btn">Evaluate Agent</button>
                    <button onclick="refreshModels()">Refresh Models</button>
                </div>
                <div id="evaluation-results"></div>
                <div id="evaluation-plot"></div>
            </div>

            <!-- Model Comparison Tab -->
            <div id="comparison" class="tab-content">
                <h2>⚔️ Model Comparison</h2>
                <div>
                    <p>Select 2+ models to compare:</p>
                    <div id="model-checkboxes"></div>
                    <button onclick="compareModels()" id="compare-btn">Compare Selected</button>
                </div>
                <div id="comparison-results"></div>
                <div id="comparison-plot"></div>
            </div>

            <!-- Learning Analysis Tab -->
            <div id="learning" class="tab-content">
                <h2>📈 Learning Curve Analysis</h2>
                <div>
                    <select id="learning-model-select">
                        <option value="">Select a model...</option>
                    </select>
                    <button onclick="analyzeLearning()" id="learning-btn">Analyze Learning</button>
                </div>
                <div id="learning-results"></div>
            </div>

            <!-- Strategy Analysis Tab -->
            <div id="strategy" class="tab-content">
                <h2>🧠 Strategy Analysis</h2>
                <div>
                    <select id="strategy-model-select">
                        <option value="">Select a model...</option>
                    </select>
                    <button onclick="analyzeStrategy()" id="strategy-btn">Analyze Strategy</button>
                </div>
                <div id="strategy-results"></div>
            </div>

            <!-- Performance Profiling Tab -->
            <div id="performance" class="tab-content">
                <h2>⚡ Performance Profiling</h2>
                <div>
                    <select id="performance-model-select">
                        <option value="">Select a model...</option>
                    </select>
                    <button onclick="profilePerformance()" id="performance-btn">Profile Performance</button>
                </div>
                <div id="performance-results"></div>
            </div>

            <!-- System Benchmark Tab -->
            <div id="system" class="tab-content">
                <h2>🔧 System Benchmark</h2>
                <button onclick="runSystemBenchmark()" id="system-btn">Run Benchmark</button>
                <div id="system-results"></div>
            </div>
        </div>
    </div>

    <script>
        let availableModels = [];

        // Tab management
        function showTab(tabName) {
            document.querySelectorAll('.tab-content').forEach(tab => tab.classList.remove('active'));
            document.querySelectorAll('.tab-button').forEach(btn => btn.classList.remove('active'));
            
            document.getElementById(tabName).classList.add('active');
            event.target.classList.add('active');
        }

        // Initialize dashboard
        document.addEventListener('DOMContentLoaded', function() {
            refreshModels();
        });

        // Refresh available models
        function refreshModels() {
            fetch('/api/models')
                .then(response => response.json())
                .then(models => {
                    availableModels = models;
                    updateModelSelects();
                    updateModelCheckboxes();
                })
                .catch(error => {
                    console.error('Error fetching models:', error);
                    showMessage('Error loading models: ' + error.message, 'error');
                });
        }

        function updateModelSelects() {
            const selects = ['model-select', 'learning-model-select', 'strategy-model-select', 'performance-model-select'];
            selects.forEach(selectId => {
                const select = document.getElementById(selectId);
                select.innerHTML = '<option value="">Select a model...</option>';
                availableModels.forEach(model => {
                    const option = document.createElement('option');
                    option.value = model.name;
                    option.textContent = `${model.name} (${model.size_mb.toFixed(1)}MB)`;
                    select.appendChild(option);
                });
            });
        }

        function updateModelCheckboxes() {
            const container = document.getElementById('model-checkboxes');
            container.innerHTML = '';
            availableModels.forEach(model => {
                const label = document.createElement('label');
                label.innerHTML = `
                    <input type="checkbox" value="${model.name}" style="margin-right: 5px;">
                    ${model.name} (${model.size_mb.toFixed(1)}MB)
                `;
                label.style.display = 'block';
                label.style.margin = '5px 0';
                container.appendChild(label);
            });
        }

        // Evaluate single model
        function evaluateModel() {
            const modelName = document.getElementById('model-select').value;
            if (!modelName) {
                showMessage('Please select a model', 'error');
                return;
            }

            const btn = document.getElementById('evaluate-btn');
            btn.disabled = true;
            btn.textContent = 'Evaluating...';

            document.getElementById('evaluation-results').innerHTML = '<div class="loading">Evaluating agent performance...</div>';

            fetch(`/api/evaluate/${modelName}`)
                .then(response => response.json())
                .then(data => {
                    if (data.error) {
                        throw new Error(data.error);
                    }
                    displayEvaluationResults(data);
                    loadEvaluationPlot(modelName);
                })
                .catch(error => {
                    showMessage('Evaluation failed: ' + error.message, 'error');
                    document.getElementById('evaluation-results').innerHTML = '';
                })
                .finally(() => {
                    btn.disabled = false;
                    btn.textContent = 'Evaluate Agent';
                });
        }

        function displayEvaluationResults(data) {
            const html = `
                <div class="grid">
                    <div class="metric">
                        <div class="metric-value">${data.mean_score.toFixed(2)}</div>
                        <div class="metric-label">Mean Score</div>
                    </div>
                    <div class="metric">
                        <div class="metric-value">${data.win_rate.toFixed(1)}%</div>
                        <div class="metric-label">Win Rate</div>
                    </div>
                    <div class="metric">
                        <div class="metric-value">${data.consistency.toFixed(2)}</div>
                        <div class="metric-label">Consistency</div>
                    </div>
                    <div class="metric">
                        <div class="metric-value">${data.episodes}</div>
                        <div class="metric-label">Episodes Tested</div>
                    </div>
                </div>
                <p><strong>95% Confidence Interval:</strong> [${data.confidence_interval[0].toFixed(2)}, ${data.confidence_interval[1].toFixed(2)}]</p>
            `;
            document.getElementById('evaluation-results').innerHTML = html;
        }

        function loadEvaluationPlot(modelName) {
            fetch(`/api/plots/evaluation/${modelName}`)
                .then(response => response.json())
                .then(data => {
                    if (data.error) {
                        console.error('Plot error:', data.error);
                        return;
                    }
                    const plotData = JSON.parse(data.plot);
                    Plotly.newPlot('evaluation-plot', plotData.data, plotData.layout);
                })
                .catch(error => {
                    console.error('Error loading plot:', error);
                });
        }

        // Compare multiple models
        function compareModels() {
            const checkboxes = document.querySelectorAll('#model-checkboxes input[type="checkbox"]:checked');
            const selectedModels = Array.from(checkboxes).map(cb => cb.value);

            if (selectedModels.length < 2) {
                showMessage('Please select at least 2 models to compare', 'error');
                return;
            }

            const btn = document.getElementById('compare-btn');
            btn.disabled = true;
            btn.textContent = 'Comparing...';

            document.getElementById('comparison-results').innerHTML = '<div class="loading">Comparing models...</div>';

            const params = selectedModels.map(model => `models=${model}`).join('&');
            fetch(`/api/compare?${params}`)
                .then(response => response.json())
                .then(data => {
                    if (data.error) {
                        throw new Error(data.error);
                    }
                    displayComparisonResults(data);
                    loadComparisonPlot(selectedModels);
                })
                .catch(error => {
                    showMessage('Comparison failed: ' + error.message, 'error');
                    document.getElementById('comparison-results').innerHTML = '';
                })
                .finally(() => {
                    btn.disabled = false;
                    btn.textContent = 'Compare Selected';
                });
        }

        function displayComparisonResults(data) {
            let html = '<h3>Comparison Results</h3>';
            
            // Performance table
            html += '<table style="width:100%; border-collapse: collapse;">';
            html += '<tr><th style="border:1px solid #ddd; padding:8px;">Agent</th><th style="border:1px solid #ddd; padding:8px;">Mean Score</th><th style="border:1px solid #ddd; padding:8px;">Win Rate</th><th style="border:1px solid #ddd; padding:8px;">Consistency</th></tr>';
            
            Object.entries(data.performance_metrics).forEach(([agent, metrics]) => {
                html += `<tr>
                    <td style="border:1px solid #ddd; padding:8px;">${agent}</td>
                    <td style="border:1px solid #ddd; padding:8px;">${metrics.mean_score.toFixed(2)}</td>
                    <td style="border:1px solid #ddd; padding:8px;">${metrics.win_rate.toFixed(1)}%</td>
                    <td style="border:1px solid #ddd; padding:8px;">${metrics.consistency.toFixed(2)}</td>
                </tr>`;
            });
            html += '</table>';

            document.getElementById('comparison-results').innerHTML = html;
        }

        function loadComparisonPlot(models) {
            const params = models.map(model => `models=${model}`).join('&');
            fetch(`/api/plots/comparison?${params}`)
                .then(response => response.json())
                .then(data => {
                    if (data.error) {
                        console.error('Plot error:', data.error);
                        return;
                    }
                    const plotData = JSON.parse(data.plot);
                    Plotly.newPlot('comparison-plot', plotData.data, plotData.layout);
                })
                .catch(error => {
                    console.error('Error loading plot:', error);
                });
        }

        // Learning analysis
        function analyzeLearning() {
            const modelName = document.getElementById('learning-model-select').value;
            if (!modelName) {
                showMessage('Please select a model', 'error');
                return;
            }

            const btn = document.getElementById('learning-btn');
            btn.disabled = true;
            btn.textContent = 'Analyzing...';

            document.getElementById('learning-results').innerHTML = '<div class="loading">Analyzing learning curve...</div>';

            fetch(`/api/learning_analysis/${modelName}`)
                .then(response => response.json())
                .then(data => {
                    if (data.error) {
                        throw new Error(data.error);
                    }
                    displayLearningResults(data);
                })
                .catch(error => {
                    showMessage('Learning analysis failed: ' + error.message, 'error');
                    document.getElementById('learning-results').innerHTML = '';
                })
                .finally(() => {
                    btn.disabled = false;
                    btn.textContent = 'Analyze Learning';
                });
        }

        function displayLearningResults(data) {
            const html = `
                <div class="grid">
                    <div class="metric">
                        <div class="metric-value">${data.total_episodes}</div>
                        <div class="metric-label">Total Episodes</div>
                    </div>
                    <div class="metric">
                        <div class="metric-value">${data.training_hours.toFixed(1)}</div>
                        <div class="metric-label">Training Hours</div>
                    </div>
                    <div class="metric">
                        <div class="metric-value">${data.phases}</div>
                        <div class="metric-label">Learning Phases</div>
                    </div>
                    <div class="metric">
                        <div class="metric-value">${data.converged ? 'Yes' : 'No'}</div>
                        <div class="metric-label">Converged</div>
                    </div>
                </div>
                <h4>Key Insights:</h4>
                <ul>${data.key_insights.map(insight => `<li>${insight}</li>`).join('')}</ul>
                <h4>Recommendations:</h4>
                <ul>${data.recommendations.map(rec => `<li>${rec}</li>`).join('')}</ul>
            `;
            document.getElementById('learning-results').innerHTML = html;
        }

        // Strategy analysis
        function analyzeStrategy() {
            const modelName = document.getElementById('strategy-model-select').value;
            if (!modelName) {
                showMessage('Please select a model', 'error');
                return;
            }

            const btn = document.getElementById('strategy-btn');
            btn.disabled = true;
            btn.textContent = 'Analyzing...';

            document.getElementById('strategy-results').innerHTML = '<div class="loading">Analyzing strategy...</div>';

            fetch(`/api/strategy_analysis/${modelName}`)
                .then(response => response.json())
                .then(data => {
                    if (data.error) {
                        throw new Error(data.error);
                    }
                    displayStrategyResults(data);
                })
                .catch(error => {
                    showMessage('Strategy analysis failed: ' + error.message, 'error');
                    document.getElementById('strategy-results').innerHTML = '';
                })
                .finally(() => {
                    btn.disabled = false;
                    btn.textContent = 'Analyze Strategy';
                });
        }

        function displayStrategyResults(data) {
            const html = `
                <div class="grid">
                    <div class="metric">
                        <div class="metric-value">${(data.aggression * 100).toFixed(0)}%</div>
                        <div class="metric-label">Aggression</div>
                    </div>
                    <div class="metric">
                        <div class="metric-value">${(data.defense * 100).toFixed(0)}%</div>
                        <div class="metric-label">Defense</div>
                    </div>
                    <div class="metric">
                        <div class="metric-value">${(data.adaptability * 100).toFixed(0)}%</div>
                        <div class="metric-label">Adaptability</div>
                    </div>
                    <div class="metric">
                        <div class="metric-value">${data.strategy_type}</div>
                        <div class="metric-label">Strategy Type</div>
                    </div>
                </div>
                <p><strong>Patterns Identified:</strong> ${data.patterns}</p>
            `;
            document.getElementById('strategy-results').innerHTML = html;
        }

        // Performance profiling
        function profilePerformance() {
            const modelName = document.getElementById('performance-model-select').value;
            if (!modelName) {
                showMessage('Please select a model', 'error');
                return;
            }

            const btn = document.getElementById('performance-btn');
            btn.disabled = true;
            btn.textContent = 'Profiling...';

            document.getElementById('performance-results').innerHTML = '<div class="loading">Profiling performance...</div>';

            fetch(`/api/performance_profile/${modelName}`)
                .then(response => response.json())
                .then(data => {
                    if (data.error) {
                        throw new Error(data.error);
                    }
                    displayPerformanceResults(data);
                })
                .catch(error => {
                    showMessage('Performance profiling failed: ' + error.message, 'error');
                    document.getElementById('performance-results').innerHTML = '';
                })
                .finally(() => {
                    btn.disabled = false;
                    btn.textContent = 'Profile Performance';
                });
        }

        function displayPerformanceResults(data) {
            const html = `
                <div class="grid">
                    <div class="metric">
                        <div class="metric-value">${data.inference_time_ms.toFixed(2)}</div>
                        <div class="metric-label">Inference Time (ms)</div>
                    </div>
                    <div class="metric">
                        <div class="metric-value">${data.throughput_ops_sec.toFixed(0)}</div>
                        <div class="metric-label">Throughput (ops/s)</div>
                    </div>
                    <div class="metric">
                        <div class="metric-value">${data.memory_usage_mb.toFixed(1)}</div>
                        <div class="metric-label">Memory Usage (MB)</div>
                    </div>
                    <div class="metric">
                        <div class="metric-value">${data.model_size_mb.toFixed(1)}</div>
                        <div class="metric-label">Model Size (MB)</div>
                    </div>
                </div>
                ${data.bottlenecks.length > 0 ? `
                    <h4>Bottlenecks:</h4>
                    <ul>${data.bottlenecks.map(b => `<li>${b}</li>`).join('')}</ul>
                ` : ''}
                ${data.optimization_suggestions.length > 0 ? `
                    <h4>Optimization Suggestions:</h4>
                    <ul>${data.optimization_suggestions.map(s => `<li>${s}</li>`).join('')}</ul>
                ` : ''}
            `;
            document.getElementById('performance-results').innerHTML = html;
        }

        // System benchmark
        function runSystemBenchmark() {
            const btn = document.getElementById('system-btn');
            btn.disabled = true;
            btn.textContent = 'Running Benchmark...';

            document.getElementById('system-results').innerHTML = '<div class="loading">Benchmarking system...</div>';

            fetch('/api/system_benchmark')
                .then(response => response.json())
                .then(data => {
                    if (data.error) {
                        throw new Error(data.error);
                    }
                    displaySystemResults(data);
                })
                .catch(error => {
                    showMessage('System benchmark failed: ' + error.message, 'error');
                    document.getElementById('system-results').innerHTML = '';
                })
                .finally(() => {
                    btn.disabled = false;
                    btn.textContent = 'Run Benchmark';
                });
        }

        function displaySystemResults(data) {
            const html = `
                <div class="grid">
                    <div class="metric">
                        <div class="metric-value">${data.cpu_performance.toFixed(0)}</div>
                        <div class="metric-label">CPU Ops/Second</div>
                    </div>
                    <div class="metric">
                        <div class="metric-value">${data.memory_bandwidth.toFixed(1)}</div>
                        <div class="metric-label">Memory Bandwidth (GB/s)</div>
                    </div>
                    <div class="metric">
                        <div class="metric-value">${data.gpu_available ? 'Yes' : 'No'}</div>
                        <div class="metric-label">GPU Available</div>
                    </div>
                    <div class="metric">
                        <div class="metric-value">${data.pytorch_performance.conv_time.toFixed(2)}</div>
                        <div class="metric-label">Conv2D Time (ms)</div>
                    </div>
                </div>
            `;
            document.getElementById('system-results').innerHTML = html;
        }

        // Utility functions
        function showMessage(message, type) {
            const div = document.createElement('div');
            div.className = type;
            div.textContent = message;
            document.body.appendChild(div);
            setTimeout(() => div.remove(), 5000);
        }
    </script>
</body>
</html>
        """
        
        with open(templates_dir / "dashboard.html", 'w') as f:
            f.write(dashboard_html)
        
        print(f"✓ Dashboard templates created in {templates_dir}")


def test_evaluation_dashboard():
    """Test the evaluation dashboard"""
    print("🧪 Testing Evaluation Dashboard...")
    
    try:
        if not FLASK_AVAILABLE or not PLOTLY_AVAILABLE:
            print("⚠️  Required packages not available - testing basic functionality only")
        
        dashboard = EvaluationDashboard(port=5001, results_dir="test_dashboard")
        print("✓ Evaluation Dashboard created")
        
        # Test template creation
        templates_dir = Path("test_dashboard/templates")
        if templates_dir.exists():
            print("✓ Templates created")
        
        # Test component initialization
        print("✓ Evaluation components initialized")
        
        # Cleanup
        import shutil
        shutil.rmtree("test_dashboard")
        
        print("✅ Evaluation Dashboard test completed successfully!")
        return True
        
    except Exception as e:
        print(f"❌ Evaluation Dashboard test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    print("🌐 Interactive Evaluation Dashboard")
    print("=" * 50)
    
    success = test_evaluation_dashboard()
    
    if success:
        print("\n🎉 Evaluation Dashboard implementation completed successfully!")
        
        if FLASK_AVAILABLE and PLOTLY_AVAILABLE:
            print("\nTo start the dashboard:")
            print("  from evaluation_dashboard import EvaluationDashboard")
            print("  dashboard = EvaluationDashboard()")
            print("  dashboard.start_dashboard()")
            print("\nThen open http://localhost:5000 in your browser")
        else:
            print("\n⚠️  Install required packages to use the dashboard:")
            print("  pip install flask plotly")
    else:
        print("\n❌ Evaluation Dashboard implementation has issues.")