"""
Random Search Baseline: Simple random search for comparison
"""
import numpy as np
import time
import pandas as pd
from src.reinforcement_learning.surrogate_model import SurrogateModel

class RandomSearchOptimizer:
    def __init__(self, env, n_samples=10000):
        self.env = env
        self.n_samples = n_samples
        self.surrogate = SurrogateModel()
        
        # Results storage
        self.results = {
            'parameters': [],
            'rewards': [],
            'yields': [],
            'gaps': [],
            'timestamps': []
        }
    
    def optimize(self):
        """Perform random search optimization"""
        print(f"Starting Random Search with {self.n_samples} samples...")
        start_time = time.time()
        
        best_reward = -np.inf
        best_parameters = None
        best_yield = 0
        best_gap = 0
        
        for i in range(self.n_samples):
            # Sample random parameters
            params = np.random.uniform(0, 1, size=6)
            
            # Calculate reward using surrogate
            yield_prob = self.surrogate.predict_yield(params)
            gap_pred = self.surrogate.predict_gap(params)
            
            # Simplified reward calculation (same as environment)
            reward = yield_prob * 0.7 + min(gap_pred / 0.2, 1.0) * 0.2
            
            # Uniformity contribution
            uniformity = 1.0 / (1.0 + np.var(params))
            reward += uniformity * 0.1
            
            # Store results
            self.results['parameters'].append(params.copy())
            self.results['rewards'].append(reward)
            self.results['yields'].append(yield_prob)
            self.results['gaps'].append(gap_pred)
            self.results['timestamps'].append(time.time() - start_time)
            
            # Update best
            if reward > best_reward:
                best_reward = reward
                best_parameters = params.copy()
                best_yield = yield_prob
                best_gap = gap_pred
            
            # Progress report
            if (i + 1) % 1000 == 0:
                print(f"  Sample {i + 1}/{self.n_samples}: "
                      f"Best reward={best_reward:.3f}, "
                      f"Best yield={best_yield:.3f}")
        
        total_time = time.time() - start_time
        print(f"Random Search completed in {total_time:.2f} seconds")
        print(f"Best reward: {best_reward:.3f}")
        print(f"Best yield: {best_yield:.3f}")
        print(f"Best gap: {best_gap:.5f} meV")
        
        # Convert to DataFrame for easier analysis
        results_df = pd.DataFrame({
            'reward': self.results['rewards'],
            'yield': self.results['yields'],
            'gap': self.results['gaps'],
            'time': self.results['timestamps']
        })
        
        # Add parameter columns
        for i in range(6):
            results_df[f'param_{i}'] = [p[i] for p in self.results['parameters']]
        
        return {
            'best_parameters': best_parameters,
            'best_reward': best_reward,
            'best_yield': best_yield,
            'best_gap': best_gap,
            'total_time': total_time,
            'results_df': results_df
        }
    
    def save_results(self, output_dir="outputs/phase5_optimization_results/baseline_comparisons/"):
        """Save optimization results"""
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        # Save summary
        summary = {
            'method': 'random_search',
            'n_samples': self.n_samples,
            'best_reward': max(self.results['rewards']) if self.results['rewards'] else 0,
            'best_yield': max(self.results['yields']) if self.results['yields'] else 0,
            'execution_time': self.results['timestamps'][-1] if self.results['timestamps'] else 0
        }
        
        import json
        with open(f"{output_dir}/random_search_summary.json", 'w') as f:
            json.dump(summary, f, indent=2)
        
        # Save full results
        results_df = pd.DataFrame(self.results)
        results_df.to_csv(f"{output_dir}/random_search_results.csv", index=False)
        
        print(f"Results saved to {output_dir}")
