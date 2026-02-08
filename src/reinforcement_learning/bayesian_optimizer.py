"""
Bayesian Optimization Baseline: Gaussian Process with Expected Improvement
"""
import numpy as np
import time
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C
from scipy.stats import norm

class BayesianOptimizer:
    def __init__(self, env, n_iterations=1000, n_initial=20):
        self.env = env
        self.n_iterations = n_iterations
        self.n_initial = n_initial
        self.surrogate = SurrogateModel()
        
        # GP model
        kernel = C(1.0, (1e-3, 1e3)) * RBF(1.0, (1e-2, 1e2))
        self.gp = GaussianProcessRegressor(
            kernel=kernel,
            n_restarts_optimizer=10,
            alpha=1e-6
        )
        
        # Results storage
        self.X = []  # Parameters
        self.y = []  # Rewards
        self.results = {
            'parameters': [],
            'rewards': [],
            'yields': [],
            'gaps': [],
            'acquisition_values': [],
            'timestamps': []
        }
    
    def _expected_improvement(self, X, xi=0.01):
        """Expected Improvement acquisition function"""
        X = np.array(X).reshape(-1, 6)
        
        # GP prediction
        mu, sigma = self.gp.predict(X, return_std=True)
        
        # Current best
        if len(self.y) > 0:
            y_best = np.max(self.y)
        else:
            y_best = 0
        
        # Calculate EI
        with np.errstate(divide='warn'):
            imp = mu - y_best - xi
            Z = imp / sigma
            ei = imp * norm.cdf(Z) + sigma * norm.pdf(Z)
            ei[sigma == 0.0] = 0.0
        
        return ei
    
    def _sample_next_point(self, n_candidates=1000):
        """Sample next point using Expected Improvement"""
        # Generate random candidates
        candidates = np.random.uniform(0, 1, size=(n_candidates, 6))
        
        # Calculate EI for all candidates
        ei = self._expected_improvement(candidates)
        
        # Select candidate with highest EI
        next_point = candidates[np.argmax(ei)]
        
        return next_point, np.max(ei)
    
    def optimize(self):
        """Perform Bayesian optimization"""
        print(f"Starting Bayesian Optimization with {self.n_iterations} iterations...")
        start_time = time.time()
        
        # Initial random sampling
        print("  Phase 1: Initial random sampling...")
        for i in range(self.n_initial):
            params = np.random.uniform(0, 1, size=6)
            yield_prob = self.surrogate.predict_yield(params)
            gap_pred = self.surrogate.predict_gap(params)
            
            # Calculate reward
            reward = yield_prob * 0.7 + min(gap_pred / 0.2, 1.0) * 0.2
            uniformity = 1.0 / (1.0 + np.var(params))
            reward += uniformity * 0.1
            
            self.X.append(params)
            self.y.append(reward)
            
            self.results['parameters'].append(params.copy())
            self.results['rewards'].append(reward)
            self.results['yields'].append(yield_prob)
            self.results['gaps'].append(gap_pred)
            self.results['acquisition_values'].append(0)
            self.results['timestamps'].append(time.time() - start_time)
        
        # Bayesian optimization loop
        print("  Phase 2: Bayesian optimization loop...")
        for i in range(self.n_initial, self.n_iterations):
            # Fit GP model
            self.gp.fit(np.array(self.X), np.array(self.y))
            
            # Sample next point
            next_point, acq_value = self._sample_next_point()
            
            # Evaluate point
            yield_prob = self.surrogate.predict_yield(next_point)
            gap_pred = self.surrogate.predict_gap(next_point)
            
            # Calculate reward
            reward = yield_prob * 0.7 + min(gap_pred / 0.2, 1.0) * 0.2
            uniformity = 1.0 / (1.0 + np.var(next_point))
            reward += uniformity * 0.1
            
            # Store results
            self.X.append(next_point)
            self.y.append(reward)
            
            self.results['parameters'].append(next_point.copy())
            self.results['rewards'].append(reward)
            self.results['yields'].append(yield_prob)
            self.results['gaps'].append(gap_pred)
            self.results['acquisition_values'].append(acq_value)
            self.results['timestamps'].append(time.time() - start_time)
            
            # Progress report
            if (i + 1) % 100 == 0:
                best_idx = np.argmax(self.y)
                print(f"  Iteration {i + 1}/{self.n_iterations}: "
                      f"Best reward={self.y[best_idx]:.3f}, "
                      f"Best yield={self.results['yields'][best_idx]:.3f}")
        
        total_time = time.time() - start_time
        
        # Get best results
        best_idx = np.argmax(self.y)
        best_parameters = self.X[best_idx]
        best_reward = self.y[best_idx]
        best_yield = self.results['yields'][best_idx]
        best_gap = self.results['gaps'][best_idx]
        
        print(f"Bayesian Optimization completed in {total_time:.2f} seconds")
        print(f"Best reward: {best_reward:.3f}")
        print(f"Best yield: {best_yield:.3f}")
        print(f"Best gap: {best_gap:.5f} meV")
        
        # Convert to DataFrame
        results_df = pd.DataFrame({
            'reward': self.results['rewards'],
            'yield': self.results['yields'],
            'gap': self.results['gaps'],
            'acquisition': self.results['acquisition_values'],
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
            'results_df': results_df,
            'gp_model': self.gp
        }
    
    def save_results(self, output_dir="outputs/phase5_optimization_results/baseline_comparisons/"):
        """Save optimization results"""
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        # Save summary
        summary = {
            'method': 'bayesian_optimization',
            'n_iterations': self.n_iterations,
            'n_initial': self.n_initial,
            'best_reward': max(self.results['rewards']) if self.results['rewards'] else 0,
            'best_yield': max(self.results['yields']) if self.results['yields'] else 0,
            'execution_time': self.results['timestamps'][-1] if self.results['timestamps'] else 0
        }
        
        import json
        with open(f"{output_dir}/bayesian_opt_summary.json", 'w') as f:
            json.dump(summary, f, indent=2)
        
        # Save full results
        results_df = pd.DataFrame(self.results)
        results_df.to_csv(f"{output_dir}/bayesian_opt_results.csv", index=False)
        
        print(f"Results saved to {output_dir}")
