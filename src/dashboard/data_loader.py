import pandas as pd
import numpy as np
import json
import h5py
import torch
import os
from typing import Dict, Any

class DataLoader:
    """Load all Phase 0-5 data for dashboard"""
    
    def __init__(self):
        self.data = {}
        self.base_path = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
    
    def load_all_data(self) -> Dict[str, Any]:
        """Load all data from Phase 0-5"""
        data = {}
        
        # Load Phase 5 tables
        data['phase5_tables'] = self.load_phase5_tables()
        
        # Load Phase 5 figures paths
        data['phase5_figures'] = self.load_phase5_figures()
        
        # Load Phase 5 models
        data['phase5_models'] = self.load_phase5_models()
        
        # Load Phase 5 training data
        data['phase5_training'] = self.load_phase5_training()
        
        # Load Phase 4 data
        data['phase4_data'] = self.load_phase4_data()
        
        # Load Phase 3 data
        data['phase3_data'] = self.load_phase3_data()
        
        # Load Phase 2 data
        data['phase2_data'] = self.load_phase2_data()
        
        # Load Phase 0-1 data
        data['system_info'] = self.load_system_info()
        
        return data
    
    def load_phase5_tables(self) -> Dict[str, pd.DataFrame]:
        """Load Phase 5 performance tables"""
        tables = {}
        
        # Table 8: Optimized parameters
        tables['optimized_params'] = pd.read_csv(
            os.path.join(self.base_path, 'outputs/phase5_tables/table8_optimized_parameters.csv')
        )
        
        # Table 9: Method comparison
        tables['method_comparison'] = pd.read_csv(
            os.path.join(self.base_path, 'outputs/phase5_tables/table9_method_comparison.csv')
        )
        
        # Table 10: Yield statistics
        tables['yield_stats'] = pd.read_csv(
            os.path.join(self.base_path, 'outputs/phase5_tables/table10_yield_statistics.csv')
        )
        
        return tables
    
    def load_phase5_figures(self) -> Dict[str, str]:
        """Get paths to Phase 5 figures"""
        figures = {}
        fig_dir = os.path.join(self.base_path, 'outputs/phase5_figures/')
        
        figures['reward_progression'] = os.path.join(fig_dir, 'fig6a_reward_progression.png')
        figures['parameter_distributions'] = os.path.join(fig_dir, 'fig6b_parameter_distributions.png')
        figures['yield_improvement'] = os.path.join(fig_dir, 'fig6c_yield_improvement.png')
        figures['exploration_trajectory'] = os.path.join(fig_dir, 'fig6d_exploration_trajectory.png')
        
        return figures
    
    def load_phase5_models(self) -> Dict[str, Any]:
        """Load Phase 5 trained models"""
        models = {}
        
        # Load RL agent
        rl_agent_path = os.path.join(self.base_path, 'models/saved_models/rl_agent/production_final_agent.pt')
        if os.path.exists(rl_agent_path):
            models['rl_agent'] = torch.load(rl_agent_path, map_location='cpu')
        
        return models
    
    def load_phase5_training(self) -> Dict[str, Any]:
        """Load Phase 5 training data"""
        training_data = {}
        
        # Load 100k training results
        training_path = os.path.join(self.base_path, 'outputs/phase5_rl_training/production_100k/production_training_final.json')
        if os.path.exists(training_path):
            with open(training_path, 'r') as f:
                training_data['100k_training'] = json.load(f)
        
        return training_data
    
    def load_phase4_data(self) -> Dict[str, Any]:
        """Load Phase 4 AI model data"""
        phase4_data = {}
        
        # Load DNN model info
        dnn_path = os.path.join(self.base_path, 'outputs/phase4_model_training/dnn_performance.json')
        if os.path.exists(dnn_path):
            with open(dnn_path, 'r') as f:
                phase4_data['dnn_performance'] = json.load(f)
        
        return phase4_data
    
    def load_phase3_data(self) -> Dict[str, Any]:
        """Load Phase 3 quantum transport data"""
        phase3_data = {}
        
        # Load transport statistics
        stats_path = os.path.join(self.base_path, 'outputs/phase3_transport/analysis/statistical_summary.csv')
        if os.path.exists(stats_path):
            phase3_data['transport_stats'] = pd.read_csv(stats_path)
        
        return phase3_data
    
    def load_phase2_data(self) -> Dict[str, Any]:
        """Load Phase 2 nanofabrication data"""
        phase2_data = {}
        
        # Load parameter samples
        params_path = os.path.join(self.base_path, 'data/Dataset_MemorySafe/parameter_samples.csv')
        if os.path.exists(params_path):
            phase2_data['parameter_samples'] = pd.read_csv(params_path)
        
        return phase2_data
    
    def load_system_info(self) -> Dict[str, Any]:
        """Load system information from Phase 0-1"""
        system_info = {}
        
        # Load system info
        info_path = os.path.join(self.base_path, 'outputs/phase0_verification/system_info.txt')
        if os.path.exists(info_path):
            with open(info_path, 'r') as f:
                system_info['raw'] = f.read()
        
        return system_info
