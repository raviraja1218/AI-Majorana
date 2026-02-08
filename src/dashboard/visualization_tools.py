import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional
import json
import os

class VisualizationTools:
    """Interactive visualization tools for dashboard"""
    
    def __init__(self):
        self.color_palette = px.colors.qualitative.Set3
        self.sequential_palette = px.colors.sequential.Viridis
    
    def create_method_comparison_chart(self, comparison_data: pd.DataFrame) -> go.Figure:
        """Create interactive bar chart comparing optimization methods"""
        fig = px.bar(
            comparison_data,
            x='Method',
            y='Yield',
            color='Method',
            title='Yield Comparison Across Optimization Methods',
            text='Yield',
            color_discrete_sequence=self.color_palette
        )
        
        fig.update_layout(
            xaxis_title="Optimization Method",
            yaxis_title="Yield (%)",
            yaxis_range=[0, 100],
            showlegend=False,
            template="plotly_white"
        )
        
        fig.update_traces(
            texttemplate='%{text:.1f}%',
            textposition='outside'
        )
        
        # Add baseline line
        fig.add_hline(
            y=47.0,
            line_dash="dash",
            line_color="red",
            annotation_text="Baseline (47.0%)",
            annotation_position="bottom right"
        )
        
        return fig
    
    def create_parameter_distribution_plot(self, 
                                         baseline_params: pd.DataFrame,
                                         optimized_params: pd.DataFrame) -> go.Figure:
        """Create violin plots comparing parameter distributions"""
        # Prepare data
        params_data = []
        
        for param in baseline_params.columns:
            # Baseline distribution
            for value in baseline_params[param]:
                params_data.append({
                    'Parameter': param,
                    'Value': value,
                    'Type': 'Baseline'
                })
            
            # Optimized distribution
            for value in optimized_params[param]:
                params_data.append({
                    'Parameter': param,
                    'Value': value,
                    'Type': 'RL-Optimized'
                })
        
        df = pd.DataFrame(params_data)
        
        # Create figure
        fig = px.violin(
            df,
            x='Parameter',
            y='Value',
            color='Type',
            box=True,
            points=False,
            title='Parameter Distributions: Baseline vs RL-Optimized',
            color_discrete_map={
                'Baseline': self.color_palette[0],
                'RL-Optimized': self.color_palette[1]
            }
        )
        
        fig.update_layout(
            xaxis_title="Fabrication Parameter",
            yaxis_title="Parameter Value",
            template="plotly_white",
            showlegend=True
        )
        
        return fig
    
    def create_learning_curve_plot(self, training_data: Dict[str, Any]) -> go.Figure:
        """Create interactive learning curve plot"""
        if 'rewards' not in training_data:
            return self._create_empty_plot("No training data available")
        
        rewards = training_data['rewards']
        episodes = list(range(1, len(rewards) + 1))
        
        # Calculate moving average
        window_size = 1000
        moving_avg = pd.Series(rewards).rolling(window=window_size, center=True).mean()
        
        fig = make_subplots(
            rows=2, cols=1,
            subplot_titles=('Reward Progression', 'Moving Average (1000-episode window)'),
            vertical_spacing=0.15
        )
        
        # Raw rewards
        fig.add_trace(
            go.Scatter(
                x=episodes,
                y=rewards,
                mode='lines',
                name='Reward',
                line=dict(color=self.color_palette[0], width=1),
                opacity=0.3
            ),
            row=1, col=1
        )
        
        # Moving average
        fig.add_trace(
            go.Scatter(
                x=episodes[window_size//2:-window_size//2],
                y=moving_avg[window_size//2:-window_size//2],
                mode='lines',
                name='Moving Average',
                line=dict(color=self.color_palette[1], width=2)
            ),
            row=2, col=1
        )
        
        # Update layout
        fig.update_layout(
            title='RL Training: 100,000 Episode Learning Curve',
            height=600,
            showlegend=False,
            template="plotly_white"
        )
        
        fig.update_xaxes(title_text="Episode", row=1, col=1)
        fig.update_xaxes(title_text="Episode", row=2, col=1)
        fig.update_yaxes(title_text="Reward", row=1, col=1)
        fig.update_yaxes(title_text="Reward", row=2, col=1)
        
        return fig
    
    def create_parameter_space_plot(self, 
                                  parameter_data: pd.DataFrame,
                                  yield_predictions: np.ndarray) -> go.Figure:
        """Create 3D scatter plot of parameter space colored by yield"""
        if parameter_data.shape[1] < 3:
            return self._create_empty_plot("Need at least 3 parameters for 3D plot")
        
        # Use first 3 parameters for 3D plot
        param_names = parameter_data.columns[:3]
        
        fig = px.scatter_3d(
            parameter_data,
            x=param_names[0],
            y=param_names[1],
            z=param_names[2],
            color=yield_predictions,
            title='3D Parameter Space Colored by Yield Prediction',
            labels={param_names[i]: param_names[i] for i in range(3)},
            color_continuous_scale=self.sequential_palette,
            opacity=0.7
        )
        
        fig.update_layout(
            scene=dict(
                xaxis_title=param_names[0],
                yaxis_title=param_names[1],
                zaxis_title=param_names[2]
            ),
            coloraxis_colorbar=dict(
                title="Yield",
                tickformat=".0%"
            ),
            template="plotly_white"
        )
        
        return fig
    
    def create_sensitivity_plot(self, sensitivity_data: pd.DataFrame) -> go.Figure:
        """Create tornado chart for parameter sensitivity"""
        # Sort by absolute sensitivity
        sensitivity_data = sensitivity_data.copy()
        sensitivity_data['abs_sensitivity'] = sensitivity_data['sensitivity'].abs()
        sensitivity_data = sensitivity_data.sort_values('abs_sensitivity', ascending=True)
        
        fig = go.Figure()
        
        # Add bars for positive sensitivity
        positive_mask = sensitivity_data['sensitivity'] >= 0
        fig.add_trace(go.Bar(
            y=sensitivity_data[positive_mask]['parameter'],
            x=sensitivity_data[positive_mask]['sensitivity'],
            name='Positive Impact',
            orientation='h',
            marker_color='green',
            opacity=0.7
        ))
        
        # Add bars for negative sensitivity
        negative_mask = sensitivity_data['sensitivity'] < 0
        fig.add_trace(go.Bar(
            y=sensitivity_data[negative_mask]['parameter'],
            x=sensitivity_data[negative_mask]['sensitivity'],
            name='Negative Impact',
            orientation='h',
            marker_color='red',
            opacity=0.7
        ))
        
        fig.update_layout(
            title='Parameter Sensitivity Analysis (Tornado Chart)',
            xaxis_title='Sensitivity Score',
            yaxis_title='Parameter',
            barmode='relative',
            template="plotly_white",
            showlegend=True,
            height=400
        )
        
        return fig
    
    def create_yield_prediction_gauge(self, current_yield: float, 
                                    optimized_yield: float = 0.741) -> go.Figure:
        """Create gauge chart for yield prediction"""
        fig = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=current_yield * 100,
            delta={'reference': optimized_yield * 100, 'relative': False},
            title={'text': "Predicted Yield (%)"},
            domain={'x': [0, 1], 'y': [0, 1]},
            gauge={
                'axis': {'range': [0, 100]},
                'bar': {'color': "darkblue"},
                'steps': [
                    {'range': [0, 47], 'color': "lightgray"},
                    {'range': [47, 74.1], 'color': "lightgreen"},
                    {'range': [74.1, 100], 'color': "green"}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': optimized_yield * 100
                }
            }
        ))
        
        fig.update_layout(
            height=300,
            margin=dict(l=20, r=20, t=50, b=20)
        )
        
        return fig
    
    def _create_empty_plot(self, message: str) -> go.Figure:
        """Create empty plot with message"""
        fig = go.Figure()
        fig.add_annotation(
            text=message,
            xref="paper", yref="paper",
            x=0.5, y=0.5,
            showarrow=False,
            font=dict(size=16)
        )
        fig.update_layout(
            xaxis={"visible": False},
            yaxis={"visible": False},
            plot_bgcolor="white"
        )
        return fig
