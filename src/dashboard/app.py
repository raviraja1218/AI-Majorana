"""
Majorana Nanowire Optimization Dashboard - Clean Scientific Tool
"""
import streamlit as st
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.dashboard.components.parameter_input import ParameterInput
from src.dashboard.components.prediction_panel import PredictionPanel
from src.dashboard.components.physics_insight import PhysicsInsight
from src.dashboard.components.optimization_panel import OptimizationPanel
from src.dashboard.components.design_explorer import DesignExplorer
from src.dashboard.components.pipeline_overview import PipelineOverview

# Set page configuration
st.set_page_config(
    page_title="Majorana Nanowire Optimizer",
    page_icon="🧬",
    layout="wide"
)

# Clean styling
st.markdown("""
<style>
    .stTabs [data-baseweb="tab-list"] {
        gap: 2px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        padding: 10px 16px;
    }
</style>
""", unsafe_allow_html=True)

def main():
    """Main dashboard application."""
    # Clean title
    st.title("🧬 Majorana Nanowire Optimizer")
    st.markdown("Explore fabrication parameters and obtain AI-optimized recipes.")
    
    # Initialize components
    param_input = ParameterInput()
    prediction_panel = PredictionPanel()
    physics_insight = PhysicsInsight()
    optimization_panel = OptimizationPanel()
    design_explorer = DesignExplorer()
    pipeline_overview = PipelineOverview()
    
    # Clean sidebar with renamed Framework tab
    with st.sidebar:
        st.header("Navigation")
        page = st.radio(
            "Select Section",
            ["Design & Predict", "Physics Insights", "Optimize", "Explore", "Method Overview"],
            index=0
        )
        
        st.markdown("---")
        st.markdown("**About**")
        st.markdown("""
        Interactive tool for Majorana nanowire optimization.
        All predictions based on validated physics models.
        """)
    
    if page == "Design & Predict":
        tab1, tab2 = st.tabs(["🧪 Fabrication Parameters", "🔮 Predictions"])
        
        with tab1:
            current_params = param_input.render()
            for key, value in current_params.items():
                st.session_state[key] = value
        
        with tab2:
            if 'magnetic_field' in st.session_state:
                current_params = {key: st.session_state[key] for key in [
                    'magnetic_field', 'temperature', 'al_thickness',
                    'interface_roughness', 'disorder', 'chemical_potential'
                ]}
                
                predictions = prediction_panel.render(current_params)
                st.session_state.predictions = predictions
            else:
                st.info("Set parameters in 'Fabrication Parameters' tab first")
    
    elif page == "Physics Insights":
        if 'predictions' in st.session_state and 'magnetic_field' in st.session_state:
            current_params = {key: st.session_state[key] for key in [
                'magnetic_field', 'temperature', 'al_thickness',
                'interface_roughness', 'disorder', 'chemical_potential'
            ]}
            physics_insight.render(current_params, st.session_state.predictions)
        else:
            st.info("Generate predictions in 'Design & Predict' section first")
    
    elif page == "Optimize":
        if 'predictions' in st.session_state and 'magnetic_field' in st.session_state:
            current_params = {key: st.session_state[key] for key in [
                'magnetic_field', 'temperature', 'al_thickness',
                'interface_roughness', 'disorder', 'chemical_potential'
            ]}
            optimization_panel.render(current_params, st.session_state.predictions)
        else:
            st.info("Generate predictions in 'Design & Predict' section first")
    
    elif page == "Explore":
        design_explorer.render()
    
    elif page == "Method Overview":
        pipeline_overview.render()
    
    # Minimal footer
    st.markdown("---")
    st.caption("Majorana Nanowire Optimization Framework")

if __name__ == "__main__":
    main()
