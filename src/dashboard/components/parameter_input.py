"""
Parameter input panel with sliders for fabrication control.
"""
import streamlit as st
from src.dashboard.utils.physics_validator import validate_parameters

class ParameterInput:
    def __init__(self):
        self.defaults = {
            'magnetic_field': 1.2,      # Tesla
            'temperature': 375.0,        # °C - CHANGED TO FLOAT
            'al_thickness': 15.0,        # nm
            'interface_roughness': 0.8,  # nm RMS
            'disorder': 0.15,            # normalized (0-1)
            'chemical_potential': 0.05   # meV
        }
        
        self.ranges = {
            'magnetic_field': (0.5, 2.0),
            'temperature': (300.0, 450.0),  # CHANGED TO FLOATS
            'al_thickness': (5.0, 20.0),
            'interface_roughness': (0.3, 1.5),
            'disorder': (0.0, 1.0),
            'chemical_potential': (-1.0, 1.0)
        }
    
    def render(self):
        """Render parameter input panel with sliders."""
        st.header("🧪 Fabrication Parameters")
        
        col1, col2 = st.columns(2)
        
        with col1:
            magnetic_field = st.slider(
                "Magnetic Field (T)",
                min_value=float(self.ranges['magnetic_field'][0]),  # EXPLICIT FLOAT
                max_value=float(self.ranges['magnetic_field'][1]),
                value=float(self.defaults['magnetic_field']),
                step=0.1,
                help="Zeeman splitting for topological phase"
            )
            
            temperature = st.slider(
                "Growth Temperature (°C)",
                min_value=float(self.ranges['temperature'][0]),  # EXPLICIT FLOAT
                max_value=float(self.ranges['temperature'][1]),
                value=float(self.defaults['temperature']),
                step=1.0,  # CHANGED TO FLOAT
                help="Molecular beam epitaxy growth temperature"
            )
            
            al_thickness = st.slider(
                "Al Shell Thickness (nm)",
                min_value=float(self.ranges['al_thickness'][0]),
                max_value=float(self.ranges['al_thickness'][1]),
                value=float(self.defaults['al_thickness']),
                step=0.5,
                help="Aluminum superconducting shell thickness"
            )
        
        with col2:
            interface_roughness = st.slider(
                "Interface Roughness (nm RMS)",
                min_value=float(self.ranges['interface_roughness'][0]),
                max_value=float(self.ranges['interface_roughness'][1]),
                value=float(self.defaults['interface_roughness']),
                step=0.1,
                help="Al/InSb interface quality"
            )
            
            disorder = st.slider(
                "Disorder Strength",
                min_value=float(self.ranges['disorder'][0]),
                max_value=float(self.ranges['disorder'][1]),
                value=float(self.defaults['disorder']),
                step=0.01,
                help="Chemical and structural disorder (0=clean, 1=high)"
            )
            
            chemical_potential = st.slider(
                "Chemical Potential (meV)",
                min_value=float(self.ranges['chemical_potential'][0]),
                max_value=float(self.ranges['chemical_potential'][1]),
                value=float(self.defaults['chemical_potential']),
                step=0.01,
                help="Fermi level relative to band edge"
            )
        
        # Create parameter dictionary
        params = {
            'magnetic_field': float(magnetic_field),
            'temperature': float(temperature),
            'al_thickness': float(al_thickness),
            'interface_roughness': float(interface_roughness),
            'disorder': float(disorder),
            'chemical_potential': float(chemical_potential)
        }
        
        # Validate parameters
        validation = validate_parameters(params)
        
        if not validation['is_valid']:
            st.error("⚠️ Parameter validation failed:")
            for issue in validation['issues']:
                st.warning(f"- {issue}")
        else:
            st.success("✅ Parameters are physically valid")
        
        # Reset button
        if st.button("Reset to Optimized Defaults"):
            for key in self.defaults:
                if key in st.session_state:
                    st.session_state[key] = self.defaults[key]
            st.rerun()
        
        return params
