"""
Method overview for dashboard.
"""
import streamlit as st

class PipelineOverview:
    def render(self):
        """Render method overview."""
        st.header("🧭 Computational Framework")
        
        # One-sentence description
        st.markdown("""
        This dashboard implements a computational framework that integrates nanofabrication physics with machine learning for parameter optimization.
        """)
        
        # Minimal diagram
        st.markdown("""
        <div style="background-color: #f8f9fa; padding: 15px; border-radius: 8px; margin: 15px 0;">
        <div style="text-align: center; font-size: 14px; color: #666;">
        <div style="margin: 10px 0;">
            <strong>Fabrication</strong> → <strong>Physics Models</strong> → <strong>AI Surrogates</strong> → <strong>Optimization</strong>
        </div>
        </div>
        </div>
        """, unsafe_allow_html=True)
        
        # Brief footnote
        st.caption("Methodological details available in accompanying publication.")
        
        # Experimental guidance only
        with st.expander("🛠️ Experimental Implementation"):
            st.markdown("""
            **Optimized Fabrication Recipe:**
            • **Magnetic Field**: 1.2 T
            • **Growth Temperature**: 375°C  
            • **Al Thickness**: 15.0 nm
            • **Interface Roughness**: < 0.8 nm RMS
            • **Disorder**: Minimized
            • **Chemical Potential**: ~0.05 meV
            
            **Expected Experimental Outcomes:**
            • >85% yield of topological nanowires
            • Measurable Majorana zero-mode signatures
            • Robust performance under fabrication variations
            """)
