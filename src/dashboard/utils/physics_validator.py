"""
Physics validation for fabrication parameters.
"""
def validate_parameters(params):
    """
    Validate that parameters are physically plausible.
    
    Returns:
        dict: {'is_valid': bool, 'issues': list}
    """
    issues = []
    
    # Magnetic field range for Majorana experiments
    if not (0.5 <= params['magnetic_field'] <= 2.0):
        issues.append(f"Magnetic field {params['magnetic_field']}T outside typical 0.5-2.0T range")
    
    # Temperature for epitaxial growth
    if not (300 <= params['temperature'] <= 450):
        issues.append(f"Temperature {params['temperature']}°C outside MBE range 300-450°C")
    
    # Al thickness for proximity effect
    if params['al_thickness'] < 5.0:
        issues.append(f"Al thickness {params['al_thickness']}nm too thin for proximity effect")
    if params['al_thickness'] > 20.0:
        issues.append(f"Al thickness {params['al_thickness']}nm may cause strain issues")
    
    # Interface roughness (lower is better)
    if params['interface_roughness'] > 1.5:
        issues.append(f"Interface roughness {params['interface_roughness']}nm RMS too high for quality junction")
    
    # Chemical potential near zero optimal
    if abs(params['chemical_potential']) > 0.5:
        issues.append(f"Chemical potential {params['chemical_potential']}meV far from optimal near-zero range")
    
    return {
        'is_valid': len(issues) == 0,
        'issues': issues
    }
