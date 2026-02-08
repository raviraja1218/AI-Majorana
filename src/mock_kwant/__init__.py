"""
Mock Kwant module for Phase 1-2 development.
Will be replaced with real Kwant in Phase 3.
"""

import numpy as np

class Builder:
    def __init__(self, lat=None):
        self.lat = lat
    
    def finalized(self):
        return MockSystem()
    
    def __repr__(self):
        return "Mock Kwant Builder"

class MockSystem:
    def ham(self, params=None):
        # Return a simple 10x10 Hamiltonian
        return np.eye(10, dtype=complex)
    
    def eigenvalues(self, params=None):
        # Return eigenvalues for testing
        return np.linspace(-0.2, 0.2, 10)
    
    def __repr__(self):
        return "Mock Kwant System"

def lattice(a=1, name=''):
    class MockLattice:
        def __init__(self):
            self.a = a
            self.name = name
        
        def shape(self, shape_func, *args):
            return self
        
        def __repr__(self):
            return f"MockLattice(a={self.a}, name='{self.name}')"
    
    return MockLattice()

def make_system(lat, length=100):
    """Mock system creation function."""
    builder = Builder(lat)
    return builder

# Common Kwant functions
square = lattice
chain = lattice

__all__ = ['Builder', 'lattice', 'square', 'chain', 'make_system']
