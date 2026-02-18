import numpy as np
def inflow_concentration(x):
    """Tracer concentration at inlet: 1 for |y-0.2| <= 0.05, else 0."""
    values = np.zeros(x.shape[1])
    y = x[1]
    # Central portion condition
    mask = np.abs(y - 0.2) <= 0.05
    values[mask] = 1.0
    return values