"""Small closed-loop control primitives; normalized public action commands."""
import numpy as np

def bounded_position(error, queued_error, rate, max_command=0.15, gain=3.0):
    """Control an integrated position target, accounting for pending motion.
    error = desired minus measured; queued_error = target minus measured.
    """
    return float(np.clip(gain*(error-queued_error)/rate, -max_command, max_command))

def yaw_command(error, limit=0.18):
    return float(np.clip(1.2*error,-limit,limit))

class Stable:
    def __init__(self, steps=10):
        self.steps=steps
        self.count=0
    def update(self, condition):
        self.count=self.count+1 if condition else 0
        return self.count>=self.steps
