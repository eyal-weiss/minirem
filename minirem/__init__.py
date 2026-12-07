"""miniREM: mini-batch revival EM for diagonal Gaussian mixtures."""
from .model import MiniREM, cosine_step, recipe

__all__ = ["MiniREM", "recipe", "cosine_step"]
__version__ = "0.1.0"
