"""Kai Model — small transformer LM from scratch. No pretrained weights."""
from .model import KaiModel, ModelConfig
from .tokenizer import BPETokenizer

__version__ = "1.0.0"
__all__ = ["KaiModel", "ModelConfig", "BPETokenizer"]
