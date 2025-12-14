"""
Deep Agent RAG Package
"""

__version__ = "0.1.0"
__author__ = "Deep Agent RAG Team"

from .config import *
from .deep_agents_harness import DeepAgentsHarness, create_default_harness
from .selector_agent import QuestionClassifier
from .naive_rag import NaiveRAG
from .colbert_rag import ColBERTRAG

__all__ = [
    "DeepAgentsHarness",
    "create_default_harness",
    "QuestionClassifier",
    "NaiveRAG",
    "ColBERTRAG",
]
