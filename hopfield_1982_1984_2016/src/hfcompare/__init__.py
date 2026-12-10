"""Hopfield 1982 (two-state), 1984 (graded response) and 2016 (dense associative memory)."""
from .classical import HopfieldClassical
from .graded import HopfieldGraded
from .dense import DenseAssociativeMemory
from .dam_classifier import DenseAMClassifier
from .patterns import random_patterns, flip_pixels, erase_bottom, overlap, mean_pairwise_overlap
from .retrievers import make_retriever, spec_label

__all__ = [
    "HopfieldClassical", "HopfieldGraded", "DenseAssociativeMemory", "DenseAMClassifier",
    "random_patterns", "flip_pixels", "erase_bottom", "overlap", "mean_pairwise_overlap",
    "make_retriever", "spec_label",
]
