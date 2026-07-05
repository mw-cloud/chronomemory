"""Named-entity recognition utilities.

Auto-selects spaCy if installed, otherwise falls back to a
jieba + rule-based Chinese-friendly extractor.
"""
from chronomemory.ner.extractor import (
    BaseEntityExtractor,
    JiebaEntityExtractor,
    SpacyEntityExtractor,
    build_extractor,
)

__all__ = [
    "BaseEntityExtractor",
    "JiebaEntityExtractor",
    "SpacyEntityExtractor",
    "build_extractor",
]
