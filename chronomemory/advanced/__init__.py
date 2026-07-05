"""ChronoMemory advanced capability engines.

This subpackage adds six top-tier capabilities on top of the base
memory engine:

* :class:`AdversarialVerifier`     — self-correcting memory verification
* :class:`PredictiveEngine`        — proactive L0 preloading
* :class:`TransferEngine`          — .memorypack export/import
* :class:`MultimodalEmbedder`      — text/code/image/audio unified space
* :class:`AffectiveEngine`         — 6-dim emotion-aware retrieval
* :class:`NeuroSymbolicEngine`     — IF-THEN rule layer + inference
"""
from chronomemory.advanced.adversarial import AdversarialVerifier
from chronomemory.advanced.predictive import PredictiveEngine
from chronomemory.advanced.transfer import TransferEngine
from chronomemory.advanced.multimodal import MultimodalEmbedder, MultimodalStore
from chronomemory.advanced.affective import AffectiveEngine
from chronomemory.advanced.neurosymbolic import NeuroSymbolicEngine

__all__ = [
    "AdversarialVerifier",
    "PredictiveEngine",
    "TransferEngine",
    "MultimodalEmbedder",
    "MultimodalStore",
    "AffectiveEngine",
    "NeuroSymbolicEngine",
]
