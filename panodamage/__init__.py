"""panodamage – road damage (crack / pothole / manhole) detection in panorama images.

Hybrid pipeline:
    360° panorama -> undistorted perspective views -> YOLO (deep learning)
    -> gradient-boosted verifier on hand-crafted features (machine learning)
    -> seam-aware multi-view fusion -> metric measurement & severity -> GPS.
"""
from .config import Config, load_config

__version__ = "1.0.0"

__all__ = ["Config", "load_config", "DamagePipeline", "__version__"]


def __getattr__(name):  # lazy import keeps `import panodamage` light
    if name == "DamagePipeline":
        from .pipeline import DamagePipeline

        return DamagePipeline
    raise AttributeError(name)
