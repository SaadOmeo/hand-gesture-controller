"""Hand Gesture Controller: webcam hand tracking + ML gesture classification.

Capture a hand pose with your laptop camera -> MediaPipe finds 21 landmarks
-> a RandomForest classifier (trained on normalised landmarks) names the
gesture -> an action (mouse click, volume, scroll ...) is performed.
"""

from .gestures import ACTION_MAP, LABELS, LABEL_TO_ID

__all__ = ["ACTION_MAP", "LABELS", "LABEL_TO_ID"]
__version__ = "2.0.0"
