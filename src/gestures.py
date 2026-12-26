"""Gesture label definitions and the gesture -> OS command mapping.

This is the single place to edit when you add / rename a gesture:
add the label here, collect data for it, retrain, and map it to an
action in ``ACTION_MAP`` (handled by :mod:`src.controller`).

Default profile ("mouse") is built for everyday laptop control:
move, click, double-click, drag & drop, scroll both ways, volume.
The "media" and "presentation" profiles remap a few gestures for
watching videos / giving slides (see ACTION_PROFILES below).
"""

# Integer id -> gesture name.
LABELS = {
    0: "open_palm",
    1: "fist",
    2: "point",
    3: "victory",
    4: "thumbs_up",
    5: "thumbs_down",
    6: "three_fingers",
    7: "iloveyou",       # thumb + index + pinky up
    8: "finger_gun",     # index up + thumb out to the side
}

LABEL_TO_ID = {name: idx for idx, name in LABELS.items()}

# Gesture -> action identifier understood by GestureController (mouse profile).
ACTION_MAP = {
    "point": "move_mouse",          # index finger only -> cursor follows fingertip
    "victory": "left_click",        # index + middle -> left click
    "finger_gun": "double_click",   # index + thumb out -> double click (open files/apps)
    "open_palm": "right_click",     # all fingers -> right click
    "fist": "drag",                 # closed fist -> hold mouse button down (drag & drop)
    "thumbs_up": "volume_up",       # -> volume up key (repeats while held)
    "thumbs_down": "volume_down",   # -> volume down key (repeats while held)
    "three_fingers": "scroll_up",   # index+middle+ring -> scroll up (while held)
    "iloveyou": "scroll_down",      # thumb+index+pinky -> scroll down (while held)
}

# Optional profiles: gesture -> action overrides for GestureController(mode=...).
# Anything not listed here falls back to ACTION_MAP above.
ACTION_PROFILES = {
    "mouse": {},
    "media": {
        "open_palm": "play_pause",
        "victory": "next_track",
        "finger_gun": "prev_track",
        "fist": "mute",
    },
    "presentation": {
        "victory": "next_slide",
        "open_palm": "prev_slide",
        "finger_gun": "press_esc",
    },
}

# Human-readable text shown on screen / printed in dry-run mode.
ACTION_DESCRIPTIONS = {
    "move_mouse": "Move mouse",
    "left_click": "Left click",
    "double_click": "Double click",
    "right_click": "Right click",
    "drag": "Drag & drop (hold)",
    "press_esc": "Press Esc",
    "volume_up": "Volume up",
    "volume_down": "Volume down",
    "scroll_up": "Scroll up",
    "scroll_down": "Scroll down",
    "play_pause": "Play / Pause",
    "next_track": "Next track",
    "prev_track": "Previous track",
    "mute": "Mute / Unmute",
    "next_slide": "Next slide",
    "prev_slide": "Previous slide",
    "none": "No action",
}
