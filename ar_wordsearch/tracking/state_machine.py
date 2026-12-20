from enum import Enum

import cv2


# ==========================================
# 1. States
# ==========================================

class State(Enum):
    SEARCH = "SEARCH"   # find the grid in the frame
    LOCK = "LOCK"       # grid found, wait until the paper is still and sharp
    READ = "READ"       # read the letters and search the words
    TRACK = "TRACK"     # follow the paper pose with optical flow
    LOST = "LOST"       # paper lost, go back to SEARCH


ALLOWED_TRANSITIONS = {
    State.SEARCH: {State.LOCK},
    State.LOCK: {State.READ, State.SEARCH},
    State.READ: {State.TRACK, State.LOCK, State.SEARCH},
    State.TRACK: {State.LOST, State.SEARCH, State.READ},
    State.LOST: {State.TRACK, State.SEARCH},
}


STATE_COLORS = {
    State.SEARCH: (0, 200, 255),   # yellow
    State.LOCK: (255, 200, 0),     # cyan
    State.READ: (255, 0, 255),     # magenta
    State.TRACK: (0, 200, 0),      # green
    State.LOST: (0, 0, 255),       # red
}


# ==========================================
# 2. State Machine
# ==========================================

class StateMachine:
    """
    Explicit five-state machine for T4.

    SEARCH -> LOCK   : a grid was found
    LOCK   -> READ   : the grid stayed still and sharp for lock_frames
    LOCK   -> SEARCH : grid lost before reading
    READ   -> TRACK  : letters read and words searched
    READ   -> LOCK   : reading failed (blur or bad frame), wait again
    READ   -> SEARCH : grid lost during reading
    TRACK  -> LOST   : tracked points low or reprojection error high
    TRACK  -> SEARCH : paper replaced by another paper
    TRACK  -> READ   : paper needs a new reading
    LOST   -> TRACK  : the paper was recovered before searching again
    LOST   -> SEARCH : after lost_hold_frames the system searches again
    """

    def __init__(self, lock_frames=3, lost_hold_frames=3):

        if lock_frames < 1:
            raise ValueError("lock_frames must be at least 1!")

        if lost_hold_frames < 1:
            raise ValueError("lost_hold_frames must be at least 1!")

        self.lock_frames = lock_frames
        self.lost_hold_frames = lost_hold_frames

        self.frame_index = 0
        self.state = State.SEARCH
        self.previous_state = None
        self.frames_in_state = 0
        self.transitions = 0
        self.history = []
        self.state_frames = {state: 0 for state in State}

    # --------------------------------------
    # Read current state
    # --------------------------------------

    @property
    def current(self):
        return self.state

    def can_transition(self, new_state):
        return new_state in ALLOWED_TRANSITIONS[self.state]

    # --------------------------------------
    # Change state
    # --------------------------------------

    def transition(self, new_state, reason="", frame_index=None):

        if not isinstance(new_state, State):
            new_state = State(new_state)

        if frame_index is not None:
            self.frame_index = frame_index

        # Staying in the same state is not a transition
        if new_state is self.state:
            return self.state

        if not self.can_transition(new_state):
            raise ValueError(
                f"Illegal transition: "
                f"{self.state.value} -> {new_state.value}"
            )

        self.history.append({
            "frame": self.frame_index,
            "from": self.state.value,
            "to": new_state.value,
            "reason": reason,
            "frames_stayed": self.frames_in_state
        })

        self.previous_state = self.state
        self.state = new_state
        self.frames_in_state = 0
        self.transitions += 1

        return self.state

    # --------------------------------------
    # Count one processed frame
    # --------------------------------------

    def tick(self, frame_index=None):

        if frame_index is not None:
            self.frame_index = frame_index

        self.frames_in_state += 1
        self.state_frames[self.state] += 1

        return self.state

    # --------------------------------------
    # Reset
    # --------------------------------------

    def reset(self):

        self.frame_index = 0
        self.state = State.SEARCH
        self.previous_state = None
        self.frames_in_state = 0
        self.transitions = 0
        self.history = []
        self.state_frames = {state: 0 for state in State}

    # --------------------------------------
    # Summary
    # --------------------------------------

    def get_summary(self):

        return {
            "current": self.state.value,
            "frames_in_state": self.frames_in_state,
            "transitions": self.transitions,
            "state_frames": {
                state.value: count
                for state, count in self.state_frames.items()
            },
            "history": list(self.history)
        }

    # --------------------------------------
    # Draw state badge on the frame
    # --------------------------------------

    def draw(self, frame, extra_text=None):

        output = frame.copy()

        color = STATE_COLORS[self.state]
        text = f"STATE: {self.state.value}"

        font = cv2.FONT_HERSHEY_SIMPLEX

        (text_width, text_height), _ = cv2.getTextSize(
            text, font, 0.8, 2
        )

        x, y = 12, 12
        box_end = (x + text_width + 24, y + text_height + 24)

        cv2.rectangle(output, (x, y), box_end, (20, 20, 20), -1)
        cv2.rectangle(output, (x, y), box_end, color, 2)

        cv2.putText(
            output,
            text,
            (x + 12, y + text_height + 14),
            font,
            0.8,
            color,
            2,
            cv2.LINE_AA
        )

        cv2.putText(
            output,
            f"{self.frames_in_state} frames",
            (box_end[0] + 10, y + text_height + 14),
            font,
            0.5,
            (230, 230, 230),
            1,
            cv2.LINE_AA
        )

        if extra_text:
            cv2.putText(
                output,
                extra_text,
                (box_end[0] + 10, y + text_height + 40),
                font,
                0.5,
                (230, 230, 230),
                1,
                cv2.LINE_AA
            )

        return output
