"""Draw a compact word-search result panel on the camera frame."""

import cv2


class StatusBar:
    def __init__(self, max_words=8):
        self.max_words = max(1, int(max_words))

    def draw(self, frame, summary, word_colors=None, state="SEARCH",
             fps=None, reprojection_error=None):
        output = frame.copy()
        summary = summary or {}
        word_colors = word_colors or {}

        exact = list(summary.get("exact", []))
        doubtful = list(summary.get("doubtful", []))
        missing = list(summary.get("missing", []))

        x, y = 12, 12
        panel_w = min(350, max(250, output.shape[1] // 3))
        line_h = 22
        visible_count = min(
            self.max_words,
            len(exact) + len(doubtful) + len(missing)
        )
        panel_h = 68 + visible_count * line_h
        panel_h = min(panel_h, max(80, output.shape[0] - 24))

        layer = output.copy()
        cv2.rectangle(layer, (x, y), (x + panel_w, y + panel_h), (20, 20, 20), -1)
        output = cv2.addWeighted(layer, 0.72, output, 0.28, 0)

        cv2.putText(output, "WORD SEARCH  |  " + str(state), (x + 10, y + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (245, 245, 245), 1, cv2.LINE_AA)

        meta = []
        if fps is not None:
            meta.append(f"FPS {fps:.1f}")
        if reprojection_error is not None:
            meta.append(f"Reproj {reprojection_error:.2f}px")
        cv2.putText(output, "  ".join(meta) if meta else "Waiting for grid...",
                    (x + 10, y + 44), cv2.FONT_HERSHEY_SIMPLEX, 0.43,
                    (210, 210, 210), 1, cv2.LINE_AA)

        items = (
            [(word, word_colors.get(word, (70, 220, 100)), "FOUND") for word in exact]
            + [(word, word_colors.get(word, (0, 210, 255)), "CHECK") for word in doubtful]
            + [(word, (90, 90, 240), "MISSING") for word in missing]
        )
        yy = y + 68
        for word, color, label in items[:self.max_words]:
            if yy > y + panel_h - 4:
                break
            cv2.circle(output, (x + 15, yy - 5), 5, color, -1, cv2.LINE_AA)
            cv2.putText(output, f"{word}  {label}", (x + 28, yy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.43, (245, 245, 245), 1,
                        cv2.LINE_AA)
            yy += line_h

        return output
