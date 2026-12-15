
import numpy as np


def projection_regularity(binary):
    # Ignore the outer border
    margin = 30
    binary = binary[margin:-margin, margin:-margin]

    # Sum dark pixels in rows and columns
    horizontal = np.sum(binary > 0, axis=1)
    vertical = np.sum(binary > 0, axis=0)

    def find_peaks(projection):
        # Smooth the projection
        window = 9
        smooth = np.convolve(
            projection,
            np.ones(window) / window,
            mode="same"
        )

        threshold = 0.30 * smooth.max()
        peaks = []

        for i in range(1, len(smooth) - 1):
            if (
                smooth[i] > smooth[i - 1]
                and smooth[i] >= smooth[i + 1]
                and smooth[i] > threshold
            ):
                if not peaks or i - peaks[-1] >= 30:
                    peaks.append(i)
                elif smooth[i] > smooth[peaks[-1]]:
                    peaks[-1] = i

        return np.array(peaks)

    def regularity_score(peaks):
        # A useful grid should contain repeated groups
        if len(peaks) < 6:
            return 0

        distances = np.diff(peaks)
        mean_distance = np.mean(distances)

        if mean_distance == 0:
            return 0

        cv = np.std(distances) / mean_distance

        # Lower variation means more regular spacing
        return 1 / (1 + cv)

    horizontal_peaks = find_peaks(horizontal)
    vertical_peaks = find_peaks(vertical)

    h_score = regularity_score(horizontal_peaks)
    v_score = regularity_score(vertical_peaks)

    total_score = (h_score + v_score) / 2

    return total_score, horizontal_peaks, vertical_peaks
