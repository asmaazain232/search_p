from pathlib import Path

import cv2
import numpy as np

from letter_recognition.template_builder import (
    TEMPLATE_DIR,
    LETTERS,
    FONTS
)
from letter_recognition.letter_features import extract_features


# ==========================================
# 1. Confusable Letter Groups
# ==========================================

CONFUSABLE_GROUPS = (
    ("O", "Q", "D"),
    ("I", "L"),
    ("U", "V"),
    ("P", "R"),
    ("E", "F"),
    ("C", "G"),
    ("M", "W", "N"),
    ("S", "B"),
)

# Weight of the holes feature compared with aspect ratio.
HOLE_WEIGHT = 2.0


# ==========================================
# 2. Group Helpers
# ==========================================

def get_confusable_group(letter):

    letter = str(letter).strip().upper()

    for group in CONFUSABLE_GROUPS:
        if letter in group:
            return group

    return (letter,)


def are_confusable(first, second):

    first = str(first).strip().upper()
    second = str(second).strip().upper()

    if first == second:
        return False

    return first in get_confusable_group(second)


# ==========================================
# 3. Build Feature Profiles For Letters
# ==========================================

def build_feature_profiles(template_dir=TEMPLATE_DIR):
    """
    Average holes and aspect ratio of every letter over all fonts.
    These profiles are used to separate confusable letters.
    """

    template_dir = Path(template_dir)

    profiles = {}

    for letter in LETTERS:

        holes_values = []
        ratio_values = []

        for font_name in FONTS:

            image_path = (
                template_dir / letter / f"{letter}_{font_name}.png"
            )

            image = cv2.imread(
                str(image_path),
                cv2.IMREAD_GRAYSCALE
            )

            if image is None:
                raise FileNotFoundError(
                    f"Missing template: {image_path}"
                )

            features = extract_features(image)

            holes_values.append(features["holes"])
            ratio_values.append(features["aspect_ratio"])

        profiles[letter] = {
            "holes": float(np.mean(holes_values)),
            "aspect_ratio": float(np.mean(ratio_values))
        }

    return profiles


# ==========================================
# 4. Feature Distance
# ==========================================

def feature_distance(features, profile):

    holes_difference = abs(
        features["holes"] - profile["holes"]
    )

    ratio_difference = abs(
        features["aspect_ratio"] - profile["aspect_ratio"]
    )

    return HOLE_WEIGHT * holes_difference + ratio_difference


# ==========================================
# 5. Re-rank Candidates With Features
# ==========================================

def rerank_candidates(candidates, cell_image, profiles):

    if not candidates:
        return []

    if len(candidates) == 1:
        return list(candidates)

    top_letter = candidates[0]["letter"].upper()
    group = get_confusable_group(top_letter)

    group_candidates = [
        candidate for candidate in candidates
        if candidate["letter"].upper() in group
    ]

    other_candidates = [
        candidate for candidate in candidates
        if candidate["letter"].upper() not in group
    ]

    if len(group_candidates) <= 1:
        return list(candidates)

    try:
        features = extract_features(cell_image)
    except ValueError:
        return list(candidates)

    group_candidates = sorted(
        group_candidates,
        key=lambda candidate: (
            feature_distance(features, profiles[candidate["letter"].upper()]),
            -candidate["score"]
        )
    )

    return group_candidates + other_candidates


def resolve_candidate(candidates, cell_image, profiles=None):
    """
    Return the best candidate after feature re-ranking.
    """

    if not candidates:
        raise ValueError("No candidates to resolve!")

    if profiles is None:
        profiles = build_feature_profiles()

    reranked = rerank_candidates(
        candidates,
        cell_image,
        profiles
    )

    return reranked[0]
