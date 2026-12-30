"""Pairing of study images: which pairs exist, what they mean, and how their evidence moves between them."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Literal

import numpy as np

from image2image.models.validation import (
    ImageGeometry,
    LandmarkRepeat,
    MaskCorrespondence,
    ValidationImage,
    ValidationLandmark,
    ValidationPair,
    ValidationSession,
    ValidationStudy,
    image_key,
    image_name,
)

ImageKey = tuple[str, str]
Role = Literal["fixed", "moving"]
PairStatus = Literal["registered", "aligned", "unregistered", "incomplete"]
# Settings applied to the whole study, so new pairs start with them.
STUDY_SETTINGS = ("max_pixels", "auto_residual_map", "auto_tile_um", "matcher_jitter")


def pair_keys(pair: ValidationPair) -> tuple[ImageKey | None, ImageKey | None]:
    """Return the fixed and moving image keys of a pair."""
    session = pair.session
    return (
        image_key(session.fixed) if session.fixed is not None else None,
        image_key(session.moving) if session.moving is not None else None,
    )


def has_evidence(session: ValidationSession) -> bool:
    """Return whether removing this pair would lose registrations or annotations."""
    return bool(
        session.candidates
        or session.landmarks
        or session.fixed_mask
        or session.moving_mask
        or session.mask_pairs
        or session.decoys
    )


def is_registered(session: ValidationSession) -> bool:
    """Return whether a pair has at least one imported registration."""
    return any(candidate.kind != "aligned" for candidate in session.candidates)


def registered_moving_keys(study: ValidationStudy) -> set[ImageKey]:
    """Return images that are the moving side of an imported registration, so are not aligned as loaded."""
    return {
        image_key(pair.session.moving)
        for pair in study.pairs
        if pair.session.moving is not None and is_registered(pair.session)
    }


def pair_status(pair: ValidationPair, registered_moving: Collection[ImageKey]) -> PairStatus:
    """Describe how a pair is compared.

    A pair is ``unregistered`` when either image needs a registration to be aligned (see
    ``registered_moving_keys``), but none is stored for this pair and direction. The user can override this by
    adding an ``aligned`` candidate.
    """
    keys = pair_keys(pair)
    if is_registered(pair.session):
        return "registered"
    if None in keys:
        return "incomplete"
    if pair.session.candidates:
        return "aligned"
    return "unregistered" if any(key in registered_moving for key in keys) else "aligned"


def is_analyzable(pair: ValidationPair, status: PairStatus) -> bool:
    """Return whether bulk analysis should include a pair; untouched pairs are skipped."""
    session = pair.session
    return (
        status in ("registered", "aligned")
        and session.fixed is not None
        and session.moving is not None
        and bool(session.candidates or session.landmarks or (session.fixed_mask and session.moving_mask))
    )


def find_pair(study: ValidationStudy, fixed: ImageKey, moving: ImageKey) -> ValidationPair | None:
    """Return the pair with exactly this direction, if it exists."""
    return next((pair for pair in study.pairs if pair_keys(pair) == (fixed, moving)), None)


def complete_study_pairs(study: ValidationStudy, keep: Collection[str] = ()) -> None:
    """List every unique pair of pooled images, in place.

    Images in the same nonempty group are not paired. Pairs with evidence, and those whose identifiers are in
    ``keep``, are always retained. New pairs use the earlier image as fixed. One placeholder pair remains when
    no two images can be paired.
    """
    images = {image_key(entry.image): entry for entry in study.images}

    def eligible(first: ImageKey, second: ImageKey) -> bool:
        groups = images[first].group, images[second].group
        return not all(groups) or groups[0] != groups[1]

    pairs: list[ValidationPair] = []
    incomplete: list[ValidationPair] = []
    present: set[frozenset[ImageKey]] = set()
    for pair in study.pairs:
        fixed, moving = pair_keys(pair)
        if fixed is None or moving is None:
            incomplete.append(pair)
        elif has_evidence(pair.session) or pair.id in keep or eligible(fixed, moving):
            pairs.append(pair)
            present.add(frozenset((fixed, moving)))
    settings = {name: getattr(study.pairs[0].session, name) for name in STUDY_SETTINGS}
    for first, second in combinations(images, 2):
        if frozenset((first, second)) in present or not eligible(first, second):
            continue
        # An incomplete pair is filled in, so masks already placed on its image are not lost.
        pair = next((pair for pair in incomplete if set(pair_keys(pair)) - {None} <= {first, second}), None)
        if pair is None:
            pair = ValidationPair(session=ValidationSession(**settings))
        else:
            incomplete.remove(pair)
        session = pair.session
        fixed, moving = pair_keys(pair)
        if fixed is None and moving is None:
            session.fixed, session.moving = images[first].image, images[second].image
        elif fixed is None:
            session.fixed = images[second if moving == first else first].image
        else:
            session.moving = images[second if fixed == first else first].image
        pairs.append(pair)
    pairs += [pair for pair in incomplete if has_evidence(pair.session)]
    if not pairs:
        pair = incomplete[0] if incomplete else ValidationPair(session=ValidationSession(**settings))
        if images and pair_keys(pair) == (None, None):
            pair.session.fixed = study.images[0].image
        pairs = [pair]
    study.pairs = pairs


def used_pairs(study: ValidationStudy) -> list[ValidationPair]:
    """Return pairs worth saving; the others are recreated from the image pool when a study is opened."""
    order = {image_key(entry.image): index for index, entry in enumerate(study.images)}
    used = []
    for pair in study.pairs:
        fixed, moving = pair_keys(pair)
        session = pair.session
        swapped = fixed is not None and moving is not None and order[fixed] > order[moving]
        if has_evidence(session) or swapped or session.downsample != 1 or session.landmark_units != "um":
            used.append(pair)
    # A study needs at least one pair, which also carries the study-wide settings.
    return used or study.pairs[:1]


def swap_session(session: ValidationSession) -> None:
    """Exchange the fixed and moving roles of every image and annotation, in place."""
    if is_registered(session):
        raise ValueError("A registered pair keeps the direction of its registration.")
    landmarks = [
        point.model_copy(
            update={
                "fixed": point.moving,
                "moving": point.fixed,
                "repeats": [LandmarkRepeat(fixed=item.moving, moving=item.fixed) for item in point.repeats],
            }
        )
        for point in session.landmarks
    ]
    decoys = [
        decoy.model_copy(update={"image": "moving" if decoy.image == "fixed" else "fixed"}) for decoy in session.decoys
    ]
    mask_pairs = [
        MaskCorrespondence(name=pair.name, fixed_label=pair.moving_label, moving_label=pair.fixed_label)
        for pair in session.mask_pairs
    ]
    session.fixed, session.moving = session.moving, session.fixed
    session.fixed_mask, session.moving_mask = session.moving_mask, session.fixed_mask
    session.landmarks, session.decoys, session.mask_pairs = landmarks, decoys, mask_pairs


@dataclass
class ReusablePoints:
    """Points of an annotated pair that lie on an image shared with another pair."""

    pair: ValidationPair
    role: Role
    """Role of the shared image in the pair receiving the points."""
    points: list[tuple[ValidationLandmark, tuple[float, float]]]


def reusable_points(study: ValidationStudy, target: ValidationPair) -> list[ReusablePoints]:
    """Find enabled manual or assisted points on images shared with ``target``.

    Only coordinates on the shared image are returned: the other side belongs to a different image. Points whose
    identifiers already exist in ``target`` are omitted, so an interrupted run can be continued.
    """
    existing = {point.id for point in target.session.landmarks}
    result = []
    target_roles: tuple[Role, Role] = ("fixed", "moving")
    for source in study.pairs:
        if source.id == target.id:
            continue
        for role, key in zip(target_roles, pair_keys(target), strict=True):
            keys = pair_keys(source)
            if key is None or key not in keys:
                continue
            side = target_roles[keys.index(key)]
            points = [
                (point, getattr(point, side))
                for point in source.session.landmarks
                if point.enabled and point.source != "automatic" and point.id not in existing
            ]
            if points:
                result.append(ReusablePoints(source, role, points))
    return result


def set_image_geometry(study: ValidationStudy, image: ValidationImage, geometry: ImageGeometry) -> list[str]:
    """Recalibrate a pooled image and keep annotations on the same native pixels in every pair using it.

    Returns the identifiers of the affected pairs, whose earlier results no longer apply.
    """
    old, key = image.geometry.model_copy(), image_key(image)

    def remap(xy: tuple[float, float]) -> tuple[float, float]:
        x, y = geometry.to_physical(old.to_pixels(np.asarray(xy)))
        return float(x), float(y)

    affected = []
    for pair in study.pairs:
        keys = pair_keys(pair)
        if key not in keys:
            continue
        affected.append(pair.id)
        role: Role = "fixed" if keys[0] == key else "moving"
        for point in pair.session.landmarks:
            setattr(point, role, remap(getattr(point, role)))
            for repeat in point.repeats:
                setattr(repeat, role, remap(getattr(repeat, role)))
        for decoy in pair.session.decoys:
            if decoy.image == role:
                target = remap((decoy.point[0] + decoy.offset[0], decoy.point[1] + decoy.offset[1]))
                decoy.point = remap(decoy.point)
                decoy.offset = (target[0] - decoy.point[0], target[1] - decoy.point[1])
                decoy.clicked = remap(decoy.clicked) if decoy.clicked is not None else None
        mask = getattr(pair.session, f"{role}_mask")
        if mask is not None and mask.geometry == old:
            mask.geometry = geometry.model_copy()
            mask.calibration_source, mask.calibration_confirmed = "user", True
    image.geometry = geometry.model_copy()
    image.calibration_source, image.calibration_confirmed = "user", True
    return affected


def study_image_labels(study: ValidationStudy) -> dict[ImageKey, str]:
    """Return a short label per image, adding parent folders only where filenames repeat."""
    images = {image_key(entry.image): entry.image for entry in study.images}
    labels = {key: image_name(image) for key, image in images.items()}
    for depth in range(1, 4):
        repeated = {label for label in labels.values() if list(labels.values()).count(label) > 1}
        if not repeated:
            break
        for key, label in labels.items():
            if label in repeated:
                parents = Path(images[key].path).parts[-1 - depth : -1]
                labels[key] = "/".join((*parents, image_name(images[key])))
    return labels
