"""Pairing of study images and transfer of evidence between pairs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from image2image.models.validation import (
    ImageGeometry,
    LandmarkRepeat,
    MaskCorrespondence,
    StudyImage,
    ValidationCandidate,
    ValidationDecoy,
    ValidationImage,
    ValidationLandmark,
    ValidationPair,
    ValidationSession,
    ValidationStudy,
    image_key,
)
from image2image.utils.validation import load_validation_study, save_validation_study
from image2image.utils.validation_pairs import (
    complete_study_pairs,
    find_pair,
    is_analyzable,
    pair_keys,
    pair_status,
    registered_moving_keys,
    reusable_points,
    set_image_geometry,
    study_image_labels,
    swap_session,
    used_pairs,
)


def make_image(path: str, spacing: float = 2) -> ValidationImage:
    return ValidationImage(path=path, geometry=ImageGeometry(shape=(100, 100), spacing=(spacing, spacing)))


def make_study(*groups: str) -> ValidationStudy:
    """Create a study with one image per group name, listing its pairs."""
    study = ValidationStudy(
        images=[StudyImage(image=make_image(f"/data/image-{i}.tiff"), group=group) for i, group in enumerate(groups)]
    )
    complete_study_pairs(study)
    return study


def register(pair: ValidationPair) -> None:
    pair.session.candidates = [ValidationCandidate(name="registration", kind="register", path="/data/a.i2r.json")]


def annotate(session: ValidationSession) -> None:
    session.landmarks = [
        ValidationLandmark(
            id="a", fixed=(10, 20), moving=(30, 40), repeats=[LandmarkRepeat(fixed=(11, 21), moving=(31, 41))]
        ),
        ValidationLandmark(id="b", fixed=(12, 22), moving=(32, 42), source="automatic"),
        ValidationLandmark(id="c", fixed=(14, 24), moving=(34, 44), enabled=False),
    ]
    session.decoys = [ValidationDecoy(image="fixed", point=(50, 60), offset=(4, 6), clicked=(54, 66))]
    session.fixed_mask, session.moving_mask = make_image("/data/fixed-mask.tiff"), make_image("/data/moving-mask.tiff")
    session.mask_pairs = [MaskCorrespondence(name="tissue", fixed_label=1, moving_label=2)]


def test_every_pair_is_listed_once_unless_images_share_a_group() -> None:
    assert len(make_study(*[""] * 7).pairs) == 21
    study = make_study(*["slide 1"] * 3, *["slide 2"] * 4)
    assert len(study.pairs) == 12
    assert len({frozenset(pair_keys(pair)) for pair in study.pairs}) == 12
    study.images[0].group = ""
    complete_study_pairs(study)
    assert len(study.pairs) == 14  # An image without a group is paired with every image.


def test_an_image_cannot_be_paired_with_itself() -> None:
    image = make_image("/data/a.tiff")
    with pytest.raises(ValueError, match="compared with itself"):
        ValidationStudy(pairs=[ValidationPair(session=ValidationSession(fixed=image, moving=image))])
    with pytest.raises(ValueError, match="only once"):
        ValidationStudy(images=[StudyImage(image=image), StudyImage(image=image.model_copy(deep=True))])


def test_regrouping_keeps_annotated_and_requested_pairs() -> None:
    study = make_study("", "", "", "")
    annotated, kept = study.pairs[0], study.pairs[1]
    annotate(annotated.session)
    for entry in study.images:
        entry.group = "same slide"
    complete_study_pairs(study, {kept.id})
    assert study.pairs == [annotated, kept] and study.pairs[0] is annotated


def test_incomplete_pair_is_filled_with_its_mask() -> None:
    study = make_study("")
    placeholder = study.pairs[0]
    placeholder.session.fixed_mask = make_image("/data/mask.tiff")
    study.images = [*study.images, StudyImage(image=make_image("/data/second.tiff"))]
    complete_study_pairs(study)
    assert study.pairs == [placeholder] and None not in pair_keys(placeholder)
    assert placeholder.session.fixed_mask is not None


def test_swapping_twice_restores_annotations() -> None:
    session = make_study("", "").pairs[0].session
    annotate(session)
    original = session.model_copy(deep=True)
    swap_session(session)
    assert session.fixed == original.moving and session.fixed_mask == original.moving_mask
    assert session.landmarks[0].fixed == (30, 40) and session.landmarks[0].repeats[0].moving == (11, 21)
    assert session.decoys[0].image == "moving" and session.mask_pairs[0].fixed_label == 2
    swap_session(session)
    assert session == original


def test_registration_applies_only_to_its_own_pair_and_direction() -> None:
    study = make_study("", "", "", "")
    pair = study.pairs[0]
    fixed, moving = pair_keys(pair)
    register(pair)
    keys = registered_moving_keys(study)
    statuses = {frozenset(pair_keys(p)): pair_status(p, keys) for p in study.pairs}
    assert statuses.pop(frozenset((fixed, moving))) == "registered"
    assert all(status == ("unregistered" if moving in images else "aligned") for images, status in statuses.items())
    with pytest.raises(ValueError, match="direction of its registration"):
        swap_session(pair.session)
    other = next(p for p in study.pairs if p is not pair and moving in pair_keys(p))
    annotate(other.session)
    assert not is_analyzable(other, pair_status(other, keys))
    other.session.candidates = [ValidationCandidate(name="Already aligned images", kind="aligned", path="")]
    assert pair_status(other, keys) == "aligned" and is_analyzable(other, "aligned")
    untouched = next(p for p in study.pairs if pair_status(p, keys) == "aligned" and p is not other)
    assert not is_analyzable(untouched, "aligned")


def test_untouched_pairs_are_recreated_and_directions_survive_saving(tmp_path: Path) -> None:
    study = make_study("", "", "")
    annotate(study.pairs[0].session)
    swap_session(study.pairs[1].session)
    assert used_pairs(study) == study.pairs[:2]
    loaded, _changes = load_validation_study(save_validation_study(tmp_path / "study", study))
    assert len(loaded.pairs) == 2 and len(study.pairs) == 3
    complete_study_pairs(loaded)
    assert [pair_keys(pair) for pair in loaded.pairs] == [pair_keys(pair) for pair in study.pairs]
    assert loaded.pairs[0] == study.pairs[0]


def test_reusable_points_use_the_shared_image_in_either_role() -> None:
    study = make_study("", "", "")
    first, second, third = (image_key(entry.image) for entry in study.images)
    source = find_pair(study, first, second)
    annotate(source.session)
    [shared_fixed] = reusable_points(study, find_pair(study, first, third))
    assert shared_fixed.role == "fixed" and [(p.id, xy) for p, xy in shared_fixed.points] == [("a", (10, 20))]
    target = find_pair(study, second, third)
    [shared_moving] = reusable_points(study, target)
    assert shared_moving.role == "fixed" and shared_moving.points[0][1] == (30, 40)
    swap_session(target.session)
    assert reusable_points(study, target)[0].role == "moving"
    target.session.landmarks = [ValidationLandmark(id="a", fixed=(1, 1), moving=(30, 40))]
    assert reusable_points(study, target) == []


def test_recalibration_keeps_annotations_on_their_pixels_in_every_pair() -> None:
    study = make_study("", "", "")
    image = study.images[1].image
    for pair in study.pairs:
        annotate(pair.session)
    before = study.model_copy(deep=True)
    geometry = ImageGeometry(shape=(100, 100), spacing=(4, 8), origin=(1, 2))
    affected = set_image_geometry(study, image, geometry)
    assert affected == [pair.id for pair in study.pairs if image_key(image) in pair_keys(pair)] and len(affected) == 2

    def expected(xy: tuple[float, float]) -> np.ndarray:
        return np.array(xy) / 2 * (4, 8) + (1, 2)

    for old, new in zip(before.pairs, study.pairs, strict=True):
        if new.id not in affected:
            assert new == old
            continue
        role = "fixed" if new.session.fixed is image else "moving"
        other = "moving" if role == "fixed" else "fixed"
        for a, b in zip(old.session.landmarks, new.session.landmarks, strict=True):
            np.testing.assert_allclose(getattr(b, role), expected(getattr(a, role)))
            assert getattr(b, other) == getattr(a, other)
        np.testing.assert_allclose(
            getattr(new.session.landmarks[0].repeats[0], role),
            expected(getattr(old.session.landmarks[0].repeats[0], role)),
        )
        if role == "fixed":
            np.testing.assert_allclose(new.session.decoys[0].clicked, expected((54, 66)))
        assert getattr(new.session, f"{role}_mask").geometry == geometry
        assert getattr(new.session, f"{other}_mask") == getattr(old.session, f"{other}_mask")


def test_labels_add_folders_only_for_repeated_names() -> None:
    paths = ["/data/s1/image.tiff", "/data/s2/image.tiff", "/data/s2/other.tiff"]
    study = ValidationStudy(images=[StudyImage(image=make_image(path)) for path in paths])
    assert list(study_image_labels(study).values()) == ["s1/image.tiff", "s2/image.tiff", "other.tiff"]
