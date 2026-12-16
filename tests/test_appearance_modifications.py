import pytest

from core24k.appearance.modifications import (
    AppearanceAttribute, AppearancePolicy, AttributeKind, AttributeState,
    compare_attribute_inventory, validate_attribute_request,
)


def test_sierra_style_lower_lip_piercing_can_be_registered_as_identity_marker():
    lip = AppearanceAttribute(
        "sierra-lower-lip", AttributeKind.PIERCING, AttributeState.PRESERVE,
        "lower_lip", design="small silver labret", material="silver",
        reference_anchor="face-reference-01", is_identity_marker=True,
    )
    policy = AppearancePolicy(identity_marker_ids=("sierra-lower-lip",))
    result = validate_attribute_request((lip,), policy=policy)
    assert result.accepted
    assert not result.failures


def test_tongue_and_eyebrow_piercings_are_supported_as_user_requests():
    tongue = AppearanceAttribute(
        "tongue-01", AttributeKind.PIERCING, AttributeState.ADD,
        "tongue", design="small steel barbell",
    )
    brow = AppearanceAttribute(
        "brow-01", AttributeKind.PIERCING, AttributeState.ADD,
        "right_eyebrow", design="curved titanium barbell",
    )
    assert validate_attribute_request((tongue, brow)).accepted


def test_tattoos_are_available_for_general_users_but_can_be_disabled_per_preset():
    tattoo = AppearanceAttribute(
        "user-tattoo-01", AttributeKind.TATTOO, AttributeState.ADD,
        "left_forearm", design="user-supplied floral linework",
        user_owned_reference=True,
    )
    assert validate_attribute_request((tattoo,)).accepted
    locked_character = AppearancePolicy(allow_tattoos=False)
    result = validate_attribute_request((tattoo,), policy=locked_character)
    assert not result.accepted
    assert "tattoos disabled" in result.failures[0]


def test_add_requires_design_and_duplicate_ids_are_rejected():
    incomplete = AppearanceAttribute(
        "ear-01", AttributeKind.JEWELRY, AttributeState.ADD, "left_ear_lobe"
    )
    result = validate_attribute_request((incomplete, incomplete))
    assert not result.accepted
    assert any("design details" in failure for failure in result.failures)
    assert any("duplicate" in failure for failure in result.failures)


def test_preserved_identity_marker_is_compared_to_observed_inventory():
    expected = AppearanceAttribute(
        "sierra-lower-lip", AttributeKind.PIERCING, AttributeState.PRESERVE,
        "lower_lip", design="small silver labret", reference_anchor="face-ref",
        is_identity_marker=True,
    )
    changed = AppearanceAttribute(
        "sierra-lower-lip", AttributeKind.PIERCING, AttributeState.PRESERVE,
        "upper_lip", design="large hoop", confidence=.99,
    )
    report = compare_attribute_inventory((expected,), (changed,))
    assert not report.accepted
    assert "preserved appearance attribute changed: sierra-lower-lip" in report.failures


def test_missing_low_confidence_observation_is_not_claimed_as_absent():
    expected = AppearanceAttribute(
        "tattoo-01", AttributeKind.TATTOO, AttributeState.PRESERVE,
        "right_shoulder", design="small geometric mark", reference_anchor="ref",
        user_owned_reference=True,
    )
    report = compare_attribute_inventory((expected,), ())
    assert report.accepted
    assert report.warnings
    assert "not observed" in report.warnings[0]


def test_identity_tattoo_requires_user_owned_reference():
    with pytest.raises(ValueError):
        AppearanceAttribute(
            "tattoo-id", AttributeKind.TATTOO, AttributeState.PRESERVE,
            "left_arm", design="script", is_identity_marker=True,
        )
