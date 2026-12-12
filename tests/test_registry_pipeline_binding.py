from types import SimpleNamespace
import pytest

from core24k.registry.models import validate_engine_pipeline_binding


def stack():
    model = object()
    autoencoder = object()
    text_encoder = object()
    compatibility = object()
    pipeline = SimpleNamespace(
        model=model,
        autoencoder=autoencoder,
        text_encoder=text_encoder,
        compatibility=compatibility,
    )
    engine = SimpleNamespace(pipeline=pipeline)
    return engine, model, autoencoder, text_encoder, compatibility


def test_engine_must_wrap_exact_validated_stack():
    engine, model, autoencoder, text_encoder, compatibility = stack()
    validate_engine_pipeline_binding(
        engine,
        model=model,
        autoencoder=autoencoder,
        text_encoder=text_encoder,
        compatibility=compatibility,
    )


@pytest.mark.parametrize("field", ["model", "autoencoder", "text_encoder"])
def test_engine_cannot_wrap_different_component_instance(field):
    engine, model, autoencoder, text_encoder, compatibility = stack()
    expected = {
        "model": model,
        "autoencoder": autoencoder,
        "text_encoder": text_encoder,
    }
    expected[field] = object()
    with pytest.raises(ValueError, match="not bound"):
        validate_engine_pipeline_binding(
            engine,
            model=expected["model"],
            autoencoder=expected["autoencoder"],
            text_encoder=expected["text_encoder"],
            compatibility=compatibility,
        )


def test_engine_must_expose_pipeline():
    _, model, autoencoder, text_encoder, compatibility = stack()
    with pytest.raises(ValueError, match="expose its loaded pipeline"):
        validate_engine_pipeline_binding(
            object(),
            model=model,
            autoencoder=autoencoder,
            text_encoder=text_encoder,
            compatibility=compatibility,
        )


def test_engine_pipeline_must_use_same_compatibility_contract():
    engine, model, autoencoder, text_encoder, _ = stack()
    with pytest.raises(ValueError, match="compatibility contract"):
        validate_engine_pipeline_binding(
            engine,
            model=model,
            autoencoder=autoencoder,
            text_encoder=text_encoder,
            compatibility=object(),
        )
