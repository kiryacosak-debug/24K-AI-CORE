import torch
from core24k.models.multimodal_system import NativeMultimodalSystem

def tiny():
    return NativeMultimodalSystem(vocab_size=64, latent_channels=4, context_dim=32,
        text_width=32, text_depth=1, text_heads=4, image_width=32, image_depth=1,
        image_heads=4, video_width=32, video_depth=1, video_heads=4,
        cognitive_depth=1, cognitive_heads=4, num_actions=3,
        max_sequence_length=32, vae_base_channels=8, pad_token_id=0)

def test_generation_models_share_text_and_vae_parameters():
    model=tiny()
    assert model.image_generator.text_encoder is model.video_generator.text_encoder
    assert model.image_generator.autoencoder is model.video_generator.autoencoder

def test_native_cognition_understands_image_and_temporal_video():
    model=tiny()
    ids=torch.randint(1,64,(1,5))
    image=model.understand_image(ids,torch.rand(1,3,32,32))
    video=model.understand_video(ids,torch.rand(1,2,3,32,32))
    assert image.token_logits.shape==(1,5,64)
    assert video.token_logits.shape==(1,5,64)

def test_generated_image_returns_to_cognitive_perception():
    model=tiny()
    result=model.generate_and_understand_image(torch.randint(1,64,(1,5)),
        height=32,width=32,steps=1,generator=torch.Generator().manual_seed(7))
    assert result.generated.shape==(1,3,32,32)
    assert result.cognition.token_logits.shape==(1,5,64)
