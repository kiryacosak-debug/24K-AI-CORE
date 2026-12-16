# Masked latent editing and pixel lock

The sampler supports source latents plus a binary edit mask. At every Euler step, protected latent cells follow the source-image noising trajectory while editable cells follow the generated flow. The image pipeline encodes the source through the selected VAE, downsamples the edit mask to latent resolution, decodes the result, then composites the original source pixels back wherever the mask is zero. This final pixel composite guarantees exact preservation outside the edit mask, independent of VAE reconstruction error.

Mask convention: 1 means editable; 0 means protected. The source tensor must match the VAE input range and image dimensions. This is a masked latent edit path, not yet an automatic segmentation or mask-generation system. Soft masks are deliberately rejected for exact pixel-lock semantics.
