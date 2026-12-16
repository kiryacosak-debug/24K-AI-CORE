# Third-party notices and model governance

No third-party model weights, datasets, or external API services are bundled by this repository.

Before integrating any component, record and review each layer independently:

| Layer | Required review |
|---|---|
| Source code | Exact repository, commit/tag, code license, modifications |
| Generator checkpoint | Exact model card, weight license, commercial-use terms |
| Text encoder | Weight license, access terms, attribution |
| VAE / decoder | Weight license and compatibility |
| Identity model | Model-weight license, biometric restrictions, training-data provenance |
| Pose / segmentation / depth model | Code and weight licenses separately |
| Dataset | Source, consent/provenance, license, privacy and redistribution terms |
| Runtime dependency | License, security posture, supported hardware |

A code repository with an Apache-2.0 or MIT license does **not** make its checkpoints, datasets, or dependencies permissively licensed. Non-commercial, research-only, region-restricted, or unclear components must remain disabled until written permission or a suitable alternative is obtained.

Do not use model or dataset licenses as a substitute for privacy, consent, or platform-policy review.
