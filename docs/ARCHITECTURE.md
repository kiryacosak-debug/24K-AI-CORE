# 24K AI CORE — Architecture

## Control plane versus inference plane
The control plane owns request validation, model registry, license governance, scheduling, job state, storage policy, and result metadata. It can run on a lightweight web/API host.

The inference plane owns model weights, GPU memory, VAE encode/decode, denoising/flow steps, video temporal attention, and image/video artifact creation. It must run on hardware supported by the selected model. A serverless web host is not a substitute for a GPU inference node.

## Request flow
1. Validate task, dimensions, references, and video parameters.
2. Resolve a compatible engine from the registry.
3. Evaluate code, checkpoint, text encoder, VAE, identity components, and dependencies separately.
4. Check device, RAM, VRAM, and model-specific constraints.
5. Build conditioning: prompt, face identity, body geometry, pose/motion, scene, and edit mask.
6. Run the selected generation engine.
7. Evaluate outputs using separate identity, anatomy, prompt alignment, realism, and composition dimensions.
8. Reject hard failures; Pareto-rank remaining candidates.
9. Store outputs and metadata under explicit retention rules. Never silently update canonical identity references.

## Character identity
Identity is a protected reference bank, not a prompt paragraph alone. It should support multiple views and quality labels. Face identity and body geometry are separate channels. A candidate frame must pass identity validation before it can be proposed as a new canonical reference; automatic mutation is prohibited.

Face embeddings are similarity signals, not proof of identity. Body ratios estimated from a single 2D image are perspective-dependent estimates, not exact measurements.

## Conditioning separation
- Face identity: facial structure and stable appearance.
- Body geometry: proportions and skeletal/landmark consistency.
- Pose/motion: target keypoints, trajectories, hands, and expression.
- Scene: lighting, camera, environment, composition.
- Edit preservation: protected pixels/regions and explicit masks.

A high face score must not hide a body/anatomy failure.

## Candidate research directions
SDXL is a mature conditioning prototype; SANA is an efficient DiT/linear-attention research direction; FLUX.2 Klein and Lumina are unified generation/editing architecture references. IP-Adapter, InstantID/PhotoMaker, ControlNet/DWPose, Wan-family and SANA-video are research candidates only. Exact checkpoint and dependency licenses must be reviewed independently.

Runtime optimization reduces compute cost but does not create free compute. These candidates are not integrated engines in this release.
