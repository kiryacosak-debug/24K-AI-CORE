# Appearance Attributes

This subsystem separates character identity markers from user-editable styling.

## Attribute classes

- `PIERCING`: lip, tongue, eyebrow, nostril, septum, ear cartilage/lobe, navel and custom locations.
- `TATTOO`: arbitrary user-defined body locations and designs.
- `JEWELRY`: necklaces, chains, earrings, rings, bracelets and watches.
- `REMOVABLE_ACCESSORY`: other removable appearance items.
- `SCAR`: stable marks such as a character's eyebrow slit.

Each attribute has an explicit state: `PRESERVE`, `ADD`, `REMOVE`, `MODIFY` or `IGNORE`.
A prompt must not silently erase a preserved marker or add an unrequested tattoo.

## Character policies

A character profile can lock selected identity markers and disable classes of
changes. Example policy for the 24K Sierra preset:

- preserve the existing lower-lip piercing;
- preserve the eyebrow slit as a scar/mark, not as a piercing;
- do not inherit or generate tattoos;
- permit separately requested removable jewelry only when it does not conflict
  with the character's locked appearance.

The general user system keeps tattoos enabled. A no-tattoo rule belongs to a
specific character profile, not to the global engine.

## Generation and editing contract

1. Build an attribute inventory from user references and explicit prompt changes.
2. Resolve conflicts between identity locks and requested changes before sampling.
3. Pass location, design, material, color, scale and reference anchors to the
   conditioning layer.
4. Use localized masks for additions/removals/edits; protect unrelated pixels.
5. Run a detector/segmenter and compare observed attributes against the requested
   inventory after generation.
6. Reject or repair missing, duplicated, misplaced or changed protected markers.

The current code provides typed contracts and reference-relative inventory checks.
It does **not** yet detect piercings/tattoos/jewelry from RGB, create segmentation
masks, or render these attributes. Those require licensed visual models and
real-image validation. Low-confidence detection is treated as uncertainty, not
proof that a marker is absent.

## Privacy and rights

Only use references the user is authorized to process. Tattoos are treated as
user-controlled design content; do not copy a third party's distinctive tattoo
artwork without permission. Do not infer sensitive personal traits from body art.
