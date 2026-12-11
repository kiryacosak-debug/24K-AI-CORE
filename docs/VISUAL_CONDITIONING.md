# Visual conditioning contracts

24K represents character-reference features, pose keypoints, depth maps and edit
masks as separate typed inputs. Each input carries producer/revision/source
provenance and requires verified usage rights. The contracts reject malformed
shapes, non-finite values, unnormalized keypoints, ambiguous depth units and
overlapping edit/protected masks.

Identity vectors are reference-character conditioning features. They are not
a claim to identify a real person. The contracts do not include an encoder or
pretrained weights: a compatible feature extractor and a trained model branch
are still required. Pose/depth estimators are likewise external components
until separately selected, licensed and integrated.

Edit masks use 0 for protected pixels and 1/255 for editable pixels in the
existing preservation contract. The visual bundle uses explicit non-overlap
between edit and protected masks so a pixel cannot be both.
