-- Extend the private asset catalog to include native image/video outputs.
-- Existing reference assets remain unchanged and tenant-scoped.
BEGIN;

ALTER TABLE core_profile_assets
    DROP CONSTRAINT IF EXISTS core_profile_assets_asset_kind_check;

ALTER TABLE core_profile_assets
    ADD CONSTRAINT core_profile_assets_asset_kind_check
    CHECK (asset_kind IN (
        'face_reference', 'pose_reference', 'body_reference', 'other',
        'native_image', 'native_video'
    ));

COMMIT;
