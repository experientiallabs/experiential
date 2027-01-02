"""Freeze the image-output and 12-hour cache-write rates beside the other attempt rates."""

FROZEN_RATE_COLUMNS = (
    "image_output_rate",
    "long_context_image_output_rate",
    "cache_creation_12h_input_rate",
    "long_context_cache_creation_12h_input_rate",
)
"""Nano-USD per million tokens; attempts settled before this migration keep NULL."""

FROZEN_RATE_MIGRATION = tuple(
    f"ALTER TABLE gateway_attempts ADD COLUMN {column} INTEGER "
    f"CHECK ({column} IS NULL OR {column} >= 0)"
    for column in FROZEN_RATE_COLUMNS
)
