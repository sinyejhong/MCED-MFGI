"""
Radar feature schema helpers for dataset-specific point layouts.
"""

from dataclasses import dataclass
from typing import Optional, Union


@dataclass(frozen=True)
class RadarFeatureSchema:
    name: str
    raw_feature_names: tuple[str, ...]
    velocity_idx: int
    power_or_confidence_idx: int
    display_feature_name: str
    compensated_velocity_idx: Optional[int] = None
    range_idx: Optional[int] = None
    alpha_idx: Optional[int] = None
    beta_idx: Optional[int] = None
    output_feature_names: Optional[tuple[str, ...]] = None

    @property
    def num_raw_features(self) -> int:
        return len(self.raw_feature_names)

    @property
    def semantic_dim(self) -> int:
        return 11

    @property
    def semantic_start_idx(self) -> int:
        return self.num_raw_features

    @property
    def output_dim(self) -> int:
        return self.num_raw_features + self.semantic_dim

    def get_velocity_idx(self, use_v_r_comp: bool = False) -> int:
        if use_v_r_comp and self.compensated_velocity_idx is not None:
            return self.compensated_velocity_idx
        return self.velocity_idx


VOD_FEATURE_SCHEMA = RadarFeatureSchema(
    name="vod",
    raw_feature_names=("x", "y", "z", "rcs", "v_r", "v_r_compensated", "time"),
    velocity_idx=4,
    compensated_velocity_idx=5,
    power_or_confidence_idx=3,
    range_idx=None,
    alpha_idx=None,
    beta_idx=None,
    display_feature_name="RCS (dBsm)",
    output_feature_names=(
        "x", "y", "z", "rcs", "v_r", "v_r_compensated", "time",
        "one_hot_0", "one_hot_1", "one_hot_2", "one_hot_3", "one_hot_4",
        "one_hot_5", "one_hot_6", "one_hot_7", "one_hot_8", "one_hot_9",
        "score",
    ),
)

TJ4D_FEATURE_SCHEMA = RadarFeatureSchema(
    name="tj4d",
    raw_feature_names=("x", "y", "z", "v_r", "range", "power", "alpha", "beta"),
    velocity_idx=3,
    compensated_velocity_idx=None,
    power_or_confidence_idx=5,
    range_idx=4,
    alpha_idx=6,
    beta_idx=7,
    display_feature_name="Power",
    output_feature_names=(
        "x", "y", "z", "v_r", "range", "power", "alpha", "beta",
        "one_hot_0", "one_hot_1", "one_hot_2", "one_hot_3", "one_hot_4",
        "one_hot_5", "one_hot_6", "one_hot_7", "one_hot_8", "one_hot_9",
        "score",
    ),
)


FEATURE_SCHEMAS = {
    VOD_FEATURE_SCHEMA.name: VOD_FEATURE_SCHEMA,
    TJ4D_FEATURE_SCHEMA.name: TJ4D_FEATURE_SCHEMA,
}


def get_feature_schema(
    schema: Union[str, RadarFeatureSchema, None] = None,
) -> RadarFeatureSchema:
    if isinstance(schema, RadarFeatureSchema):
        return schema
    if schema is None:
        return VOD_FEATURE_SCHEMA
    key = str(schema).strip().lower()
    if key not in FEATURE_SCHEMAS:
        raise ValueError(
            f"Unknown radar feature schema: {schema}. "
            f"Available: {sorted(FEATURE_SCHEMAS.keys())}"
        )
    return FEATURE_SCHEMAS[key]
