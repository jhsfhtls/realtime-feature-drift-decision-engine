"""Single-spec declarative PointInTimeFeatureCompiler for offline and online stores."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from rfd_engine.shield.contracts import FeatureDefinition, FeatureViewSpec, load_feature_view_spec


@dataclass(frozen=True)
class CompiledOfflinePlan:
    """Compiled DuckDB ASOF SQL query plan derived from FeatureViewSpec."""

    view_name: str
    sql: str
    feature_names: tuple[str, ...]
    max_window_seconds: int


@dataclass(frozen=True)
class CompiledOnlinePlan:
    """Compiled online materialization metadata derived from FeatureViewSpec."""

    view_name: str
    entity_key: str
    ttl_seconds: int
    max_window_seconds: int
    feature_names: tuple[str, ...]


def _compile_feature_sql_expr(feature: FeatureDefinition) -> list[str]:
    win = feature.window_seconds
    cond = f"e.event_ts > o.decision_ts - INTERVAL {win} SECOND AND e.event_ts <= o.decision_ts"
    if feature.aggregation == "count":
        return [f"COUNT(CASE WHEN {cond} THEN 1 END) AS {feature.name}"]
    if feature.aggregation == "count_distinct":
        col = feature.source_field
        return [f"COUNT(DISTINCT CASE WHEN {cond} THEN e.{col} END) AS {feature.name}"]
    if feature.aggregation == "sum_decimal":
        return [
            f"CAST(COALESCE(SUM(CASE WHEN {cond} THEN e.{feature.source_field} END), 0) "
            f"AS DECIMAL(18, 4)) AS {feature.name}"
        ]
    if feature.aggregation == "avg_decimal":
        return [
            f"CAST(COALESCE(SUM(CASE WHEN {cond} THEN e.{feature.source_field} END), 0) "
            f"AS DECIMAL(18, 4)) AS {feature.name}__sum",
            f"COUNT(CASE WHEN {cond} THEN 1 END) AS {feature.name}__cnt",
        ]
    raise ValueError(f"Unsupported aggregation type: {feature.aggregation}")


class PointInTimeFeatureCompiler:
    """Compiles a single FeatureViewSpec YAML contract into Offline ASOF SQL and Online plans."""

    def __init__(self, spec: FeatureViewSpec) -> None:
        if spec.point_in_time_policy != "strict_lte":
            raise ValueError("PointInTimeFeatureCompiler requires strict_lte policy.")
        if spec.rounding_mode != "ROUND_HALF_EVEN":
            raise ValueError("PointInTimeFeatureCompiler requires ROUND_HALF_EVEN rounding.")
        self._spec = spec

    @classmethod
    def from_yaml(cls, path: Path) -> PointInTimeFeatureCompiler:
        """Load FeatureViewSpec from YAML and construct a compiler instance."""
        return cls(load_feature_view_spec(path))

    @property
    def spec(self) -> FeatureViewSpec:
        """Return the underlying immutable FeatureViewSpec."""
        return self._spec

    def compile_offline_sql(self) -> CompiledOfflinePlan:
        """Compile DuckDB ASOF JOIN SQL enforcing strict event_ts <= decision_ts."""
        max_win = max(feat.window_seconds for feat in self._spec.features)
        agg_exprs: list[str] = []
        select_cols: list[str] = []
        for feat in self._spec.features:
            agg_exprs.extend(_compile_feature_sql_expr(feat))
            if feat.aggregation == "avg_decimal":
                select_cols.append(f"w.{feat.name}__sum")
                select_cols.append(f"w.{feat.name}__cnt")
            else:
                select_cols.append(f"w.{feat.name}")

        agg_block = ",\n        ".join(agg_exprs)
        select_block = ",\n    ".join(select_cols)
        sql = f"""
WITH obs_indexed AS (
    SELECT obs_idx, entity_id, decision_ts
    FROM observations
),
asof_last AS (
    SELECT
        o.obs_idx,
        o.entity_id,
        o.decision_ts,
        le.event_ts AS last_event_ts
    FROM obs_indexed AS o
    ASOF LEFT JOIN events AS le
      ON o.entity_id = le.entity_id AND o.decision_ts >= le.event_ts
),
window_aggs AS (
    SELECT
        o.obs_idx,
        {agg_block}
    FROM obs_indexed AS o
    LEFT JOIN events AS e
      ON e.entity_id = o.entity_id
     AND e.event_ts <= o.decision_ts
     AND e.event_ts > o.decision_ts - INTERVAL {max_win} SECOND
    GROUP BY o.obs_idx
)
SELECT
    a.obs_idx,
    a.entity_id,
    a.decision_ts,
    a.last_event_ts,
    {select_block}
FROM asof_last AS a
JOIN window_aggs AS w ON a.obs_idx = w.obs_idx
ORDER BY a.obs_idx ASC
""".strip()
        return CompiledOfflinePlan(
            view_name=self._spec.view_name,
            sql=sql,
            feature_names=tuple(feat.name for feat in self._spec.features),
            max_window_seconds=max_win,
        )

    def compile_online_plan(self) -> CompiledOnlinePlan:
        """Compile online materialization parameters from the declarative contract."""
        max_win = max(feat.window_seconds for feat in self._spec.features)
        return CompiledOnlinePlan(
            view_name=self._spec.view_name,
            entity_key=self._spec.entity_key,
            ttl_seconds=self._spec.ttl_seconds,
            max_window_seconds=max_win,
            feature_names=tuple(feat.name for feat in self._spec.features),
        )
