"""Point-in-time feature compilation, offline DuckDB ASOF store, and online stores."""

from rfd_engine.features.compiler import (
    CompiledOfflinePlan,
    CompiledOnlinePlan,
    PointInTimeFeatureCompiler,
)
from rfd_engine.features.offline_store import OfflineDuckDbStore, feature_vector_to_decimal_map
from rfd_engine.features.online_store import (
    InMemoryOnlineStore,
    OnlineFeatureRecord,
    OnlineFeatureStore,
    OnlineStoreUnavailableError,
    RedisClientProtocol,
    RedisOnlineStore,
    StaleFeatureError,
)
from rfd_engine.features.parity_auditor import (
    ParityAuditReport,
    ParityMismatch,
    ParityViolationError,
    SkewParityAuditor,
)
from rfd_engine.features.reducers import (
    FeatureVector,
    TemporalLeakageViolationError,
    assert_no_future_leakage,
    compute_point_in_time_vector,
)

__all__ = [
    "CompiledOfflinePlan",
    "CompiledOnlinePlan",
    "FeatureVector",
    "InMemoryOnlineStore",
    "OfflineDuckDbStore",
    "OnlineFeatureRecord",
    "OnlineFeatureStore",
    "OnlineStoreUnavailableError",
    "ParityAuditReport",
    "ParityMismatch",
    "ParityViolationError",
    "PointInTimeFeatureCompiler",
    "RedisClientProtocol",
    "RedisOnlineStore",
    "SkewParityAuditor",
    "StaleFeatureError",
    "TemporalLeakageViolationError",
    "assert_no_future_leakage",
    "compute_point_in_time_vector",
    "feature_vector_to_decimal_map",
]
