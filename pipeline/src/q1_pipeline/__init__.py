"""Q1 motion pipeline public API, loaded on demand."""

from importlib import import_module

_EXPORT_MODULES = {
    "CleanConfig": "arm_cleaner",
    "CleanReport": "arm_cleaner",
    "clean_single_motion": "arm_cleaner",
    "run_batch_clean": "arm_cleaner",
    "Q1_CANONICAL_JOINTS": "exporter",
    "assign_actor_splits": "exporter",
    "export_batch_to_supermimic": "exporter",
    "resample_qpos_slerp": "exporter",
    "verify_supermimic_npz": "exporter",
    "Q1ModelHelper": "geometry",
    "resolve_collision_xml": "geometry",
    "resolve_mc_xml": "geometry",
    "ClipMetrics": "screening",
    "DEFAULT_PROP_KEYWORDS": "screening",
    "ScreenConfig": "screening",
    "evaluate_clip": "screening",
    "match_prop_keyword": "screening",
    "run_screening": "screening",
    "SubsetConfig": "subset_builder",
    "build_subsets": "subset_builder",
    "classify_motion_group": "subset_builder",
}

__all__ = sorted(_EXPORT_MODULES)


def __getattr__(name: str):
    if name not in _EXPORT_MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(f"q1_pipeline.{_EXPORT_MODULES[name]}")
    value = getattr(module, name)
    globals()[name] = value
    return value
