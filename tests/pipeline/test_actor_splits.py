from pathlib import Path

import pandas as pd
import pytest
from q1_pipeline import subset_builder


@pytest.fixture
def pool(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    feasible = pd.DataFrame(
        {
            "name": ["wave_1", "wave_2", "walk_1", "walk_2"],
            "actor_id": ["A001", "A002", "A003", "A004"],
            "motion_group": [
                "companion_gesture",
                "companion_gesture",
                "locomotion",
                "locomotion",
            ],
            "content_name": ["wave", "wave", "walk", "walk"],
            "quality_score": [99, 98, 97, 96],
            "review_required": [False] * 4,
            "max_arm_delta_deg": [0] * 4,
            "after50hz_max_arm_vel_rads": [0] * 4,
            "npz_50hz_path": [str(tmp_path / f"{index}.npz") for index in range(4)],
        }
    )
    monkeypatch.setattr(
        subset_builder,
        "apply_hardware_gates",
        lambda *_: (feasible, feasible.iloc[:0]),
    )
    return tmp_path


def _actors(frame: pd.DataFrame, split: str) -> set[str]:
    return set(frame.loc[frame["split"].eq(split), "actor_id"])


def test_companion_inherits_full_actor_splits(pool: Path) -> None:
    for seed in range(4):
        cfg = subset_builder.SubsetConfig(val_ratio=0.5, seed=seed)
        sets = subset_builder.build_subsets(pool, pool / f"output_{seed}", cfg)
        full, companion = sets["full"], sets["companion"]

        assert _actors(companion, "val") <= _actors(full, "val")
        assert _actors(companion, "train") <= _actors(full, "train")
        assert not _actors(companion, "val").intersection(_actors(full, "train"))
        for split in ("train", "val"):
            listing = pool / f"output_{seed}" / f"companion_{split}.txt"
            assert all(not Path(line).is_absolute() for line in listing.read_text().splitlines())


def test_lock_validation_actors_excludes_all_their_motions_from_training(pool: Path) -> None:
    manifest = pool / "previous.csv"
    manifest.write_text("actor_uid,split\nA001,train\nA002,val\nA004,val\n", encoding="utf-8")

    cfg = subset_builder.SubsetConfig(val_ratio=0, lock_val_manifest=manifest)
    sets = subset_builder.build_subsets(pool, pool / "locked", cfg)

    assert _actors(sets["full"], "val") == {"A002", "A004"}
    assert _actors(sets["full"], "train") == {"A001", "A003"}
    assert _actors(sets["companion"], "val") == {"A002"}
    assert _actors(sets["companion"], "train") == {"A001", "A003"}


def test_lock_validation_actors_rejects_unknown_actor(pool: Path) -> None:
    manifest = pool / "previous.csv"
    manifest.write_text("actor_id,split\nA999,val\n", encoding="utf-8")
    cfg = subset_builder.SubsetConfig(lock_val_manifest=manifest)

    with pytest.raises(ValueError, match="A999"):
        subset_builder.build_subsets(pool, pool / "locked", cfg)
