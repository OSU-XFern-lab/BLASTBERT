from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from .hybrid import weighted_support
from .taxonomy import TAXONOMIC_RANKS, UNKNOWN, clean_label
from .types import RankedGenome
from .utils.io import read_json, write_json


def _available_ranks(reference_taxonomy: Mapping[str, Mapping[str, str]]) -> set[str]:
    return {
        rank
        for path in reference_taxonomy.values()
        for rank in TAXONOMIC_RANKS
        if clean_label(path.get(rank)) != UNKNOWN
    }


@dataclass(frozen=True)
class Calibrator:
    kind: str
    constant: float | None = None
    x: tuple[float, ...] = ()
    y: tuple[float, ...] = ()

    def predict(self, values: Sequence[float]) -> np.ndarray:
        values_array = np.asarray(values, dtype=float)
        if self.kind == "constant":
            return np.full(values_array.shape, float(self.constant), dtype=float)
        return np.interp(values_array, self.x, self.y, left=self.y[0], right=self.y[-1])

    def to_dict(self) -> dict:
        return {"kind": self.kind, "constant": self.constant, "x": list(self.x), "y": list(self.y)}

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> "Calibrator":
        return cls(
            kind=str(value["kind"]),
            constant=float(value["constant"]) if value.get("constant") is not None else None,
            x=tuple(float(item) for item in value.get("x", [])),
            y=tuple(float(item) for item in value.get("y", [])),
        )


def _fit_calibrator(x: Sequence[float], y: Sequence[int]) -> Calibrator:
    from sklearn.isotonic import IsotonicRegression

    x_array, y_array = np.asarray(x, dtype=float), np.asarray(y, dtype=int)
    if len(y_array) == 0:
        return Calibrator("constant", 0.5)
    if len(np.unique(y_array)) < 2:
        return Calibrator("constant", (float(y_array.sum()) + 0.5) / (len(y_array) + 1.0))
    model = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(x_array, y_array)
    return Calibrator(
        "isotonic",
        x=tuple(float(value) for value in model.X_thresholds_),
        y=tuple(float(value) for value in model.y_thresholds_),
    )


class ConfidenceModel:
    """Two-stage species-split isotonic model from the confidence experiment."""

    def __init__(
        self,
        first_stage: Mapping[str, Calibrator],
        second_stage: Mapping[str, Calibrator],
        metadata: Mapping[str, object] | None = None,
    ) -> None:
        self.first_stage = dict(first_stage)
        self.second_stage = dict(second_stage)
        self.metadata = dict(metadata or {})

    def estimate(
        self,
        predicted_path: Mapping[str, str],
        ranking: Sequence[RankedGenome],
        reference_taxonomy: Mapping[str, Mapping[str, str]],
        available_ranks: set[str] | None = None,
    ) -> dict[str, dict[str, float | str | None]]:
        result: dict[str, dict[str, float | str | None]] = {}
        joint = 1.0
        available_ranks = available_ranks or _available_ranks(reference_taxonomy)
        for rank in TAXONOMIC_RANKS:
            if rank not in available_ranks:
                result[rank] = {
                    "label": clean_label(predicted_path.get(rank)),
                    "weighted_support": 0.0,
                    "conditional_probability": None,
                    "joint_probability": joint,
                    "confidence": None,
                    "method": "rank_unavailable",
                }
                continue
            support = weighted_support(predicted_path, ranking, reference_taxonomy, rank)
            conditional = float(self.first_stage[rank].predict([support])[0])
            joint *= conditional
            calibrated = float(self.second_stage[rank].predict([joint])[0])
            result[rank] = {
                "label": clean_label(predicted_path.get(rank)),
                "weighted_support": support,
                "conditional_probability": conditional,
                "joint_probability": joint,
                "confidence": calibrated,
                "method": "two_stage_isotonic",
            }
        return result

    def save(self, path: Path | str) -> None:
        write_json(
            path,
            {
                "schema_version": 1,
                "ranks": list(TAXONOMIC_RANKS),
                "first_stage": {rank: model.to_dict() for rank, model in self.first_stage.items()},
                "second_stage": {rank: model.to_dict() for rank, model in self.second_stage.items()},
                "metadata": self.metadata,
            },
        )

    @classmethod
    def load(cls, path: Path | str) -> "ConfidenceModel":
        value = read_json(path)
        if value.get("schema_version") != 1 or tuple(value.get("ranks", [])) != TAXONOMIC_RANKS:
            raise ValueError("Unsupported confidence model schema or taxonomic ranks")
        return cls(
            {rank: Calibrator.from_dict(model) for rank, model in value["first_stage"].items()},
            {rank: Calibrator.from_dict(model) for rank, model in value["second_stage"].items()},
            value.get("metadata", {}),
        )


def uncalibrated_confidence(
    predicted_path: Mapping[str, str],
    ranking: Sequence[RankedGenome],
    reference_taxonomy: Mapping[str, Mapping[str, str]],
    available_ranks: set[str] | None = None,
) -> dict[str, dict[str, float | str | None]]:
    result: dict[str, dict[str, float | str | None]] = {}
    joint = 1.0
    available_ranks = available_ranks or _available_ranks(reference_taxonomy)
    for rank in TAXONOMIC_RANKS:
        if rank not in available_ranks:
            result[rank] = {
                "label": clean_label(predicted_path.get(rank)),
                "weighted_support": 0.0,
                "conditional_probability": None,
                "joint_probability": joint,
                "confidence": None,
                "method": "rank_unavailable",
            }
            continue
        support = weighted_support(predicted_path, ranking, reference_taxonomy, rank)
        joint *= support
        result[rank] = {
            "label": clean_label(predicted_path.get(rank)),
            "weighted_support": support,
            "conditional_probability": support,
            "joint_probability": joint,
            "confidence": None,
            "method": "uncalibrated_support",
        }
    return result


def fit_species_split_model(
    records: Sequence[Mapping[str, object]],
    truth: Mapping[str, Mapping[str, str]],
    reference_taxonomy: Mapping[str, Mapping[str, str]],
    *,
    train_fraction: float = 0.60,
    calibration_fraction: float = 0.25,
    seed: int = 42,
) -> tuple[ConfidenceModel, dict]:
    """Fit the experiment's two stages and retain a species-disjoint test report."""
    if train_fraction <= 0 or calibration_fraction <= 0 or train_fraction + calibration_fraction >= 1:
        raise ValueError("train and calibration fractions must be positive and sum to less than one")
    usable = [record for record in records if str(record.get("query_id")) in truth]
    species = sorted(
        {
            clean_label(truth[str(record["query_id"])].get("Species"))
            for record in usable
            if clean_label(truth[str(record["query_id"])].get("Species")) != UNKNOWN
        }
    )
    if len(species) < 3:
        raise ValueError("Confidence fitting requires at least three species for train/calibration/test splits")
    rng = np.random.default_rng(seed)
    species = [species[index] for index in rng.permutation(len(species))]
    n_train = max(1, min(len(species) - 2, int(round(len(species) * train_fraction))))
    n_cal = max(1, min(len(species) - n_train - 1, int(round(len(species) * calibration_fraction))))
    species_sets = {
        "train": set(species[:n_train]),
        "calibration": set(species[n_train : n_train + n_cal]),
        "test": set(species[n_train + n_cal :]),
    }

    def split_records(name: str) -> list[Mapping[str, object]]:
        return [
            record
            for record in usable
            if clean_label(truth[str(record["query_id"])].get("Species")) in species_sets[name]
        ]

    def ranking_for(record: Mapping[str, object]) -> list[RankedGenome]:
        raw = record.get("retrieval", {}).get("ranking", [])  # type: ignore[union-attr]
        return [RankedGenome(**{key: item[key] for key in RankedGenome.__dataclass_fields__}) for item in raw]

    active_ranks = tuple(rank for rank in TAXONOMIC_RANKS if rank in _available_ranks(reference_taxonomy))
    features: dict[str, list[tuple[str, str, float, int]]] = {name: [] for name in species_sets}
    for split_name in species_sets:
        for record in split_records(split_name):
            query_id = str(record["query_id"])
            predicted = record["annotation"]  # type: ignore[assignment]
            true_path = truth[query_id]
            ranking = ranking_for(record)
            for rank_index, rank in enumerate(active_ranks):
                parent_correct = (
                    True
                    if rank_index == 0
                    else clean_label(predicted.get(active_ranks[rank_index - 1]))
                    == clean_label(true_path.get(active_ranks[rank_index - 1]))
                )
                if not parent_correct:
                    continue
                support = weighted_support(predicted, ranking, reference_taxonomy, rank)  # type: ignore[arg-type]
                correct = int(clean_label(predicted.get(rank)) == clean_label(true_path.get(rank)) and clean_label(predicted.get(rank)) != UNKNOWN)  # type: ignore[union-attr]
                features[split_name].append((query_id, rank, support, correct))

    first_stage = {
        rank: _fit_calibrator(
            [row[2] for row in features["train"] if row[1] == rank],
            [row[3] for row in features["train"] if row[1] == rank],
        )
        for rank in active_ranks
    }
    first_stage.update({rank: Calibrator("constant", 1.0) for rank in TAXONOMIC_RANKS if rank not in active_ranks})

    def chained_rows(split_name: str) -> list[tuple[str, str, float, int]]:
        by_query = {str(record["query_id"]): record for record in split_records(split_name)}
        feature_map = {(query_id, rank): (support, correct) for query_id, rank, support, correct in features[split_name]}
        rows: list[tuple[str, str, float, int]] = []
        for query_id, record in by_query.items():
            predicted = record["annotation"]  # type: ignore[assignment]
            true_path = truth[query_id]
            joint_probability, joint_correct = 1.0, 1
            for rank in active_ranks:
                support, correct = feature_map.get((query_id, rank), (0.0, 0))
                joint_probability *= float(first_stage[rank].predict([support])[0]) if (query_id, rank) in feature_map else 0.0
                rank_correct = int(clean_label(predicted.get(rank)) == clean_label(true_path.get(rank)) and clean_label(predicted.get(rank)) != UNKNOWN)  # type: ignore[union-attr]
                joint_correct = min(joint_correct, rank_correct, correct if (query_id, rank) in feature_map else 0)
                rows.append((query_id, rank, joint_probability, joint_correct))
        return rows

    calibration_rows = chained_rows("calibration")
    second_stage = {
        rank: _fit_calibrator(
            [row[2] for row in calibration_rows if row[1] == rank],
            [row[3] for row in calibration_rows if row[1] == rank],
        )
        for rank in active_ranks
    }
    second_stage.update({rank: Calibrator("constant", 1.0) for rank in TAXONOMIC_RANKS if rank not in active_ranks})
    test_rows = chained_rows("test")
    metrics: dict[str, dict[str, float | int]] = {}
    for rank in TAXONOMIC_RANKS:
        rows = [row for row in test_rows if row[1] == rank]
        targets = np.asarray([row[3] for row in rows], dtype=int)
        probabilities = second_stage[rank].predict([row[2] for row in rows]) if rows else np.empty(0)
        metrics[rank] = {
            "n": len(rows),
            "accuracy": float(targets.mean()) if rows else float("nan"),
            "mean_confidence": float(probabilities.mean()) if rows else float("nan"),
            "brier": float(np.mean((targets - probabilities) ** 2)) if rows else float("nan"),
        }
    metadata = {
        "seed": seed,
        "train_fraction": train_fraction,
        "calibration_fraction": calibration_fraction,
        "species_counts": {name: len(values) for name, values in species_sets.items()},
    }
    return ConfidenceModel(first_stage, second_stage, metadata), {"metadata": metadata, "test_metrics": metrics}
