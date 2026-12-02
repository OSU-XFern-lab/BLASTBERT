from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from .confidence import Calibrator, ConfidenceModel, _fit_calibrator
from .taxonomy import TAXONOMIC_RANKS


FEATURE_COLUMNS = (
    "holdout_key",
    "unique_contig_id",
    "scorer",
    "rank",
    "correct",
    "weighted_support_for_predicted_label",
)


def load_experiment_features(path: Path | str, scorer: str = "max") -> pd.DataFrame:
    """Load the compact subset needed from the historical confidence feature table."""
    rows = pd.read_csv(path, usecols=FEATURE_COLUMNS)
    rows = rows.loc[rows["scorer"].astype(str) == scorer].copy()
    rows["holdout_key"] = rows["holdout_key"].astype(int)
    rows["unique_contig_id"] = rows["unique_contig_id"].astype(str)
    rows["rank"] = rows["rank"].astype(str)
    rows["correct"] = rows["correct"].astype(int)
    rows["weighted_support_for_predicted_label"] = (
        rows["weighted_support_for_predicted_label"].astype(float).fillna(0.0)
    )
    unknown_ranks = sorted(set(rows["rank"]) - set(TAXONOMIC_RANKS))
    if unknown_ranks:
        raise ValueError(f"Feature table contains unsupported ranks: {unknown_ranks}")
    return rows


def load_experiment_species(
    hybrid_dir: Path | str,
    holdouts: Sequence[int] = (20, 40, 60, 80),
    scorer: str = "max",
) -> dict[str, str]:
    """Load query-to-species labels from the hybrid prediction tables."""
    species_by_contig: dict[str, str] = {}
    for holdout in holdouts:
        path = (
            Path(hybrid_dir)
            / f"holdout_{holdout:02d}pct"
            / "hybrid_predictions_all_scorers.csv"
        )
        if not path.exists():
            raise FileNotFoundError(f"Missing hybrid prediction table: {path}")
        rows = pd.read_csv(path, usecols=["unique_contig_id", "scorer", "true_Species"])
        rows = rows.loc[rows["scorer"].astype(str) == scorer]
        for contig_id, species in zip(
            rows["unique_contig_id"].astype(str), rows["true_Species"].astype(str)
        ):
            if not species or species.lower() == "nan" or species == "Unknown":
                continue
            previous = species_by_contig.setdefault(contig_id, species)
            if previous != species:
                raise ValueError(
                    f"Conflicting species for {contig_id!r}: {previous!r} and {species!r}"
                )
    if not species_by_contig:
        raise ValueError("No known species labels were found in the hybrid prediction tables")
    return species_by_contig


def _fit_per_rank(rows: pd.DataFrame, x_column: str, y_column: str) -> dict[str, Calibrator]:
    return {
        rank: _fit_calibrator(
            rows.loc[rows["rank"] == rank, x_column].to_numpy(dtype=float),
            rows.loc[rows["rank"] == rank, y_column].to_numpy(dtype=int),
        )
        for rank in TAXONOMIC_RANKS
    }


def _apply_first_stage(rows: pd.DataFrame, models: Mapping[str, Calibrator]) -> pd.DataFrame:
    output = rows.copy()
    output["p_conditional"] = np.nan
    for rank in TAXONOMIC_RANKS:
        mask = output["rank"] == rank
        if mask.any():
            values = output.loc[mask, "weighted_support_for_predicted_label"].to_numpy(dtype=float)
            output.loc[mask, "p_conditional"] = np.clip(
                models[rank].predict(values), 1e-6, 1.0 - 1e-6
            )
    return output


def _stack(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    try:
        values = frame.stack(future_stack=True)
    except TypeError:  # pandas < 2.1
        values = frame.stack(dropna=False)
    return values.rename(name).reset_index()


def _chain(rows: pd.DataFrame) -> pd.DataFrame:
    """Reproduce the experiment's missing-rank handling and recursive joint chain."""
    index = ["holdout_key", "unique_contig_id"]
    probabilities = rows.pivot_table(
        index=index, columns="rank", values="p_conditional", aggfunc="first"
    ).reindex(columns=TAXONOMIC_RANKS)
    correctness = rows.pivot_table(
        index=index, columns="rank", values="correct", aggfunc="first"
    ).reindex(columns=TAXONOMIC_RANKS)
    present = probabilities.notna().astype(int)
    probability_filled = probabilities.fillna(0.0)
    correct_filled = correctness.fillna(0).astype(int)
    frames = [
        _stack(probability_filled.cumprod(axis=1), "joint_p"),
        _stack(correct_filled.cummin(axis=1), "joint_correct"),
        _stack(present, "row_present"),
        _stack(probability_filled, "p_conditional"),
        _stack(correct_filled, "correct"),
    ]
    output = frames[0]
    for frame in frames[1:]:
        output = output.merge(frame, on=[*index, "rank"], how="left")
    return output


def _apply_second_stage(rows: pd.DataFrame, models: Mapping[str, Calibrator]) -> pd.DataFrame:
    output = rows.copy()
    output["confidence"] = np.nan
    for rank in TAXONOMIC_RANKS:
        mask = output["rank"] == rank
        if mask.any():
            output.loc[mask, "confidence"] = models[rank].predict(
                output.loc[mask, "joint_p"].to_numpy(dtype=float)
            )
    return output


def _ece(targets: np.ndarray, probabilities: np.ndarray, n_bins: int = 15) -> float:
    if len(targets) == 0:
        return float("nan")
    order = np.argsort(probabilities)
    targets, probabilities = targets[order], probabilities[order]
    edges = np.linspace(0, len(targets), n_bins + 1, dtype=int)
    return float(
        sum(
            (end - start) / len(targets)
            * abs(float(targets[start:end].mean()) - float(probabilities[start:end].mean()))
            for start, end in zip(edges[:-1], edges[1:])
            if end > start
        )
    )


def _metrics(rows: pd.DataFrame, probability_column: str = "confidence") -> dict[str, dict]:
    result: dict[str, dict] = {}
    for rank in TAXONOMIC_RANKS:
        subset = rows.loc[rows["rank"] == rank]
        targets = subset["joint_correct"].to_numpy(dtype=int)
        probabilities = subset[probability_column].to_numpy(dtype=float)
        probabilities_for_brier = np.clip(probabilities, 1e-6, 1.0 - 1e-6)
        result[rank] = {
            "n": int(len(subset)),
            "accuracy": float(targets.mean()) if len(subset) else None,
            "mean_confidence": float(probabilities.mean()) if len(subset) else None,
            "brier": (
                float(np.mean((targets - probabilities_for_brier) ** 2))
                if len(subset)
                else None
            ),
            "ece_15_equal_mass": _ece(targets, probabilities) if len(subset) else None,
        }
    return result


def _prepare(
    feature_table: Path | str,
    hybrid_dir: Path | str,
    holdouts: Sequence[int],
    scorer: str,
) -> tuple[pd.DataFrame, dict[str, str], list[str]]:
    features = load_experiment_features(feature_table, scorer)
    species_by_contig = load_experiment_species(hybrid_dir, holdouts, scorer)
    features["species"] = features["unique_contig_id"].map(species_by_contig)
    features = features.dropna(subset=["species"]).copy()
    features = features.loc[features["holdout_key"].isin(holdouts)].copy()
    species = sorted(features["species"].astype(str).unique())
    if len(species) < 3:
        raise ValueError("At least three species are required for confidence fitting")
    return features, species_by_contig, species


def fit_experiment_evaluation_model(
    feature_table: Path | str,
    hybrid_dir: Path | str,
    *,
    holdouts: Sequence[int] = (20, 40, 60, 80),
    scorer: str = "max",
    train_fraction: float = 0.60,
    calibration_fraction: float = 0.25,
    seed: int = 42,
) -> tuple[ConfidenceModel, dict]:
    """Fit the historical 60/25/15 model and report only on untouched species."""
    if train_fraction <= 0 or calibration_fraction <= 0 or train_fraction + calibration_fraction >= 1:
        raise ValueError("train and calibration fractions must be positive and sum to less than one")
    features, _, species = _prepare(feature_table, hybrid_dir, holdouts, scorer)
    permutation = np.random.default_rng(seed).permutation(len(species))
    shuffled = [species[index] for index in permutation]
    n_train = int(round(len(shuffled) * train_fraction))
    n_calibration = int(round(len(shuffled) * calibration_fraction))
    splits = {
        "train": set(shuffled[:n_train]),
        "calibration": set(shuffled[n_train : n_train + n_calibration]),
        "test": set(shuffled[n_train + n_calibration :]),
    }
    split_rows = {
        name: features.loc[features["species"].isin(values)].copy()
        for name, values in splits.items()
    }
    first_stage = _fit_per_rank(
        split_rows["train"], "weighted_support_for_predicted_label", "correct"
    )
    calibration_joint = _chain(_apply_first_stage(split_rows["calibration"], first_stage))
    second_stage = _fit_per_rank(calibration_joint, "joint_p", "joint_correct")
    test_joint = _apply_second_stage(
        _chain(_apply_first_stage(split_rows["test"], first_stage)), second_stage
    )
    metadata = {
        "artifact_role": "species_disjoint_evaluation",
        "method": "two_stage_isotonic_60_25_15",
        "scorer": scorer,
        "pooling": scorer,
        "holdouts": list(holdouts),
        "seed": seed,
        "train_fraction": train_fraction,
        "calibration_fraction": calibration_fraction,
        "species_counts": {name: len(values) for name, values in splits.items()},
        "feature_rows": {name: int(len(rows)) for name, rows in split_rows.items()},
    }
    report = {
        "metadata": metadata,
        "test_metrics": _metrics(test_joint),
        "warning": "Metrics apply to this experiment distribution and max pooling, not arbitrary databases.",
    }
    return ConfidenceModel(first_stage, second_stage, metadata), report


def fit_experiment_deployment_model(
    feature_table: Path | str,
    hybrid_dir: Path | str,
    *,
    holdouts: Sequence[int] = (20, 40, 60, 80),
    scorer: str = "max",
    folds: int = 5,
    seed: int = 42,
) -> tuple[ConfidenceModel, dict]:
    """Use species-disjoint cross-fitting for stage two, then refit stage one on all rows."""
    features, _, species = _prepare(feature_table, hybrid_dir, holdouts, scorer)
    if folds < 2 or folds > len(species):
        raise ValueError("folds must be between 2 and the number of species")
    permutation = np.random.default_rng(seed).permutation(len(species))
    shuffled = np.asarray([species[index] for index in permutation], dtype=object)
    species_folds = [set(values.tolist()) for values in np.array_split(shuffled, folds)]
    out_of_fold_joint: list[pd.DataFrame] = []
    fold_rows: list[dict] = []
    all_species = set(species)
    for fold_index, validation_species in enumerate(species_folds):
        training_species = all_species - validation_species
        training = features.loc[features["species"].isin(training_species)]
        validation = features.loc[features["species"].isin(validation_species)]
        fold_first_stage = _fit_per_rank(
            training, "weighted_support_for_predicted_label", "correct"
        )
        out_of_fold_joint.append(_chain(_apply_first_stage(validation, fold_first_stage)))
        fold_rows.append(
            {
                "fold": fold_index,
                "training_species": len(training_species),
                "validation_species": len(validation_species),
                "training_feature_rows": int(len(training)),
                "validation_feature_rows": int(len(validation)),
            }
        )
    joint = pd.concat(out_of_fold_joint, ignore_index=True)
    second_stage = _fit_per_rank(joint, "joint_p", "joint_correct")
    first_stage = _fit_per_rank(features, "weighted_support_for_predicted_label", "correct")
    diagnostic = _apply_second_stage(joint, second_stage)
    metadata = {
        "artifact_role": "bundled_deployment_default",
        "method": "two_stage_isotonic_species_crossfit",
        "scorer": scorer,
        "pooling": scorer,
        "holdouts": list(holdouts),
        "seed": seed,
        "folds": folds,
        "species_count": len(species),
        "feature_rows": int(len(features)),
        "first_stage_refit": "all_labeled_rows",
        "second_stage_fit": "species_disjoint_out_of_fold_first_stage_predictions",
    }
    report = {
        "metadata": metadata,
        "folds": fold_rows,
        "crossfit_calibration_diagnostic": _metrics(diagnostic),
        "warning": (
            "The cross-fit diagnostic is descriptive because stage two is fitted on these rows; "
            "use the separate 60/25/15 artifact for unbiased held-out metrics."
        ),
    }
    return ConfidenceModel(first_stage, second_stage, metadata), report
