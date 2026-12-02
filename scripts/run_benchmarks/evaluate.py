#!/usr/bin/env python3
"""Compute Figure 4b full-set accuracies and real stratified bootstrap CIs."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


RANKS = ["Domain", "Kingdom", "Phylum", "Class", "Order", "Family", "Genus"]
UNASSIGNED = {"", "0", "unknown", "unclassified"}


def read_table(path: Path) -> pd.DataFrame:
    suffixes = path.suffixes
    extension = suffixes[-2] if len(suffixes) > 1 and suffixes[-1] == ".gz" else path.suffix
    return pd.read_csv(path, sep="\t" if extension == ".tsv" else ",", dtype=str, keep_default_na=False)


def lineage_support(reference: pd.DataFrame, lineage: pd.DataFrame, rank_index: int) -> np.ndarray:
    """Check whether a reference matches the known truth prefix through this rank."""
    ranks = RANKS[:rank_index + 1]
    prefix = lineage[ranks].copy()
    supported = np.zeros(len(prefix), dtype=bool)
    known = ~prefix.apply(lambda labels: labels.str.lower().isin(UNASSIGNED))
    rank = ranks[-1]
    for _, rows in known[known[rank]].groupby(ranks, sort=False):
        comparison = [name for name in ranks if rows.iloc[0][name]]
        reference_paths = set(reference[comparison].itertuples(index=False, name=None))
        supported[prefix.index.get_indexer(rows.index)] = [
            path in reference_paths
            for path in prefix.loc[rows.index, comparison].itertuples(index=False, name=None)
        ]
    return supported


def stratified_bootstrap(
    correctness: np.ndarray,
    species: np.ndarray,
    *,
    n_bootstrap: int,
    seed: int,
) -> tuple[float, float]:
    """Resample contigs within truth species, preserving observed abundance."""
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(species == value) for value in np.unique(species)]
    draws = np.empty(n_bootstrap, dtype=float)
    for replicate in range(n_bootstrap):
        total = 0
        correct = 0
        for indices in groups:
            sampled = rng.choice(indices, size=len(indices), replace=True)
            correct += int(correctness[sampled].sum())
            total += len(sampled)
        draws[replicate] = correct / total
    low, high = np.quantile(draws, [0.025, 0.975])
    return float(low), float(high)


def run(predictions_path: Path, truth_path: Path, output_path: Path, n_bootstrap: int,
        coverage_path: Path | None = None, dataset: str | None = None,
        method: str = "BLASTBERT", reference_path: Path | None = None) -> None:
    if n_bootstrap < 1:
        raise ValueError("At least one bootstrap replicate is required")
    predictions = read_table(predictions_path)
    truth = read_table(truth_path)
    if dataset is not None:
        truth = truth[truth["dataset"] == dataset]
        if "dataset" in predictions:
            predictions = predictions[predictions["dataset"] == dataset]
        else:
            predictions["dataset"] = dataset
        if "method" not in predictions:
            predictions["method"] = method
    support = None
    if coverage_path is not None:
        support = pd.read_csv(coverage_path, dtype=str).fillna("0")
        support = support.set_index(["benchmark", "query_species_taxid"])
    reference = read_table(reference_path) if reference_path is not None else None
    required_predictions = {"dataset", "query_id", "method", *RANKS}
    required_truth = {"dataset", "query_id", "truth_species_id", *RANKS}
    missing_predictions = required_predictions.difference(predictions.columns)
    missing_truth = required_truth.difference(truth.columns)
    if missing_predictions or missing_truth:
        raise ValueError(
            f"Missing columns; predictions={sorted(missing_predictions)}, truth={sorted(missing_truth)}"
        )
    if predictions.duplicated(["dataset", "query_id", "method"]).any():
        raise ValueError("Predictions contain duplicate dataset/query/method rows")
    if truth.empty:
        raise ValueError("No ground-truth queries match the requested dataset")
    methods = sorted(set(predictions["method"]))
    if not methods:
        raise ValueError("No predictions match the requested dataset")

    merged = predictions.merge(
        truth,
        on=["dataset", "query_id"],
        how="inner",
        validate="many_to_one",
        suffixes=("_pred", "_true"),
    )
    rows: list[dict[str, object]] = []
    for dataset in truth["dataset"].drop_duplicates():
        for method_index, method in enumerate(methods):
            group = merged[(merged["dataset"] == dataset) & (merged["method"] == method)]
            if len(group) != int((truth["dataset"] == dataset).sum()):
                raise ValueError(f"{dataset}/{method} does not predict every truth-filtered query")
            species = group["truth_species_id"].to_numpy()
            for rank_index, rank in enumerate(RANKS):
                predicted = group[f"{rank}_pred"].astype(str).to_numpy()
                expected_labels = group[f"{rank}_true"].astype(str).to_numpy()
                assigned = ~np.isin(np.char.lower(predicted.astype(str)), list(UNASSIGNED))
                correctness = assigned & (predicted == expected_labels)
                masks = [("all", np.ones(len(group), dtype=bool))]
                if support is not None:
                    column = f"{rank.lower()}_supported"
                    supported = np.asarray([
                        (dataset, str(species_id)) in support.index
                        and support.loc[(dataset, str(species_id)), column] == "1"
                        for species_id in species
                    ], dtype=bool)
                    masks.append(("reference-supported", supported))
                elif reference is not None:
                    true_lineage = group[[f"{name}_true" for name in RANKS]].copy()
                    true_lineage.columns = RANKS
                    masks.append(("reference-supported", lineage_support(reference, true_lineage, rank_index)))
                for subset_index, (subset, mask) in enumerate(masks):
                    if not mask.any():
                        continue
                    ci_low, ci_high = stratified_bootstrap(
                        correctness[mask], species[mask], n_bootstrap=n_bootstrap,
                        seed=42 + 1000 * method_index + 10 * rank_index + subset_index + sum(map(ord, dataset)),
                    )
                    n_assigned = int(assigned[mask].sum())
                    n_correct = int(correctness[mask].sum())
                    species_accuracy = [
                        correctness[mask & (species == species_id)].mean()
                        for species_id in np.unique(species[mask])
                    ]
                    rows.append({
                        "figure": "Figure 4b",
                        "dataset": dataset,
                        "method": method,
                        "rank": rank,
                        "subset": subset,
                        "n_contigs": int(mask.sum()),
                        "n_truth_species": len(np.unique(species[mask])),
                        "n_correct": n_correct,
                        "n_unclassified": int(mask.sum()) - n_assigned,
                        "assignment_rate": n_assigned / int(mask.sum()),
                        "precision_assigned": n_correct / n_assigned if n_assigned else None,
                        "macro_species_correctness": float(np.mean(species_accuracy)),
                        "accuracy": float(correctness[mask].mean()),
                        "ci95_low": ci_low,
                        "ci95_high": ci_high,
                        "ci_method": "species-stratified contig bootstrap",
                        "bootstrap_replicates": n_bootstrap,
                        "bootstrap_seed": 42,
                    })
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    coverage = parser.add_mutually_exclusive_group()
    coverage.add_argument("--coverage", type=Path, help="Existing species-level coverage audit")
    coverage.add_argument("--reference-manifest", type=Path, help="Reference used for this run")
    parser.add_argument("--dataset", help="Dataset ID, required for a single CLI annotations.tsv")
    parser.add_argument("--method", default="BLASTBERT", help="Method label for a CLI annotations.tsv")
    args = parser.parse_args()
    run(args.predictions, args.truth, args.output, args.bootstrap_replicates, args.coverage,
        args.dataset, args.method, args.reference_manifest)


if __name__ == "__main__":
    main()
