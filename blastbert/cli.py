from __future__ import annotations

import argparse
import json
from pathlib import Path
from .config import DEFAULTS
from . import __version__

from .reference import DEFAULT_MODEL_ID, ReferenceBundle, build_reference_bundle
from .taxonomy import load_taxonomy_csv
from .utils.io import normalize_dna, read_jsonl, write_json


def _add_compute_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--device", default="cuda", help="Torch device; falls back to CPU if CUDA is unavailable")
    parser.add_argument("--batch-size", type=int, default=64)


def _build_reference(args: argparse.Namespace) -> None:
    bundle = build_reference_bundle(
        args.reference_fasta,
        args.taxonomy,
        args.output,
        taxonomy_id_column=args.taxonomy_id_column,
        window_size=args.window_size,
        stride=args.stride,
        model_id=args.model_id,
        model_revision=args.model_revision,
        device=args.device,
        max_tokens=args.max_tokens,
        batch_size=args.batch_size,
    )
    print(json.dumps(bundle.manifest, indent=2))


def _annotate(args: argparse.Namespace) -> None:
    from .pipeline import BlastBertPipeline

    pipeline = BlastBertPipeline(
        args.database,
        pooling=args.pooling,
        attention_checkpoint=args.attention_checkpoint,
        confidence_model=(
            None
            if args.uncalibrated_confidence
            else args.confidence_model
        ),
        device=args.device,
        batch_size=args.batch_size,
        num_threads=args.threads,
        alignment_evalue=args.alignment_evalue,
        alignment_max_targets=args.alignment_max_targets,
        bitscore_floor=args.bitscore_floor,
        top_percent=args.top_percent,
        min_support=args.min_support,
        window_evalue=args.window_evalue,
        window_max_targets=args.window_max_targets,
        top_windows_per_genome=args.top_windows_per_genome,
        shortlist_size=args.shortlist_size,
        ranking_top_k=args.ranking_top_k,
        max_candidates=args.max_candidates,
        retrieval_mode=args.retrieval_mode,
        spatial_window_cap=args.spatial_window_cap,
        alignment_task=args.alignment_task,
        window_task=args.window_task,
        use_alignment_prefix=not args.no_alignment_prefix,
    )
    if args.query_sequence is None:
        records = pipeline.annotate_fasta(args.query_fasta)
    else:
        records = pipeline.annotate([(args.query_id, normalize_dna(args.query_sequence))])
    table, details = pipeline.write_outputs(args.output, records)
    print(f"Annotations: {table}")
    print(f"Full evidence: {details}")


def _fit_confidence(args: argparse.Namespace) -> None:
    from .confidence import fit_species_split_model

    bundle = ReferenceBundle(args.database)
    records = list(read_jsonl(args.predictions))
    truth = load_taxonomy_csv(args.truth, args.truth_id_column)
    model, report = fit_species_split_model(
        records,
        truth,
        bundle.taxonomy,
        train_fraction=args.train_fraction,
        calibration_fraction=args.calibration_fraction,
        seed=args.seed,
    )
    model.save(args.output)
    report_path = Path(args.report) if args.report else Path(args.output).with_suffix(".report.json")
    write_json(report_path, report)
    print(f"Confidence model: {args.output}")
    print(f"Species-disjoint test report: {report_path}")


def _fit_experiment_confidence(args: argparse.Namespace) -> None:
    from .experiment_confidence import (
        fit_experiment_deployment_model,
        fit_experiment_evaluation_model,
    )

    holdouts = tuple(int(value.strip()) for value in args.holdouts.split(",") if value.strip())
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    evaluation, evaluation_report = fit_experiment_evaluation_model(
        args.feature_table,
        args.hybrid_dir,
        holdouts=holdouts,
        scorer=args.scorer,
        train_fraction=args.train_fraction,
        calibration_fraction=args.calibration_fraction,
        seed=args.seed,
    )
    evaluation_path = output / "confidence_evaluation.json"
    evaluation_report_path = output / "confidence_evaluation.report.json"
    evaluation.save(evaluation_path)
    write_json(evaluation_report_path, evaluation_report)

    deployment, deployment_report = fit_experiment_deployment_model(
        args.feature_table,
        args.hybrid_dir,
        holdouts=holdouts,
        scorer=args.scorer,
        folds=args.folds,
        seed=args.seed,
    )
    deployment_path = output / "confidence_default.json"
    deployment_report_path = output / "confidence_default.report.json"
    deployment.save(deployment_path)
    write_json(deployment_report_path, deployment_report)
    print(f"Held-out evaluation model: {evaluation_path}")
    print(f"Held-out evaluation report: {evaluation_report_path}")
    print(f"Cross-fitted deployment model: {deployment_path}")
    print(f"Cross-fit diagnostic report: {deployment_report_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="blastbert", description=__doc__)
    parser.add_argument("--version", action="version", version=f"blastbert {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    build = commands.add_parser("build-reference", help="Build BLAST DBs and DNABERT-2 window embeddings")
    build.add_argument("--reference-fasta", type=Path, required=True)
    build.add_argument("--taxonomy", type=Path, required=True)
    build.add_argument("--taxonomy-id-column", default="genome_id")
    build.add_argument("--output", type=Path, required=True)
    build.add_argument("--window-size", type=int, default=1024, help="Nucleotide window size")
    build.add_argument("--stride", type=int, default=1024, help="Nucleotide stride")
    build.add_argument("--model-id", default=DEFAULT_MODEL_ID, help="Upstream or local DNABERT-2 checkpoint")
    build.add_argument("--model-revision", help="Optional Hugging Face commit/tag; resolved commit is saved")
    build.add_argument("--max-tokens", type=int, default=512, help="DNABERT-2 token limit")
    _add_compute_options(build)
    build.set_defaults(handler=_build_reference)

    annotate = commands.add_parser("annotate", help="Annotate one sequence or a query FASTA")
    annotate.add_argument("--database", type=Path, required=True)
    query = annotate.add_mutually_exclusive_group(required=True)
    query.add_argument("--query-fasta", type=Path)
    query.add_argument("--query-sequence")
    annotate.add_argument("--query-id", default="query", help="ID used with --query-sequence")
    annotate.add_argument("--output", type=Path, required=True)
    annotate.add_argument("--pooling", choices=["max", "mean", "attn"], default="max")
    annotate.add_argument("--attention-checkpoint", type=Path)
    confidence_source = annotate.add_mutually_exclusive_group()
    confidence_source.add_argument(
        "--confidence-model", type=Path, help="Optional custom confidence JSON; default emits uncalibrated support"
    )
    confidence_source.add_argument(
        "--uncalibrated-confidence",
        action="store_true",
        help="Emit raw support only (now the default for the new retrieval configuration)",
    )
    annotate.add_argument("--threads", type=int, default=4)
    annotate.add_argument("--alignment-evalue", type=float, default=DEFAULTS['alignment_evalue'])
    annotate.add_argument("--alignment-max-targets", type=int, default=DEFAULTS['alignment_max_targets'])
    annotate.add_argument("--alignment-task", choices=['blastn', 'megablast'], default=DEFAULTS['alignment_task'])
    annotate.add_argument("--bitscore-floor", type=float, default=50.0)
    annotate.add_argument("--top-percent", type=float, default=10.0)
    annotate.add_argument("--min-support", type=int, default=1)
    annotate.add_argument("--window-evalue", type=float, default=DEFAULTS['window_evalue'])
    annotate.add_argument("--window-task", choices=['blastn', 'megablast'], default=DEFAULTS['window_task'])
    annotate.add_argument("--window-max-targets", type=int, default=DEFAULTS['window_max_targets'])
    annotate.add_argument("--top-windows-per-genome", type=int, default=DEFAULTS['top_windows_per_genome'])
    annotate.add_argument("--shortlist-size", type=int, default=DEFAULTS['shortlist_size'])
    annotate.add_argument("--ranking-top-k", type=int, default=DEFAULTS['ranking_top_k'])
    annotate.add_argument("--spatial-window-cap", type=int, default=DEFAULTS['spatial_window_cap'])
    annotate.add_argument("--retrieval-mode", choices=['window_first', 'genome_first'], default=DEFAULTS['retrieval_mode'])
    annotate.add_argument("--max-candidates", type=int)
    annotate.add_argument(
        "--no-alignment-prefix",
        action="store_true",
        help="Keep prefix-constrained retrieval and start the final vote with an empty path",
    )
    _add_compute_options(annotate)
    annotate.set_defaults(handler=_annotate)

    confidence = commands.add_parser("fit-confidence", help="Fit two-stage species-split isotonic confidence")
    confidence.add_argument("--database", type=Path, required=True)
    confidence.add_argument("--predictions", type=Path, required=True, help="details.jsonl from annotate")
    confidence.add_argument("--truth", type=Path, required=True, help="Labeled query taxonomy CSV")
    confidence.add_argument("--truth-id-column", default="query_id")
    confidence.add_argument("--output", type=Path, required=True)
    confidence.add_argument("--report", type=Path)
    confidence.add_argument("--train-fraction", type=float, default=0.60)
    confidence.add_argument("--calibration-fraction", type=float, default=0.25)
    confidence.add_argument("--seed", type=int, default=42)
    confidence.set_defaults(handler=_fit_confidence)

    experiment = commands.add_parser(
        "fit-experiment-confidence",
        help="Fit evaluation and deployment models from the historical feature tables",
    )
    experiment.add_argument("--feature-table", type=Path, required=True)
    experiment.add_argument("--hybrid-dir", type=Path, required=True)
    experiment.add_argument("--output", type=Path, required=True)
    experiment.add_argument("--holdouts", default="20,40,60,80")
    experiment.add_argument("--scorer", default="max")
    experiment.add_argument("--train-fraction", type=float, default=0.60)
    experiment.add_argument("--calibration-fraction", type=float, default=0.25)
    experiment.add_argument("--folds", type=int, default=5)
    experiment.add_argument("--seed", type=int, default=42)
    experiment.set_defaults(handler=_fit_experiment_confidence)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.handler(args)


if __name__ == "__main__":
    main()
