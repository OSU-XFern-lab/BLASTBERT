#!/usr/bin/env python3
"""Plot reference-supported correctness from a benchmark metrics CSV."""

import argparse
from pathlib import Path

from generate_figure4b import plot


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-stem", type=Path, default=Path("figure4c_reference_supported_correctness"))
    args = parser.parse_args()
    plot(
        args.source,
        args.output_stem,
        subset="reference-supported",
        ylabel="Reference-supported accuracy",
    )
