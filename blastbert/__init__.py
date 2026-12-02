"""BLASTBERT: hybrid taxonomic annotation for short DNA contigs."""

__version__ = "0.4.0"

__all__ = ["BlastBertPipeline", "__version__"]


def __getattr__(name: str):
    if name == "BlastBertPipeline":
        from .pipeline import BlastBertPipeline

        return BlastBertPipeline
    raise AttributeError(name)
