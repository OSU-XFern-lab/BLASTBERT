"""Default BLASTBERT retrieval settings."""

DEFAULTS = {
    "profile_id": "window_first_prefix_constrained",
    "retrieval_mode": "window_first",
    "alignment_task": "blastn",
    "alignment_evalue": 0.1,
    "alignment_max_targets": 100,
    "window_task": "blastn",
    "window_evalue": 1.0,
    "window_max_targets": 5000,
    "top_windows_per_genome": 64,
    "spatial_window_cap": 128,
    "shortlist_size": 100,
    "ranking_top_k": 100,
    "required_blast_version": "2.17.0",
}
