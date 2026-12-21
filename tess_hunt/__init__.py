"""tess_hunt: search TESS light curves for new transiting-planet candidates.

Pipeline: pick targets (3 pools) -> drop known objects -> download -> detrend
-> BLS search -> vetting checks -> baseline score (optional QViT-Exo score)
-> ranked report with plots and CTOI-ready numbers.
"""
__all__ = ["catalogs", "targets", "detect", "vet", "score", "report"]
