"""
Relevance scoring between the seed paper and candidate citing papers.

Current implementation: token-overlap-based similarity (fast, zero dependencies).

Interface is stable: the function signature of `score_batch` must not change
when this module is upgraded to use SPECTER2 or sentence-transformers.
"""

from app.models.paper import RawPaper
from app.utils.text_similarity import prepare_similarity
from app.utils.normalization import clamp


def score_batch(seed: RawPaper, candidates: list[RawPaper]) -> list[float]:
    """
    Compute relevance scores for all candidates relative to seed.
    Returns a list of floats in [0, 1], same order as candidates.

    Note: token-overlap scores are naturally low (often 0.05–0.35) because
    research papers share few exact tokens. The scores are min-max normalised
    in ranking_service, so relative ordering is what matters here.
    """
    score = prepare_similarity(seed.title, seed.abstract)
    return [clamp(score(c.title, c.abstract)) for c in candidates]
