from dataclasses import dataclass

MIN_SCORE = 0.5


@dataclass(frozen=True)
class Detection:
    bbox: tuple[float, float, float, float]  # x, y, w, h normalized to 0-1
    score: float


def select_top(dets: list[Detection], n: int, min_score: float = MIN_SCORE) -> list[Detection]:
    kept = [d for d in dets if d.score >= min_score]
    return sorted(kept, key=lambda d: d.score, reverse=True)[:n]
