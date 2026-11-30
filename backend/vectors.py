import math

EMBEDDING_DIMENSIONS = 1024


def checked_vector(value: object, *, unit_length: bool = False) -> list[float]:
    if not isinstance(value, list) or len(value) != EMBEDDING_DIMENSIONS:
        raise ValueError("임베딩은 1024차원 배열이어야 합니다.")
    if any(type(number) not in (int, float) or not math.isfinite(number) for number in value):
        raise ValueError("임베딩에는 유한한 숫자만 들어갈 수 있습니다.")
    norm = math.hypot(*value)
    if not math.isfinite(norm) or norm == 0:
        raise ValueError("임베딩의 길이는 양의 유한한 값이어야 합니다.")
    if unit_length and not math.isclose(norm, 1.0, abs_tol=0.00001):
        raise ValueError("적재할 임베딩은 길이 1로 정규화되어 있어야 합니다.")
    return [float(number) for number in value]
