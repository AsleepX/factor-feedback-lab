"""Compile a small, causal factor language to Qlib expressions."""

from random import Random


KINDS = ("momentum", "reversal", "low_volatility", "volume_surge")
PROMPT_SCHEMA = """Return a formula object using only these fields:
- kind (required): momentum, reversal, low_volatility, or volume_surge.
- window (required): integer from 2 to 60 trading days.
- smooth (optional, default 1): trailing mean of the raw signal, 1 to 20 days.
- lag (optional, default 0): delay the resulting signal by 0 to 10 trading days.
Higher scores are preferred. Momentum is trailing close-to-close return;
reversal is its negative; low_volatility is negative trailing daily return
standard deviation; volume_surge compares today's volume with its trailing mean.
All signals are available after market close. Example:
{"kind":"reversal","window":5,"smooth":1,"lag":0}"""


def _integer(name: str, value: object, minimum: int, maximum: int) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be an integer between {minimum} and {maximum}")
    return value


def compile_formula(formula: dict) -> str:
    """Return an expression derived solely from today's and past observations."""
    if not isinstance(formula, dict):
        raise ValueError("formula must be a JSON object")
    if formula.keys() - {"kind", "window", "smooth", "lag"}:
        raise ValueError("unexpected formula field")
    kind = formula.get("kind")
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {', '.join(KINDS)}")
    window = _integer("window", formula.get("window"), 2, 60)
    smooth = _integer("smooth", formula.get("smooth", 1), 1, 20)
    lag = _integer("lag", formula.get("lag", 0), 0, 10)

    ratio = f"($close / Ref($close, {window}))"
    if kind == "momentum":
        expression = f"({ratio} - 1)"
    elif kind == "reversal":
        expression = f"(1 - {ratio})"
    elif kind == "low_volatility":
        expression = f"(0 - Std($close / Ref($close, 1) - 1, {window}))"
    else:
        expression = f"($volume / (Mean($volume, {window}) + 1e-12) - 1)"

    if smooth > 1:
        expression = f"Mean({expression}, {smooth})"
    if lag > 0:
        expression = f"Ref({expression}, {lag})"
    return expression


def seed_formula() -> dict:
    return {"kind": "reversal", "window": 5, "smooth": 1, "lag": 0}


def smooth_seed(window: int = 5) -> dict:
    """Smooth the common five-day reversal seed over the supplied window."""
    return {**seed_formula(), "smooth": _integer("smooth", window, 1, 20)}


def random_formula(rng: Random) -> dict:
    """Sample uniformly from the same space made available to the agent."""
    return {
        "kind": rng.choice(KINDS),
        "window": rng.randint(2, 60),
        "smooth": rng.randint(1, 20),
        "lag": rng.randint(0, 10),
    }
