"""Validate compositional factor programs and compile them to causal Qlib expressions."""


_FIELDS = ("open", "high", "low", "close", "volume")
_ROLLING = {"lag": "Ref", "mean": "Mean", "std": "Std", "rank": "Rank"}
_BINARY = {"add": "+", "sub": "-", "mul": "*", "div": "/"}
_MAX_DEPTH = 5
_MAX_NODES = 15

PROGRAM_SPEC = """A program is one JSON expression tree. Compose any of these nodes:
- Leaf: {"field":"close"}. Allowed fields: open, high, low, close, volume.
- Unary: {"op":"neg","arg":node} or {"op":"abs","arg":node}.
- Trailing: {"op":"mean","arg":node,"window":5}. Choose lag, return, mean, std,
  or rank. lag observes the input N sessions ago; return is the change divided
  by the input N sessions ago. rank is the trailing within-stock percentile.
  window is an integer 1–60 (2–60 for std and rank).
- Binary: {"op":"sub","left":node,"right":node}. Choose add, sub, mul or div.
  For div and return, a denominator with absolute value below 1e-8 yields zero.
Maximum 15 nodes and 5 levels, including the root. No extra keys or numeric leaves.
Larger scores rank a stock higher. All inputs are known at the current close.
Example: {"op":"neg","arg":{"op":"return","arg":{"field":"close"},"window":5}}"""


def seed_program() -> dict:
    """Start from five-day close-to-close reversal."""
    return {"op": "neg", "arg": {"op": "return", "arg": {"field": "close"}, "window": 5}}


def _checked_keys(node: dict, *expected: str) -> None:
    if node.keys() != set(expected):
        raise ValueError(f"expected exactly the fields {', '.join(expected)}")


def _safe_div(numerator: str, denominator: str) -> str:
    # Qlib evaluates conditional branches eagerly. Protect the denominator
    # before division and ignore the numerator if the ratio is undefined.
    tiny = f"(Abs({denominator}) < 1e-8)"
    return f"(If({tiny}, 0, {numerator}) / If({tiny}, 1, {denominator}))"


def compile_program(tree: dict) -> str:
    """Return canonical, executable Qlib text. Invalid programs raise ValueError."""
    count = 0

    def compile_node(node: object, depth: int) -> str:
        nonlocal count
        count += 1
        if count > _MAX_NODES or depth > _MAX_DEPTH:
            raise ValueError("program exceeds 15 nodes or 5 levels")
        if not isinstance(node, dict):
            raise ValueError("each node must be a JSON object")

        if "field" in node:
            _checked_keys(node, "field")
            field = node["field"]
            if field not in _FIELDS:
                raise ValueError("unknown market field")
            return f"${field}"

        op = node.get("op")
        if not isinstance(op, str):
            raise ValueError("op must be a string")
        if op in ("neg", "abs"):
            _checked_keys(node, "op", "arg")
            arg = compile_node(node["arg"], depth + 1)
            return f"(0 - {arg})" if op == "neg" else f"Abs({arg})"
        if op in _ROLLING or op == "return":
            _checked_keys(node, "op", "arg", "window")
            window = node["window"]
            minimum = 2 if op in ("rank", "std") else 1
            if type(window) is not int or not minimum <= window <= 60:
                raise ValueError(f"{op} window must be an integer between {minimum} and 60")
            arg = compile_node(node["arg"], depth + 1)
            if op == "return":
                previous = f"Ref({arg}, {window})"
                return _safe_div(f"({arg} - {previous})", previous)
            return f"{_ROLLING[op]}({arg}, {window})"
        if op in _BINARY:
            _checked_keys(node, "op", "left", "right")
            left = compile_node(node["left"], depth + 1)
            right = compile_node(node["right"], depth + 1)
            if op == "div":
                return _safe_div(left, right)
            if op in ("add", "mul") and right < left:
                left, right = right, left
            return f"({left} {_BINARY[op]} {right})"
        raise ValueError(f"unknown program operator {op!r}")

    return compile_node(tree, 1)
