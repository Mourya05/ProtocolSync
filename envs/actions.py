"""
envs/actions.py
──────────────────────────────────────────────────────────────────────────────
Mutation operators and the MutationEngine that applies them to JSON payloads.

The operators are intentionally ordered from *conservative* (NO_OP) to
*destructive* (FIELD_OMISSION), making it natural for an RL policy to learn
coarse-to-fine exploration strategies.

Operator taxonomy
─────────────────
  0  NO_OP                 — return payload unchanged
  1  BOUNDARY_MIN_OVERFLOW  — underflow: numeric (min−1), string (""), array ([])
  2  BOUNDARY_MAX_OVERFLOW  — overflow:  numeric (max+1), string ("A"×10000), array (100×None)
  3  TYPE_CONFUSION         — inject a value of the wrong JSON type
  4  SPECIAL_INJECTION      — inject from curated value pools (see value_index)
  5  FIELD_OMISSION         — delete the key entirely from the payload
  6  RESTORE_FIELD          — reset field to its baseline value

Action Space
────────────
  ``MultiDiscrete([num_fields, NUM_OPERATORS, max_pool_size])``

  • action[0] → index into the endpoint's body-field list
  • action[1] → MutationOperator enum value (0–6)
  • action[2] → value_index: selects specific value from the operator's value pool

Design invariants
─────────────────
* ``MutationEngine.apply()`` always returns a **deep copy** — the caller's
  original payload is never mutated.
* Unknown fields (not present in payload) are handled gracefully: the field is
  added with the mutated value for all operators except NO_OP.
* Operator index arithmetic uses ``% NUM_OPERATORS`` to guard against
  out-of-range action values from exploratory RL policies.
"""
from __future__ import annotations

import copy
from enum import IntEnum
from typing import Any

from core.parser import FieldSpec


# ─────────────────────────────────────────────────────────────────────────────
# Operator catalogue
# ─────────────────────────────────────────────────────────────────────────────

class MutationOperator(IntEnum):
    """Enumeration of mutation strategies applied by the fuzzing engine."""
    NO_OP                 = 0
    BOUNDARY_MIN_OVERFLOW = 1
    BOUNDARY_MAX_OVERFLOW = 2
    TYPE_CONFUSION        = 3
    SPECIAL_INJECTION     = 4
    FIELD_OMISSION        = 5
    RESTORE_FIELD         = 6   # reset field to its baseline value


NUM_OPERATORS: int = len(MutationOperator)   # 7


# ─────────────────────────────────────────────────────────────────────────────
# Special injection value pools
# (deterministic: we use a stable sum-of-ASCII index, not hash(), which is
# randomised by PYTHONHASHSEED in Python 3.3+)
# ─────────────────────────────────────────────────────────────────────────────

_SPECIAL_NUMERICS: tuple[Any, ...] = (
    100,            # potential ÷0 trigger for percentage fields (discount_pct)
    0,              # explicit zero (triggers division / modulo edge cases)
    -1,             # underflow
    1e308,          # near float max — overflow
    float("nan"),   # NaN propagation
    float("inf"),   # Infinity propagation
)

# Generic special strings that trigger edge cases across different parsers
_SPECIAL_STRINGS: tuple[str, ...] = (
    "0",                   # numeric disguised as string (triggers Decimal errors)
    "Infinity",            # Infinity string  → Decimal("Infinity") raises
    "nan",                 # NaN string       → Decimal("nan") raises
    "not-a-date",          # malformed ISO date → date.fromisoformat raises
    "x@x",                 # single-char domain → domain[1] IndexError
    "\x00",                # null byte injection
    "%s%s%s%n",            # printf format string
    "../../../../etc/passwd",  # path traversal
    "",                    # empty string (min-boundary for strings)
    "null",                # JSON-null-as-string
    # ── Generic additions for broader coverage ──
    "9" * 100,             # very large numeric string
    "1" + "0" * 50,        # extremely large numeric string
    "0xdeadbeef",          # hex-like string
    "0755",                # octal-like string (digit-prefixed)
    "9999999999999999999", # 19-digit number string
    "2024-13-45",          # invalid date (month > 12, day > 31)
    "2024-02-30",          # invalid date (Feb 30)
    "45-12-2024",          # reversed date (DD-MM-YYYY)
    "2024/12/31",          # wrong separator
    "2024.12.31",          # wrong separator
    "not-a-date-at-all",   # completely invalid date string
    "user@x",              # single-char domain (triggers IndexError on domain[1])
    "1user",               # starts with digit, short (triggers IndexError on username[10])
    "1234567890",          # 10 digits, starts with digit (boundary for username[10])
    "true",                # boolean-like string
    "false",               # boolean-like string
    "[]",                  # array-like string
    "{}",                  # object-like string
    "\x00null\x00",        # null bytes around string
    "%n%n%n",              # multiple format specifiers
    " " * 1000,            # very long whitespace string
    "a" * 10000,           # extremely long string
    "🎉🎉🎉",               # unicode emoji
    "файл.txt",            # cyrillic filename
    "שלום",                # hebrew
    "مرحبا",               # arabic
    "1970-01-01",          # ordinary boundary date
    "2099-12-31",          # ordinary boundary date
)

# Maximum pool size across all operators (for action space third dimension)
_MAX_POOL_SIZE: int = max(
    len(_SPECIAL_NUMERICS),
    len(_SPECIAL_STRINGS),
    1,  # fallback for operators with no pool
)


def _stable_index(field_name: str, pool_size: int) -> int:
    """Return a deterministic pool index based on the field name's character sum."""
    return sum(ord(c) for c in field_name) % pool_size


def _get_pool_for_operator(op: MutationOperator, field_type: str) -> tuple[Any, ...]:
    """Get the appropriate value pool for an operator and field type."""
    if op == MutationOperator.SPECIAL_INJECTION:
        if field_type in ("integer", "number"):
            return _SPECIAL_NUMERICS
        return _SPECIAL_STRINGS
    return ()


# ─────────────────────────────────────────────────────────────────────────────
# Mutation engine
# ─────────────────────────────────────────────────────────────────────────────

class MutationEngine:
    """
    Applies a single mutation operator to one named field within a JSON payload.

    Usage
    -----
    .. code-block:: python

        engine = MutationEngine()
        mutated = engine.apply(
            payload    = {"discount_pct": 10.0, "total_amount": 50.0},
            field_name = "discount_pct",
            operator_id = MutationOperator.BOUNDARY_MAX_OVERFLOW,
            field_spec  = discount_field_spec,   # optional but recommended
        )
        # → {"discount_pct": 101.0, "total_amount": 50.0}
    """

    def apply(
        self,
        payload: dict,
        field_name: str,
        operator_id: int,
        field_spec: FieldSpec | None = None,
        value_index: int = 0,
    ) -> dict:
        """
        Apply mutation *operator_id* to *field_name* in *payload*.

        Returns a deep copy with the mutation applied.  The original *payload*
        dict is **never** modified.

        Parameters
        ----------
        payload      : Source JSON payload dict.
        field_name   : Key of the field to mutate.
        operator_id  : Integer in [0, NUM_OPERATORS).  Values outside this range
                       are wrapped modulo NUM_OPERATORS.
        field_spec   : Optional schema descriptor enabling type-aware boundary
                       values (min/max from OpenAPI spec).
        value_index  : Index into the operator's value pool (for SPECIAL_INJECTION).
                       Values outside range are wrapped modulo pool size.
        """
        mutated = copy.deepcopy(payload)
        op = MutationOperator(int(operator_id) % NUM_OPERATORS)

        # ── FIELD_OMISSION is a structural mutation (always safe) ─────────
        if op == MutationOperator.FIELD_OMISSION:
            mutated.pop(field_name, None)
            return mutated

        # ── NO_OP: return verbatim copy ───────────────────────────────────
        if op == MutationOperator.NO_OP:
            return mutated

        # ── Value-level mutations ─────────────────────────────────────────
        current: Any = mutated.get(field_name)
        field_type: str = (
            field_spec.type
            if field_spec is not None
            else self._infer_json_type(current)
        )

        mutated[field_name] = self._dispatch(
            current, op, field_type, field_name, field_spec, value_index
        )
        return mutated

    # ── Dispatch ─────────────────────────────────────────────────────────────

    def _dispatch(
        self,
        current: Any,
        op: MutationOperator,
        field_type: str,
        field_name: str,
        field_spec: FieldSpec | None,
        value_index: int,
    ) -> Any:
        if op == MutationOperator.RESTORE_FIELD:
            return self._mutate_restore(current, field_name, field_spec)
        if field_type in ("integer", "number"):
            return self._mutate_numeric(current, op, field_spec, value_index)
        if field_type == "string":
            return self._mutate_string(current, op, field_name, field_spec, value_index)
        if field_type == "array":
            return self._mutate_array(current, op, value_index)
        if field_type == "boolean":
            return self._mutate_boolean(current, op, value_index)
        if field_type == "object":
            return self._mutate_object(current, op, value_index)
        # Unknown / null type: degenerate mutations
        return None if op in (MutationOperator.TYPE_CONFUSION, MutationOperator.SPECIAL_INJECTION) else current

    def _mutate_restore(
        self,
        current: Any,
        field_name: str,
        field_spec: FieldSpec | None,
    ) -> Any:
        """Restore field to its baseline/default value from the schema."""
        if field_spec is not None and field_spec.default is not None:
            return field_spec.default
        # Fallback: infer sensible default from type
        ftype = field_spec.type if field_spec is not None else self._infer_json_type(current)
        if ftype in ("integer", "number"):
            return 0
        if ftype == "string":
            return ""
        if ftype == "boolean":
            return False
        if ftype == "array":
            return []
        if ftype == "object":
            return {}
        return None

    # ── Per-type mutators ────────────────────────────────────────────────────

    def _mutate_numeric(
        self,
        current: Any,
        op: MutationOperator,
        field_spec: FieldSpec | None,
        value_index: int,
    ) -> Any:
        minimum: float = (
            float(field_spec.minimum)
            if field_spec is not None and field_spec.minimum is not None
            else 0.0
        )
        maximum: float = (
            float(field_spec.maximum)
            if field_spec is not None and field_spec.maximum is not None
            else 1_000_000.0
        )

        if op == MutationOperator.BOUNDARY_MIN_OVERFLOW:
            return minimum - 1          # underflow: below declared minimum
        if op == MutationOperator.BOUNDARY_MAX_OVERFLOW:
            return maximum + 1          # overflow: above declared maximum
        if op == MutationOperator.TYPE_CONFUSION:
            return "not_a_number"       # string injected into numeric field
        if op == MutationOperator.SPECIAL_INJECTION:
            pool = _SPECIAL_NUMERICS
            idx = value_index % len(pool)
            return pool[idx]
        return current

    def _mutate_string(
        self,
        current: Any,
        op: MutationOperator,
        field_name: str,
        field_spec: FieldSpec | None,
        value_index: int,
    ) -> Any:
        if op == MutationOperator.BOUNDARY_MIN_OVERFLOW:
            return ""                   # empty string: minimum boundary
        if op == MutationOperator.BOUNDARY_MAX_OVERFLOW:
            return "A" * 10_000        # extreme length: maximum boundary
        if op == MutationOperator.TYPE_CONFUSION:
            return 12345               # integer injected into string field
        if op == MutationOperator.SPECIAL_INJECTION:
            pool = _SPECIAL_STRINGS
            idx = value_index % len(pool)
            return pool[idx]
        return current

    def _mutate_array(self, current: Any, op: MutationOperator, value_index: int) -> Any:
        if op == MutationOperator.BOUNDARY_MIN_OVERFLOW:
            return []                   # empty array
        if op == MutationOperator.BOUNDARY_MAX_OVERFLOW:
            return [None] * 100        # extreme-length array of nulls
        if op == MutationOperator.TYPE_CONFUSION:
            return "not_an_array"      # string injected into array field
        if op == MutationOperator.SPECIAL_INJECTION:
            return [None, {}, [], "\x00"]  # mixed special sentinel values
        return current

    def _mutate_boolean(self, current: Any, op: MutationOperator, value_index: int) -> Any:
        if op == MutationOperator.BOUNDARY_MIN_OVERFLOW:
            return False
        if op == MutationOperator.BOUNDARY_MAX_OVERFLOW:
            return True
        if op == MutationOperator.TYPE_CONFUSION:
            return "true"              # string "true" instead of bool
        if op == MutationOperator.SPECIAL_INJECTION:
            return None                # null injected into boolean field
        return current

    def _mutate_object(self, current: Any, op: MutationOperator, value_index: int) -> Any:
        if op == MutationOperator.BOUNDARY_MIN_OVERFLOW:
            return {}                  # empty object
        if op == MutationOperator.BOUNDARY_MAX_OVERFLOW:
            return {str(i): i for i in range(100)}  # large object
        if op == MutationOperator.TYPE_CONFUSION:
            return [1, 2, 3]           # array injected into object field
        if op == MutationOperator.SPECIAL_INJECTION:
            return {"__proto__": {}, "$where": "1=1", "\x00": None}
        return current

    # ── Type inference ────────────────────────────────────────────────────────

    @staticmethod
    def _infer_json_type(value: Any) -> str:
        """
        Infer the JSON Schema primitive type of *value* at runtime.

        Used when no :class:`~core.parser.FieldSpec` is available.
        """
        if isinstance(value, bool):
            return "boolean"   # must come before int — bool subclasses int
        if isinstance(value, int):
            return "integer"
        if isinstance(value, float):
            return "number"
        if isinstance(value, str):
            return "string"
        if isinstance(value, list):
            return "array"
        if isinstance(value, dict):
            return "object"
        return "null"
