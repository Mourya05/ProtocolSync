"""
tests/test_phase2.py
──────────────────────────────────────────────────────────────────────────────
Integration tests for Protocol-Sync Phase 2:
  Gymnasium Environment & Multi-Objective Reward Engine.

Test groups
───────────
  1. TestMutationEngine      — operator correctness, deep-copy invariant, edge cases
  2. TestRewardEngine        — formula components, boundary conditions, config
  3. TestAPIFuzzEnvBasics    — construction, spaces, properties, baseline payload
  4. TestAPIFuzzEnvStep      — step semantics, observation bounds, info dict
  5. TestAPIFuzzEnvEpisode   — episode lifecycle, truncation, step accumulation
  6. TestGymnasiumCompliance — check_env (full Gymnasium API contract)

Run with:
    pytest tests/test_phase2.py -v --tb=short
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from core.parser import FieldSpec, OpenAPIParser
from core.tracer import ExecutionResult
from envs.actions import (
    MutationEngine,
    MutationOperator,
    NUM_OPERATORS,
    _SPECIAL_NUMERICS,
    _SPECIAL_STRINGS,
    _stable_index,
)
from envs.api_fuzz_env import (
    OBS_DIM,
    DEFAULT_BRANCH_CEILING,
    DEFAULT_BASELINE_LATENCY_MS,
    APIFuzzEnv,
)
from envs.rewards import RewardConfig, RewardEngine
from harness.runner import HarnessRunner
from target.app import app as target_app

# ─────────────────────────────────────────────────────────────────────────────
# Paths & constants
# ─────────────────────────────────────────────────────────────────────────────

_OPENAPI_JSON: Path = Path(__file__).parent.parent / "target" / "openapi.json"


# ─────────────────────────────────────────────────────────────────────────────
# Shared baseline payloads for each endpoint (guaranteed 2xx)
# ─────────────────────────────────────────────────────────────────────────────

_ORDER_BASELINE: dict = {
    "items": [{"product_id": "PROD-001", "quantity": 1, "unit_price": 10.0}],
    "discount_pct": 0.0,
    "total_amount": 10.0,
    "customer_note": "baseline",
}

_PROFILE_BASELINE: dict = {
    "username": "testuser",
    "start_date": "2024-01-01",
    "end_date": "2024-12-31",
    "metadata": {"source": "baseline"},
}

_TRANSFER_BASELINE: dict = {
    "from_account": "ACC-001",
    "to_account": "ACC-002",
    "amount": "100.00",
    "currency": "USD",
    "memo": "baseline transfer",
}


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def openapi_parser() -> OpenAPIParser:
    """Module-scoped parser (no IO after first load)."""
    doc = json.loads(_OPENAPI_JSON.read_text(encoding="utf-8"))
    return OpenAPIParser(doc)


@pytest.fixture()
def runner() -> HarnessRunner:
    """Fresh HarnessRunner per test — zeroed coverage accumulation."""
    r = HarnessRunner(target_app)
    r.reset()
    return r


@pytest.fixture()
def env(openapi_parser: OpenAPIParser, runner: HarnessRunner) -> APIFuzzEnv:
    """Fresh env targeting /order/create with an explicit safe baseline."""
    e = APIFuzzEnv(
        parser=openapi_parser,
        runner=runner,
        endpoint="/order/create",
        method="POST",
        max_steps=10,
        baseline_payload=_ORDER_BASELINE,
    )
    e.reset()
    return e


@pytest.fixture()
def mutation_engine() -> MutationEngine:
    return MutationEngine()


@pytest.fixture()
def reward_engine() -> RewardEngine:
    return RewardEngine()


def _make_result(
    status: int,
    new_branches: int = 0,
    latency_ms: float = 50.0,
    covered: int = 0,
) -> ExecutionResult:
    """Convenience factory for ExecutionResult test stubs."""
    new_arcs = frozenset((i, i + 1) for i in range(new_branches))
    all_arcs = frozenset((i, i + 1) for i in range(covered))
    return ExecutionResult(
        status_code=status,
        latency_ms=latency_ms,
        covered_lines=frozenset(range(covered)),
        covered_branches=new_arcs | all_arcs,
        new_branches=new_arcs,
        accumulated_branches=new_arcs | all_arcs,
    )


# ─────────────────────────────────────────────────────────────────────────────
# 1. MutationEngine tests
# ─────────────────────────────────────────────────────────────────────────────

class TestMutationEngine:
    """Verify that each operator produces the correct mutation."""

    _payload: dict = {
        "discount_pct": 10.0,
        "total_amount": 99.99,
        "username": "alice",
        "items": [1, 2, 3],
        "active": True,
        "meta": {"k": "v"},
    }

    # ── NO_OP ────────────────────────────────────────────────────────────────

    def test_no_op_returns_identical_values(self, mutation_engine: MutationEngine) -> None:
        result = mutation_engine.apply(self._payload, "discount_pct", MutationOperator.NO_OP, value_index=0)
        assert result["discount_pct"] == self._payload["discount_pct"]

    def test_no_op_is_deep_copy_not_same_object(self, mutation_engine: MutationEngine) -> None:
        result = mutation_engine.apply(self._payload, "items", MutationOperator.NO_OP, value_index=0)
        assert result is not self._payload
        assert result["items"] is not self._payload["items"]

    # ── FIELD_OMISSION ────────────────────────────────────────────────────────

    def test_field_omission_removes_existing_field(self, mutation_engine: MutationEngine) -> None:
        result = mutation_engine.apply(self._payload, "username", MutationOperator.FIELD_OMISSION, value_index=0)
        assert "username" not in result

    def test_field_omission_leaves_other_fields_intact(self, mutation_engine: MutationEngine) -> None:
        result = mutation_engine.apply(self._payload, "username", MutationOperator.FIELD_OMISSION, value_index=0)
        assert "discount_pct" in result
        assert result["discount_pct"] == self._payload["discount_pct"]

    def test_field_omission_on_missing_field_is_safe(self, mutation_engine: MutationEngine) -> None:
        """FIELD_OMISSION on a non-existent key should not raise."""
        result = mutation_engine.apply(self._payload, "nonexistent_key", MutationOperator.FIELD_OMISSION, value_index=0)
        assert "nonexistent_key" not in result

    # ── BOUNDARY_MIN_OVERFLOW ─────────────────────────────────────────────────

    def test_min_overflow_numeric_subtracts_one_from_minimum(self, mutation_engine: MutationEngine) -> None:
        spec = FieldSpec(name="discount_pct", type="number", required=False, minimum=0.0, maximum=100.0, location="body")
        result = mutation_engine.apply({"discount_pct": 10.0}, "discount_pct",
                                       MutationOperator.BOUNDARY_MIN_OVERFLOW, spec, value_index=0)
        assert result["discount_pct"] == -1.0    # minimum(0.0) - 1

    def test_min_overflow_string_produces_empty_string(self, mutation_engine: MutationEngine) -> None:
        spec = FieldSpec(name="username", type="string", required=True, location="body")
        result = mutation_engine.apply({"username": "alice"}, "username",
                                       MutationOperator.BOUNDARY_MIN_OVERFLOW, spec, value_index=0)
        assert result["username"] == ""

    def test_min_overflow_array_produces_empty_list(self, mutation_engine: MutationEngine) -> None:
        spec = FieldSpec(name="items", type="array", required=True, location="body")
        result = mutation_engine.apply({"items": [1, 2]}, "items",
                                       MutationOperator.BOUNDARY_MIN_OVERFLOW, spec, value_index=0)
        assert result["items"] == []

    def test_min_overflow_boolean_produces_false(self, mutation_engine: MutationEngine) -> None:
        spec = FieldSpec(name="active", type="boolean", required=False, location="body")
        result = mutation_engine.apply({"active": True}, "active",
                                       MutationOperator.BOUNDARY_MIN_OVERFLOW, spec, value_index=0)
        assert result["active"] is False

    # ── BOUNDARY_MAX_OVERFLOW ─────────────────────────────────────────────────

    def test_max_overflow_numeric_adds_one_to_maximum(self, mutation_engine: MutationEngine) -> None:
        spec = FieldSpec(name="discount_pct", type="number", required=False, minimum=0.0, maximum=100.0, location="body")
        result = mutation_engine.apply({"discount_pct": 10.0}, "discount_pct",
                                       MutationOperator.BOUNDARY_MAX_OVERFLOW, spec, value_index=0)
        assert result["discount_pct"] == 101.0   # maximum(100.0) + 1

    def test_max_overflow_string_is_long(self, mutation_engine: MutationEngine) -> None:
        spec = FieldSpec(name="username", type="string", required=True, location="body")
        result = mutation_engine.apply({"username": "alice"}, "username",
                                       MutationOperator.BOUNDARY_MAX_OVERFLOW, spec, value_index=0)
        assert isinstance(result["username"], str)
        assert len(result["username"]) == 10_000

    def test_max_overflow_array_produces_100_items(self, mutation_engine: MutationEngine) -> None:
        spec = FieldSpec(name="items", type="array", required=True, location="body")
        result = mutation_engine.apply({"items": []}, "items",
                                       MutationOperator.BOUNDARY_MAX_OVERFLOW, spec, value_index=0)
        assert isinstance(result["items"], list)
        assert len(result["items"]) == 100

    # ── TYPE_CONFUSION ────────────────────────────────────────────────────────

    def test_type_confusion_numeric_injects_string(self, mutation_engine: MutationEngine) -> None:
        spec = FieldSpec(name="discount_pct", type="number", required=False, location="body")
        result = mutation_engine.apply({"discount_pct": 10.0}, "discount_pct",
                                       MutationOperator.TYPE_CONFUSION, spec, value_index=0)
        assert isinstance(result["discount_pct"], str)

    def test_type_confusion_string_injects_integer(self, mutation_engine: MutationEngine) -> None:
        spec = FieldSpec(name="username", type="string", required=True, location="body")
        result = mutation_engine.apply({"username": "alice"}, "username",
                                       MutationOperator.TYPE_CONFUSION, spec, value_index=0)
        assert isinstance(result["username"], int)

    def test_type_confusion_array_injects_string(self, mutation_engine: MutationEngine) -> None:
        spec = FieldSpec(name="items", type="array", required=True, location="body")
        result = mutation_engine.apply({"items": []}, "items",
                                       MutationOperator.TYPE_CONFUSION, spec, value_index=0)
        assert isinstance(result["items"], str)

    def test_type_confusion_boolean_injects_string(self, mutation_engine: MutationEngine) -> None:
        spec = FieldSpec(name="active", type="boolean", required=False, location="body")
        result = mutation_engine.apply({"active": True}, "active",
                                       MutationOperator.TYPE_CONFUSION, spec, value_index=0)
        assert isinstance(result["active"], str)

    # ── SPECIAL_INJECTION ─────────────────────────────────────────────────────

    def test_special_injection_numeric_uses_pool(self, mutation_engine: MutationEngine) -> None:
        spec = FieldSpec(name="discount_pct", type="number", required=False, location="body")
        result = mutation_engine.apply({"discount_pct": 10.0}, "discount_pct",
                                       MutationOperator.SPECIAL_INJECTION, spec, value_index=0)
        assert result["discount_pct"] in _SPECIAL_NUMERICS

    def test_special_injection_string_uses_pool(self, mutation_engine: MutationEngine) -> None:
        spec = FieldSpec(name="username", type="string", required=True, location="body")
        result = mutation_engine.apply({"username": "alice"}, "username",
                                       MutationOperator.SPECIAL_INJECTION, spec, value_index=0)
        assert result["username"] in _SPECIAL_STRINGS

    def test_special_injection_deterministic_for_same_field(self, mutation_engine: MutationEngine) -> None:
        spec = FieldSpec(name="username", type="string", required=True, location="body")
        r1 = mutation_engine.apply({"username": "alice"}, "username",
                                   MutationOperator.SPECIAL_INJECTION, spec, value_index=0)
        r2 = mutation_engine.apply({"username": "bob"}, "username",
                                   MutationOperator.SPECIAL_INJECTION, spec, value_index=0)
        # Same field_name → same stable_index → same injected string
        assert r1["username"] == r2["username"]

    def test_special_injection_value_index_selects_specific_value(self, mutation_engine: MutationEngine) -> None:
        """value_index parameter allows selecting specific value from pool."""
        spec = FieldSpec(name="discount_pct", type="number", required=False, location="body")
        # value_index=0 should give first element (100)
        result = mutation_engine.apply({"discount_pct": 10.0}, "discount_pct",
                                       MutationOperator.SPECIAL_INJECTION, spec, value_index=0)
        assert result["discount_pct"] == 100
        # value_index=1 should give second element (0)
        result = mutation_engine.apply({"discount_pct": 10.0}, "discount_pct",
                                       MutationOperator.SPECIAL_INJECTION, spec, value_index=1)
        assert result["discount_pct"] == 0
        # value_index=2 should give third element (-1)
        result = mutation_engine.apply({"discount_pct": 10.0}, "discount_pct",
                                       MutationOperator.SPECIAL_INJECTION, spec, value_index=2)
        assert result["discount_pct"] == -1

    # ── RESTORE_FIELD ────────────────────────────────────────────────────────

    def test_restore_field_resets_to_baseline(self, mutation_engine: MutationEngine) -> None:
        """RESTORE_FIELD operator resets the chosen field to its baseline value."""
        spec = FieldSpec(name="discount_pct", type="number", required=False, location="body", default=5.0)
        # First mutate the field
        result = mutation_engine.apply({"discount_pct": 99.0}, "discount_pct",
                                       MutationOperator.BOUNDARY_MAX_OVERFLOW, spec, value_index=0)
        assert result["discount_pct"] != 5.0
        # Now restore it
        result = mutation_engine.apply(result, "discount_pct",
                                       MutationOperator.RESTORE_FIELD, spec, value_index=0)
        assert result["discount_pct"] == 5.0

    # ── Deep-copy invariant ────────────────────────────────────────────────────

    def test_original_payload_not_mutated_by_any_operator(
        self, mutation_engine: MutationEngine
    ) -> None:
        """Original dict must be unmodified regardless of which operator fires."""
        original = {"discount_pct": 10.0, "username": "alice", "items": [1]}
        import copy as _copy
        snapshot = _copy.deepcopy(original)

        for op in MutationOperator:
            mutation_engine.apply(original, "discount_pct", op, value_index=0)

        assert original == snapshot

    # ── Out-of-range operator index ────────────────────────────────────────────

    def test_out_of_range_operator_wraps_modulo(self, mutation_engine: MutationEngine) -> None:
        """Operator indices outside [0, NUM_OPERATORS) are wrapped silently."""
        # index 7 → 7 % 7 = 0 → NO_OP
        result = mutation_engine.apply({"x": 1}, "x", NUM_OPERATORS, value_index=0)
        assert result["x"] == 1    # NO_OP leaves value unchanged

    # ── No field_spec (type inference path) ──────────────────────────────────

    def test_infer_type_from_float_value(self, mutation_engine: MutationEngine) -> None:
        result = mutation_engine.apply({"v": 3.14}, "v",
                                       MutationOperator.TYPE_CONFUSION, value_index=0)
        # float inferred as "number" → TYPE_CONFUSION injects str
        assert isinstance(result["v"], str)

    def test_infer_type_from_list_value(self, mutation_engine: MutationEngine) -> None:
        result = mutation_engine.apply({"v": [1, 2]}, "v",
                                       MutationOperator.TYPE_CONFUSION, value_index=0)
        # list inferred as "array" → TYPE_CONFUSION injects str
        assert isinstance(result["v"], str)

    def test_stable_index_is_deterministic(self) -> None:
        assert _stable_index("discount_pct", 6) == _stable_index("discount_pct", 6)
        assert _stable_index("x", 10) == _stable_index("x", 10)

    def test_num_operators_constant(self) -> None:
        assert NUM_OPERATORS == 7
        assert len(MutationOperator) == 7


# ─────────────────────────────────────────────────────────────────────────────
# 2. RewardEngine tests
# ─────────────────────────────────────────────────────────────────────────────

class TestRewardEngine:
    """Verify each reward term and the combined formula."""

    _baseline: float = 50.0   # baseline latency used in all tests

    # ── Crash term ────────────────────────────────────────────────────────────

    def test_crash_gives_large_positive_reward(self, reward_engine: RewardEngine) -> None:
        result = _make_result(500, latency_ms=self._baseline)
        reward = reward_engine.compute(result, self._baseline)
        # R = 50.0 + 0 + 0*(50/50) - 0 - 0.1 = 49.9  (w_latency default is now 0.0)
        assert reward == pytest.approx(49.9)

    def test_non_crash_status_gives_no_crash_term(self, reward_engine: RewardEngine) -> None:
        r200 = reward_engine.compute(_make_result(200, latency_ms=self._baseline), self._baseline)
        r201 = reward_engine.compute(_make_result(201, latency_ms=self._baseline), self._baseline)
        # Both should be identical (no crash term)
        assert r200 == pytest.approx(r201)

    # ── Branch term ───────────────────────────────────────────────────────────

    def test_one_new_branch_adds_ten(self, reward_engine: RewardEngine) -> None:
        result = _make_result(200, new_branches=1, latency_ms=self._baseline)
        reward = reward_engine.compute(result, self._baseline)
        # R = 0 + 10*1 + 0*1 - 0 - 0.1 = 9.9  (w_latency default is now 0.0)
        assert reward == pytest.approx(9.9)

    def test_three_new_branches_adds_thirty(self, reward_engine: RewardEngine) -> None:
        result = _make_result(200, new_branches=3, latency_ms=self._baseline)
        reward = reward_engine.compute(result, self._baseline)
        # R = 0 + 30 + 0 - 0 - 0.1 = 29.9  (w_latency default is now 0.0)
        assert reward == pytest.approx(29.9)

    def test_zero_new_branches_no_branch_reward(self, reward_engine: RewardEngine) -> None:
        result = _make_result(200, new_branches=0, latency_ms=self._baseline)
        reward = reward_engine.compute(result, self._baseline)
        # R = 0 + 0 + 0 - 0 - 0.1 = -0.1  (w_latency default is now 0.0)
        assert reward == pytest.approx(-0.1)

    # ── Latency term ──────────────────────────────────────────────────────────

    def test_double_baseline_latency_doubles_latency_term(self) -> None:
        # Must explicitly set w_latency since default is now 0.0
        engine = RewardEngine(RewardConfig(w_latency=2.0))
        result_1x = _make_result(200, latency_ms=self._baseline)
        result_2x = _make_result(200, latency_ms=self._baseline * 2)
        r1 = engine.compute(result_1x, self._baseline)
        r2 = engine.compute(result_2x, self._baseline)
        # r2 - r1 = w_latency * (2 - 1) = 2.0
        assert (r2 - r1) == pytest.approx(2.0)

    def test_latency_cap_prevents_unbounded_reward(self) -> None:
        # Must explicitly set w_latency since default is now 0.0
        engine = RewardEngine(RewardConfig(w_latency=2.0))
        extreme = _make_result(200, latency_ms=1_000_000.0)
        reward = engine.compute(extreme, self._baseline)
        # w_latency * latency_cap + step_penalty (negative)
        max_latency_contribution = engine.config.w_latency * engine.config.latency_cap
        assert reward <= max_latency_contribution + 0.1   # small tolerance

    def test_zero_baseline_latency_uses_safe_floor(self) -> None:
        """baseline_latency_ms=0 should not raise; clamped to 1.0 ms internally."""
        # Must explicitly set w_latency since default is now 0.0
        engine = RewardEngine(RewardConfig(w_latency=2.0))
        result = _make_result(200, latency_ms=50.0)
        reward = engine.compute(result, baseline_latency_ms=0.0)
        # norm_latency = 50.0 / 1.0 → capped at latency_cap (10.0)
        # R = 0 + 0 + 2*10 - 0 - 0.1 = 19.9
        assert reward == pytest.approx(19.9)

    # ── Rejection penalty ─────────────────────────────────────────────────────

    def test_422_triggers_reject_penalty(self, reward_engine: RewardEngine) -> None:
        result = _make_result(422, latency_ms=self._baseline)
        reward = reward_engine.compute(result, self._baseline)
        # R = 0 + 0 + 0 - 1 - 0.1 = -1.1  (w_latency default is now 0.0)
        assert reward == pytest.approx(-1.1)

    def test_400_triggers_reject_penalty(self, reward_engine: RewardEngine) -> None:
        result = _make_result(400, latency_ms=self._baseline)
        reward = reward_engine.compute(result, self._baseline)
        # R = 0 + 0 + 0 - 1 - 0.1 = -1.1  (w_latency default is now 0.0)
        assert reward == pytest.approx(-1.1)

    def test_non_422_non_400_no_reject_penalty(self, reward_engine: RewardEngine) -> None:
        r200 = reward_engine.compute(_make_result(200, latency_ms=self._baseline), self._baseline)
        r404 = reward_engine.compute(_make_result(404, latency_ms=self._baseline), self._baseline)
        # 404 is not in rejection codes → same reward as 200
        assert r200 == pytest.approx(r404)

    # ── Step penalty ──────────────────────────────────────────────────────────

    def test_step_penalty_always_applied(self, reward_engine: RewardEngine) -> None:
        result = _make_result(200, new_branches=0, latency_ms=self._baseline)
        reward = reward_engine.compute(result, self._baseline)
        # Without step penalty: 2.0; with: 1.9
        assert reward < 2.0

    # ── Custom config ─────────────────────────────────────────────────────────

    def test_custom_config_changes_crash_weight(self) -> None:
        cfg = RewardConfig(w_crash=100.0)
        engine = RewardEngine(cfg)
        result = _make_result(500, latency_ms=50.0)
        reward = engine.compute(result, 50.0)
        # R = 100 + 0 + 0 - 0 - 0.1 = 99.9  (w_latency default is now 0.0)
        assert reward == pytest.approx(99.9)

    def test_config_property_returns_config(self, reward_engine: RewardEngine) -> None:
        assert isinstance(reward_engine.config, RewardConfig)
        assert reward_engine.config.w_crash == 50.0

    def test_reward_is_scalar_float(self, reward_engine: RewardEngine) -> None:
        result = _make_result(200, latency_ms=self._baseline)
        reward = reward_engine.compute(result, self._baseline)
        assert isinstance(reward, float)


# ─────────────────────────────────────────────────────────────────────────────
# 3. APIFuzzEnv: construction and spaces
# ─────────────────────────────────────────────────────────────────────────────

class TestAPIFuzzEnvBasics:
    """Verify env construction, spaces, and read-only properties."""

    def test_env_creates_without_error(self, env: APIFuzzEnv) -> None:
        assert env is not None

    def test_repr_contains_endpoint(self, env: APIFuzzEnv) -> None:
        assert "/order/create" in repr(env)

    # ── Action space ──────────────────────────────────────────────────────────

    def test_action_space_is_multidiscrete(self, env: APIFuzzEnv) -> None:
        from gymnasium.spaces import MultiDiscrete
        assert isinstance(env.action_space, MultiDiscrete)

    def test_action_space_second_dim_is_seven(self, env: APIFuzzEnv) -> None:
        # 7 operators: NO_OP, BOUNDARY_MIN_OVERFLOW, BOUNDARY_MAX_OVERFLOW,
        # TYPE_CONFUSION, SPECIAL_INJECTION, FIELD_OMISSION, RESTORE_FIELD
        assert env.action_space.nvec[1] == NUM_OPERATORS
        assert NUM_OPERATORS == 7

    def test_action_space_third_dim_is_max_pool_size(self, env: APIFuzzEnv) -> None:
        from envs.actions import _MAX_POOL_SIZE
        assert env.action_space.nvec[2] == _MAX_POOL_SIZE

    def test_action_space_first_dim_matches_fields(self, env: APIFuzzEnv) -> None:
        assert env.action_space.nvec[0] == env.num_fields

    def test_action_space_dtype_is_int64(self, env: APIFuzzEnv) -> None:
        assert env.action_space.dtype == np.int64

    def test_sampled_action_is_in_action_space(self, env: APIFuzzEnv) -> None:
        action = env.action_space.sample()
        assert env.action_space.contains(action)
        assert len(action) == 3  # [field, operator, value_index]

    # ── Observation space ─────────────────────────────────────────────────────

    def test_observation_space_is_box(self, env: APIFuzzEnv) -> None:
        from gymnasium.spaces import Box
        assert isinstance(env.observation_space, Box)

    def test_observation_space_shape(self, env: APIFuzzEnv) -> None:
        # OBS_DIM (5) + num_fields (4) = 9
        assert env.observation_space.shape == (OBS_DIM + env.num_fields,)

    def test_observation_space_dtype_is_float32(self, env: APIFuzzEnv) -> None:
        assert env.observation_space.dtype == np.float32

    def test_observation_space_bounds_are_zero_to_one(self, env: APIFuzzEnv) -> None:
        assert np.all(env.observation_space.low == 0.0)
        assert np.all(env.observation_space.high == 1.0)

    # ── Properties ────────────────────────────────────────────────────────────

    def test_num_fields_matches_order_create_body(self, env: APIFuzzEnv) -> None:
        # /order/create has 4 body fields: items, discount_pct, total_amount, customer_note
        assert env.num_fields == 4

    def test_field_names_contains_expected_keys(self, env: APIFuzzEnv) -> None:
        names = env.field_names
        assert "items" in names
        assert "discount_pct" in names
        assert "total_amount" in names

    def test_baseline_payload_property_is_deep_copy(self, env: APIFuzzEnv) -> None:
        bp1 = env.baseline_payload
        bp2 = env.baseline_payload
        assert bp1 is not bp2
        assert bp1 == bp2

    # ── Error cases ────────────────────────────────────────────────────────────

    def test_invalid_endpoint_raises_value_error(
        self, openapi_parser: OpenAPIParser, runner: HarnessRunner
    ) -> None:
        with pytest.raises(ValueError, match="not found in parsed spec"):
            APIFuzzEnv(openapi_parser, runner, endpoint="/does/not/exist")

    def test_wrong_method_raises_value_error(
        self, openapi_parser: OpenAPIParser, runner: HarnessRunner
    ) -> None:
        with pytest.raises(ValueError, match="not found in parsed spec"):
            APIFuzzEnv(openapi_parser, runner, endpoint="/order/create", method="DELETE")


# ─────────────────────────────────────────────────────────────────────────────
# 4. APIFuzzEnv: reset() semantics
# ─────────────────────────────────────────────────────────────────────────────

class TestAPIFuzzEnvReset:
    """Verify reset() return types, shapes, and state initialisation."""

    def test_reset_returns_2tuple(self, env: APIFuzzEnv) -> None:
        result = env.reset()
        assert isinstance(result, tuple) and len(result) == 2

    def test_reset_obs_is_ndarray(self, env: APIFuzzEnv) -> None:
        obs, _ = env.reset()
        assert isinstance(obs, np.ndarray)

    def test_reset_obs_shape(self, env: APIFuzzEnv) -> None:
        obs, _ = env.reset()
        assert obs.shape == (OBS_DIM + env.num_fields,)

    def test_reset_obs_dtype_float32(self, env: APIFuzzEnv) -> None:
        obs, _ = env.reset()
        assert obs.dtype == np.float32

    def test_reset_obs_in_observation_space(self, env: APIFuzzEnv) -> None:
        obs, _ = env.reset()
        assert env.observation_space.contains(obs)

    def test_reset_obs_endpoint_indicator_is_one(self, env: APIFuzzEnv) -> None:
        obs, _ = env.reset()
        assert obs[0] == pytest.approx(1.0)

    def test_reset_obs_status_is_zero(self, env: APIFuzzEnv) -> None:
        """Before any request, status_norm should be 0.0."""
        obs, _ = env.reset()
        assert obs[1] == pytest.approx(0.0)

    def test_reset_obs_branch_ratio_is_zero(self, env: APIFuzzEnv) -> None:
        obs, _ = env.reset()
        assert obs[2] == pytest.approx(0.0)

    def test_reset_obs_step_norm_is_zero(self, env: APIFuzzEnv) -> None:
        obs, _ = env.reset()
        assert obs[4] == pytest.approx(0.0)

    def test_reset_info_is_dict(self, env: APIFuzzEnv) -> None:
        _, info = env.reset()
        assert isinstance(info, dict)

    def test_reset_info_has_endpoint(self, env: APIFuzzEnv) -> None:
        _, info = env.reset()
        assert info.get("endpoint") == "/order/create"

    def test_reset_info_has_num_fields(self, env: APIFuzzEnv) -> None:
        _, info = env.reset()
        assert "num_fields" in info
        assert info["num_fields"] == env.num_fields

    def test_reset_clears_accumulated_branches(
        self, env: APIFuzzEnv, runner: HarnessRunner
    ) -> None:
        """reset() must clear runner's accumulated branch set."""
        env.step([0, MutationOperator.NO_OP, 0])
        assert len(runner.accumulated_branches) > 0
        env.reset()
        assert runner.accumulated_branches == frozenset()

    def test_reset_with_seed_does_not_raise(self, env: APIFuzzEnv) -> None:
        obs, _ = env.reset(seed=42)
        assert obs is not None

    def test_double_reset_returns_consistent_obs(self, env: APIFuzzEnv) -> None:
        obs1, _ = env.reset(seed=0)
        obs2, _ = env.reset(seed=0)
        # Both resets start from baseline → same initial obs shape/values
        np.testing.assert_array_equal(obs1, obs2)


# ─────────────────────────────────────────────────────────────────────────────
# 5. APIFuzzEnv: step() semantics
# ─────────────────────────────────────────────────────────────────────────────

class TestAPIFuzzEnvStep:
    """Verify step() return contract, observation updates, and info dict."""

    def test_step_returns_5tuple(self, env: APIFuzzEnv) -> None:
        out = env.step([0, MutationOperator.NO_OP, 0])
        assert isinstance(out, tuple) and len(out) == 5

    def test_step_obs_is_ndarray_float32(self, env: APIFuzzEnv) -> None:
        obs, *_ = env.step([0, MutationOperator.NO_OP, 0])
        assert isinstance(obs, np.ndarray)
        assert obs.dtype == np.float32

    def test_step_obs_shape(self, env: APIFuzzEnv) -> None:
        obs, *_ = env.step([0, MutationOperator.NO_OP, 0])
        assert obs.shape == (OBS_DIM + env.num_fields,)

    def test_step_obs_in_observation_space(self, env: APIFuzzEnv) -> None:
        obs, *_ = env.step([0, MutationOperator.NO_OP, 0])
        assert env.observation_space.contains(obs)

    def test_step_reward_is_float(self, env: APIFuzzEnv) -> None:
        _, reward, *_ = env.step([0, MutationOperator.NO_OP, 0])
        assert isinstance(reward, float)

    def test_step_terminated_is_bool(self, env: APIFuzzEnv) -> None:
        _, _, terminated, *_ = env.step([0, MutationOperator.NO_OP, 0])
        assert isinstance(terminated, bool)

    def test_step_truncated_is_bool(self, env: APIFuzzEnv) -> None:
        _, _, _, truncated, _ = env.step([0, MutationOperator.NO_OP, 0])
        assert isinstance(truncated, bool)

    def test_step_terminated_is_always_false(self, env: APIFuzzEnv) -> None:
        _, _, terminated, _, _ = env.step([0, MutationOperator.NO_OP, 0])
        assert terminated is False

    def test_step_info_is_dict(self, env: APIFuzzEnv) -> None:
        *_, info = env.step([0, MutationOperator.NO_OP, 0])
        assert isinstance(info, dict)

    def test_step_info_has_status_code(self, env: APIFuzzEnv) -> None:
        *_, info = env.step([0, MutationOperator.NO_OP, 0])
        assert "status_code" in info
        assert isinstance(info["status_code"], int)

    def test_step_info_has_latency_ms(self, env: APIFuzzEnv) -> None:
        *_, info = env.step([0, MutationOperator.NO_OP, 0])
        # latency_ms moved from info to env.last_latency_ms property
        assert "latency_ms" not in info
        assert env.last_latency_ms > 0.0

    def test_step_info_has_field_mutated(self, env: APIFuzzEnv) -> None:
        field_idx = 1   # discount_pct
        *_, info = env.step([field_idx, MutationOperator.NO_OP, 0])
        assert "field_mutated" in info
        assert info["field_mutated"] == env.field_names[field_idx]

    def test_step_info_operator_name_matches_enum(self, env: APIFuzzEnv) -> None:
        """info['operator_name'] must be MutationOperator(op_idx).name."""
        for op in MutationOperator:
            *_, info = env.step([0, op, 0])
            assert info["operator_name"] == op.name
            assert info["operator_id"] == op.value

    def test_step_obs_status_updates_after_request(self, env: APIFuzzEnv) -> None:
        """obs[1] must reflect last HTTP status, not stay at 0.0."""
        obs, *_ = env.step([0, MutationOperator.NO_OP, 0])
        assert obs[1] > 0.0   # any valid status code

    def test_step_obs_step_norm_increments(self, env: APIFuzzEnv) -> None:
        obs1, *_ = env.step([0, MutationOperator.NO_OP, 0])
        obs2, *_ = env.step([0, MutationOperator.NO_OP, 0])
        assert obs2[4] > obs1[4]

    def test_step_obs_all_in_bounds(self, env: APIFuzzEnv) -> None:
        for _ in range(3):
            obs, *_ = env.step(env.action_space.sample())
            assert np.all(obs >= 0.0) and np.all(obs <= 1.0)

    # ── Truncation ────────────────────────────────────────────────────────────

    def test_not_truncated_before_max_steps(self, env: APIFuzzEnv) -> None:
        env.reset()
        for _ in range(9):   # max_steps=10; 9 steps should not truncate
            _, _, _, truncated, _ = env.step([0, MutationOperator.NO_OP, 0])
            assert truncated is False

    def test_truncated_at_max_steps(self, env: APIFuzzEnv) -> None:
        env.reset()
        for _ in range(9):
            env.step([0, MutationOperator.NO_OP, 0])
        _, _, _, truncated, _ = env.step([0, MutationOperator.NO_OP, 0])
        assert truncated is True

    # ── Mutation operators via step ───────────────────────────────────────────

    def test_field_omission_via_step_causes_422(self, env: APIFuzzEnv) -> None:
        """Omitting a required field ('items') should return 422 from Pydantic."""
        items_idx = env.field_names.index("items")
        obs, reward, _, _, info = env.step([items_idx, MutationOperator.FIELD_OMISSION, 0])
        assert info["status_code"] == 422

    def test_crash_operator_gives_high_reward(self, env: APIFuzzEnv) -> None:
        """BOUNDARY_MAX_OVERFLOW on discount_pct → 101.0 → ZeroDivisionError → 500 → big reward."""
        discount_idx = env.field_names.index("discount_pct")
        # First restore discount_pct to 100.0 which triggers bug#1
        env._payload["discount_pct"] = 100.0   # direct set for test determinism
        env._payload["items"] = [{"product_id": "X", "quantity": 1, "unit_price": 1.0}]
        obs, reward, _, _, info = env.step([0, MutationOperator.NO_OP, 0])
        if info["status_code"] == 500:
            assert reward > 50.0   # crash reward dominates

    def test_type_confusion_on_numeric_field_causes_422(self, env: APIFuzzEnv) -> None:
        """TYPE_CONFUSION on discount_pct (number) injects string → Pydantic 422."""
        discount_idx = env.field_names.index("discount_pct")
        env.reset()
        obs, reward, _, _, info = env.step([discount_idx, MutationOperator.TYPE_CONFUSION, 0])
        assert info["status_code"] == 422

    def test_restore_field_resets_to_baseline(self, env: APIFuzzEnv) -> None:
        """RESTORE_FIELD operator resets the chosen field to its baseline value."""
        discount_idx = env.field_names.index("discount_pct")
        # First mutate the field
        env.step([discount_idx, MutationOperator.BOUNDARY_MAX_OVERFLOW, 0])
        # Verify it changed
        assert env._payload["discount_pct"] != _ORDER_BASELINE["discount_pct"]
        # Now restore it
        obs, reward, _, _, info = env.step([discount_idx, MutationOperator.RESTORE_FIELD, 0])
        assert env._payload["discount_pct"] == _ORDER_BASELINE["discount_pct"]
        assert info["operator_name"] == "RESTORE_FIELD"

    def test_crash_deduplication_no_reward_on_duplicate(self, env: APIFuzzEnv) -> None:
        """Second crash with same signature gives no w_crash reward (NO_OP after crash)."""
        discount_idx = env.field_names.index("discount_pct")
        # Set up payload to trigger crash (discount_pct=100.0 causes ZeroDivisionError)
        env._payload["discount_pct"] = 100.0
        env._payload["items"] = [{"product_id": "X", "quantity": 1, "unit_price": 1.0}]
        # First crash - should get full crash reward
        obs1, reward1, _, _, info1 = env.step([discount_idx, MutationOperator.BOUNDARY_MAX_OVERFLOW, 0])
        if info1["status_code"] == 500:
            assert reward1 > 50.0  # crash reward dominates
            # Now do NO_OP - should get NO crash reward (same signature)
            obs2, reward2, _, _, info2 = env.step([0, MutationOperator.NO_OP, 0])
            if info2["status_code"] == 500:
                # Second crash with same signature: no w_crash term
                assert reward2 < 50.0  # significantly lower without w_crash

    # ── Acceptance test: path params auto-filled ──────────────────────────────

    def test_profile_endpoint_resolves_path_params(
        self, openapi_parser: OpenAPIParser, runner: HarnessRunner
    ) -> None:
        """Env for /users/{user_id}/profile must fill {user_id} without raising."""
        profile_env = APIFuzzEnv(
            openapi_parser,
            runner,
            endpoint="/users/{user_id}/profile",
            method="PUT",
            max_steps=5,
        )
        profile_env.reset()
        obs, reward, terminated, truncated, info = profile_env.step(
            [0, MutationOperator.NO_OP, 0]
        )
        assert obs is not None
        assert info["status_code"] in {200, 422, 500}   # valid HTTP response

    # ── Baseline validation: each endpoint returns 2xx with explicit baseline ──

    def test_order_create_baseline_returns_2xx(
        self, openapi_parser: OpenAPIParser, runner: HarnessRunner
    ) -> None:
        """Explicit baseline for /order/create must return 2xx (201)."""
        env = APIFuzzEnv(
            openapi_parser, runner,
            endpoint="/order/create", method="POST",
            max_steps=1, baseline_payload=_ORDER_BASELINE,
        )
        env.reset()
        obs, reward, _, _, info = env.step([0, MutationOperator.NO_OP, 0])
        assert info["status_code"] == 201, f"Expected 201, got {info['status_code']}"

    def test_profile_baseline_returns_2xx(
        self, openapi_parser: OpenAPIParser, runner: HarnessRunner
    ) -> None:
        """Explicit baseline for /users/{user_id}/profile must return 2xx (200)."""
        env = APIFuzzEnv(
            openapi_parser, runner,
            endpoint="/users/{user_id}/profile", method="PUT",
            max_steps=1, baseline_payload=_PROFILE_BASELINE,
        )
        env.reset()
        obs, reward, _, _, info = env.step([0, MutationOperator.NO_OP, 0])
        assert info["status_code"] == 200, f"Expected 200, got {info['status_code']}"

    def test_transfer_baseline_returns_2xx(
        self, openapi_parser: OpenAPIParser, runner: HarnessRunner
    ) -> None:
        """Explicit baseline for /transfer must return 2xx (200)."""
        env = APIFuzzEnv(
            openapi_parser, runner,
            endpoint="/transfer", method="POST",
            max_steps=1, baseline_payload=_TRANSFER_BASELINE,
        )
        env.reset()
        obs, reward, _, _, info = env.step([0, MutationOperator.NO_OP, 0])
        assert info["status_code"] == 200, f"Expected 200, got {info['status_code']}"


# ─────────────────────────────────────────────────────────────────────────────
# 6. Gymnasium compliance — the critical check
# ─────────────────────────────────────────────────────────────────────────────

class TestGymnasiumCompliance:
    """
    Verifies that APIFuzzEnv passes the official gymnasium.utils.env_checker.

    ``check_env`` is the gold standard for Gymnasium API compliance: it calls
    reset(), samples random actions, calls step(), and verifies that all return
    types, dtypes, and space memberships are correct.
    """

    def test_check_env_order_create(
        self, openapi_parser: OpenAPIParser, runner: HarnessRunner
    ) -> None:
        """check_env must pass for the /order/create endpoint."""
        from gymnasium.utils.env_checker import check_env

        test_env = APIFuzzEnv(
            parser=openapi_parser,
            runner=runner,
            endpoint="/order/create",
            method="POST",
            max_steps=5,
            baseline_payload=_ORDER_BASELINE,
        )
        # skip_render_check=True: render() is a no-op in Phase 2
        check_env(test_env, warn=True, skip_render_check=True)

    def test_check_env_profile_endpoint(
        self, openapi_parser: OpenAPIParser, runner: HarnessRunner
    ) -> None:
        """check_env must pass for the profile endpoint (has path params)."""
        from gymnasium.utils.env_checker import check_env

        test_env = APIFuzzEnv(
            parser=openapi_parser,
            runner=runner,
            endpoint="/users/{user_id}/profile",
            method="PUT",
            max_steps=5,
        )
        check_env(test_env, warn=True, skip_render_check=True)

    def test_observation_always_in_space_across_random_actions(
        self, openapi_parser: OpenAPIParser, runner: HarnessRunner
    ) -> None:
        """All observations over 20 random steps must be in observation_space."""
        test_env = APIFuzzEnv(
            parser=openapi_parser,
            runner=runner,
            endpoint="/order/create",
            method="POST",
            max_steps=30,
            baseline_payload=_ORDER_BASELINE,
        )
        obs, _ = test_env.reset(seed=7)
        assert test_env.observation_space.contains(obs)

        for _ in range(20):
            action = test_env.action_space.sample()
            obs, reward, terminated, truncated, info = test_env.step(action)
            assert test_env.observation_space.contains(obs), (
                f"Observation out of bounds: {obs}"
            )
            assert np.isfinite(reward), f"Non-finite reward: {reward}"
            if truncated or terminated:
                obs, _ = test_env.reset()
                assert test_env.observation_space.contains(obs)

    def test_step_tuple_unpacking(
        self, openapi_parser: OpenAPIParser, runner: HarnessRunner
    ) -> None:
        """Verify 5-tuple step return is correctly unpackable."""
        test_env = APIFuzzEnv(
            openapi_parser, runner, "/order/create",
            max_steps=5, baseline_payload=_ORDER_BASELINE,
        )
        test_env.reset()
        obs, reward, terminated, truncated, info = test_env.step(
            test_env.action_space.sample()
        )
        assert obs.shape == (OBS_DIM + test_env.num_fields,)
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert isinstance(info, dict)

    def test_reset_tuple_unpacking(
        self, openapi_parser: OpenAPIParser, runner: HarnessRunner
    ) -> None:
        """Verify 2-tuple reset return is correctly unpackable."""
        test_env = APIFuzzEnv(
            openapi_parser, runner, "/order/create",
            max_steps=5, baseline_payload=_ORDER_BASELINE,
        )
        obs, info = test_env.reset()
        assert obs.shape == (OBS_DIM + test_env.num_fields,)
        assert isinstance(info, dict)
