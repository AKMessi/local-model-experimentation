"""
Deterministic 12-task Quality x Wall-Clock Evaluation Suite.
Covers 4 domains:
  1. Executable Python Coding & Debugging (4 tasks, subprocess unit-test verified)
  2. Hard Multi-Step Math & Logic (4 tasks, exact numeric verification)
  3. Strict Tool-Calling / JSON Schema & Loop Detection (2 tasks)
  4. Long-Context Multi-File Codebase Comprehension (~5.5K tokens, 2 tasks)
"""

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path


def extract_python_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1].strip()
    return text.strip()


def run_python_tests(code: str, test_harness: str, timeout: int = 8) -> tuple[bool, str]:
    full_script = code + "\n\n" + test_harness
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(full_script)
        tmp_path = Path(tf.name)
    try:
        proc = subprocess.run(
            [sys.executable, str(tmp_path)],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if proc.returncode == 0:
            return True, "PASS"
        return False, (proc.stderr or proc.stdout)[-400:]
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT"
    except Exception as e:
        return False, f"ERR: {e}"
    finally:
        tmp_path.unlink(missing_ok=True)


def extract_final_number(text: str) -> str | None:
    # Prefer \boxed{...} or "FINAL ANSWER: ..."
    m = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if m:
        return m[-1].strip().replace(",", "").replace(" ", "")
    m = re.findall(r"FINAL\s*ANSWER\s*[:=]\s*([-+]?\d+(?:/\d+|\.\d+)?)", text, flags=re.IGNORECASE)
    if m:
        return m[-1].strip()
    nums = re.findall(r"[-+]?\d+(?:/\d+|\.\d+)?", text)
    return nums[-1] if nums else None


def detect_repetition_loop(text: str) -> bool:
    if len(text) < 240:
        return False
    # Check if any 40-char substring repeats >= 4 times in tail
    tail = text[-1200:]
    seen: dict[str, int] = {}
    step = 10
    for i in range(0, max(0, len(tail) - 40), step):
        seg = tail[i : i + 40]
        if len(seg.strip()) < 15:
            continue
        seen[seg] = seen.get(seg, 0) + 1
        if seen[seg] >= 4:
            return True
    return False


def build_long_context_repo() -> str:
    """Deterministic ~5,500-token synthetic multi-module Python codebase with 2 buried issues."""
    modules = []
    for idx in range(1, 26):
        if idx == 9:
            modules.append(
                """# FILE: services/shard_router.py
from dataclasses import dataclass
from typing import Dict, List

SHARD_EPOCH_SALT = 73917
MAX_REBALANCING_BATCH = 64

@dataclass
class ShardSlot:
    slot_id: int
    owner_node: str
    weight_q8: int
    pinned: bool = False

class ShardRouter:
    def __init__(self, nodes: List[str]):
        self.nodes = list(nodes)
        self.slots: Dict[int, ShardSlot] = {}
        self.audit_token = "KESTREL-4928-ZETA"

    def route_key(self, key_hash: int) -> str:
        # Note: off-by-one bug is NOT here; check quorum_reconciler.py
        idx = (key_hash ^ SHARD_EPOCH_SALT) % len(self.nodes)
        return self.nodes[idx]

    def assign(self, slot_id: int, node: str, weight: int) -> None:
        self.slots[slot_id] = ShardSlot(slot_id, node, weight)
"""
            )
        elif idx == 19:
            modules.append(
                """# FILE: services/quorum_reconciler.py
from typing import Dict, List, Tuple

class QuorumReconciler:
    def __init__(self, replica_count: int):
        self.replica_count = replica_count
        self.quorum_size = (replica_count // 2) + 1
        self.committed_versions: Dict[str, int] = {}

    def apply_votes(self, key: str, votes: List[Tuple[str, int]]) -> bool:
        # BUG: counts duplicate votes from the same node_id instead of unique nodes!
        # Also compares strict '>' instead of '>=' against quorum_size!
        counts: Dict[int, int] = {}
        for _node_id, version in votes:
            counts[version] = counts.get(version, 0) + 1
            if counts[version] > self.quorum_size:
                self.committed_versions[key] = version
                return True
        return False
"""
            )
        else:
            modules.append(
                f"""# FILE: services/worker_module_{idx:02d}.py
import hashlib
from typing import Dict, List, Optional

MODULE_{idx:02d}_VERSION = "2.{idx}.4"
DEFAULT_TIMEOUT_MS_{idx:02d} = {150 + idx * 17}

class WorkerPipeline{idx:02d}:
    def __init__(self, region: str = "us-west-{idx % 4}", capacity: int = {32 + idx}):
        self.region = region
        self.capacity = capacity
        self.buffer: List[Dict[str, object]] = []
        self.metrics: Dict[str, int] = {{"processed": 0, "dropped": 0, "retried": 0}}

    def enqueue(self, payload: Dict[str, object], priority: int = 1) -> bool:
        if len(self.buffer) >= self.capacity:
            self.metrics["dropped"] += 1
            return False
        digest = hashlib.sha256(str(payload).encode("utf-8")).hexdigest()[:12]
        self.buffer.append({{"id": digest, "priority": priority, "payload": payload}})
        return True

    def drain_batch(self, max_items: int = 8) -> List[Dict[str, object]]:
        self.buffer.sort(key=lambda item: -int(item["priority"]))
        batch = self.buffer[:max_items]
        self.buffer = self.buffer[max_items:]
        self.metrics["processed"] += len(batch)
        return batch

    def health_summary(self) -> Dict[str, object]:
        return {{
            "module": "worker_module_{idx:02d}",
            "version": MODULE_{idx:02d}_VERSION,
            "queued": len(self.buffer),
            "metrics": dict(self.metrics),
        }}
"""
            )
    return "\n\n".join(modules)


LONG_REPO = build_long_context_repo()

TASKS = [
    # ---------- 1. EXECUTABLE CODING (4 TASKS) ----------
    {
        "id": "code_weighted_intervals",
        "category": "coding",
        "prompt": (
            "Write a Python function `max_profit_schedule(intervals)` where `intervals` is a list of "
            "`(start, end, profit)` tuples with integer coordinates (`start < end`, `profit >= 0`). "
            "Two intervals are non-overlapping if one ends at or before the other starts (`end_i <= start_j`). "
            "Return `(max_profit, chosen_indices)` where `chosen_indices` is the sorted list of original 0-based "
            "indices achieving `max_profit` (any optimal subset if tied). Must run in O(n log n) time. "
            "Output ONLY a single Python code block."
        ),
        "grade": lambda out: run_python_tests(
            extract_python_code(out),
            """
import random
# Test 1: basic
p, idxs = max_profit_schedule([(1, 3, 50), (2, 4, 10), (3, 5, 40), (3, 6, 70)])
assert p == 120, f"got {p}"
assert idxs == [0, 3], f"got {idxs}"
# Test 2: empty
assert max_profit_schedule([]) == (0, [])
# Test 3: touching boundaries & unsorted input
arr = [(5, 8, 20), (1, 2, 10), (2, 5, 30), (1, 8, 55)]
p, idxs = max_profit_schedule(arr)
assert p == 60, f"got {p}"
assert sum(arr[i][2] for i in idxs) == 60
chosen = sorted([arr[i] for i in idxs])
for a, b in zip(chosen, chosen[1:]):
    assert a[1] <= b[0]
# Test 4: stress O(n log n) with n=10000
rng = random.Random(7)
big = [(s, s + rng.randint(1, 20), rng.randint(1, 100)) for s in [rng.randint(0, 5000) for _ in range(10000)]]
p, idxs = max_profit_schedule(big)
assert p == sum(big[i][2] for i in idxs)
chosen = sorted([big[i] for i in idxs])
for a, b in zip(chosen, chosen[1:]):
    assert a[1] <= b[0]
print("OK")
""",
        ),
    },
    {
        "id": "code_expr_parser",
        "category": "coding",
        "prompt": (
            "Write a Python function `eval_expr(expr: str) -> float` WITHOUT using `eval`, `exec`, or `ast`. "
            "Support integers/floats, `+`, `-`, `*`, `/`, right-associative `**`, unary `+` and `-` "
            "(note Python precedence: `-2**2 == -4`, `2**-3 == 0.125`, `2**3**2 == 512`), parentheses, and whitespace. "
            "Output ONLY a single Python code block."
        ),
        "grade": lambda out: run_python_tests(
            extract_python_code(out),
            """
import math
# Ensure no eval/exec/ast cheats
src = open(__file__, encoding='utf-8').read().split('# Ensure no eval')[0]
for banned in ['eval(', 'exec(', 'import ast', 'from ast']:
    assert banned not in src, f"banned {banned}"
cases = [
    ("1 + 2 * 3", 7.0),
    ("(1 + 2) * 3", 9.0),
    ("-2**2", -4.0),
    ("(-2)**2", 4.0),
    ("2**3**2", 512.0),
    ("2**-3", 0.125),
    ("--5 + -3 * (2 - 4)", 11.0),
    ("3.5 * 2 - 1.5 / 0.5", 4.0),
    ("10 - 3 - 2", 5.0),
    ("24 / 6 / 2", 2.0),
]
for e, expected in cases:
    got = eval_expr(e)
    assert math.isclose(got, expected, rel_tol=1e-9), f"{e}: got {got}, expected {expected}"
print("OK")
""",
        ),
    },
    {
        "id": "code_state_dijkstra",
        "category": "coding",
        "prompt": (
            "Write a Python function `min_cost_path(n, edges, start, target, max_skips)` for a directed weighted graph "
            "with nodes `0..n-1` and `edges` as `(u, v, weight)` (`weight >= 0`). You may traverse at most `max_skips` "
            "edges for free (cost 0 instead of `weight`). Return the minimum total cost from `start` to `target`, "
            "or `-1` if unreachable. Output ONLY a single Python code block."
        ),
        "grade": lambda out: run_python_tests(
            extract_python_code(out),
            """
assert min_cost_path(4, [(0,1,10),(1,2,10),(2,3,10),(0,3,25)], 0, 3, 0) == 25
assert min_cost_path(4, [(0,1,10),(1,2,10),(2,3,10),(0,3,25)], 0, 3, 1) == 0
assert min_cost_path(5, [(0,1,5),(1,2,100),(2,3,5),(3,4,100),(0,4,50)], 0, 4, 1) == 0
assert min_cost_path(5, [(0,1,4),(1,2,10),(2,3,4),(3,4,10)], 0, 4, 1) == 18
assert min_cost_path(5, [(0,1,4),(1,2,10),(2,3,4),(3,4,10)], 0, 4, 2) == 8
assert min_cost_path(3, [(0,1,5)], 0, 2, 2) == -1
assert min_cost_path(1, [], 0, 0, 0) == 0
print("OK")
""",
        ),
    },
    {
        "id": "code_lru_ttl_debug",
        "category": "coding",
        "prompt": (
            "Fix ALL bugs in this Python TTL-aware LRU cache and implement `TTLLRUCache(capacity: int)` with "
            "`put(key, value, ttl: float, now: float)` and `get(key, now: float)` (returns value or `None`). "
            "Rules: an entry expires when `now >= expires_at`; expired entries must NOT count against capacity when "
            "inserting a new key (evict expired entries first, then least-recently-used non-expired); updating an "
            "existing key refreshes its recency, value, and TTL; `get` on a valid key refreshes recency. "
            "Output ONLY a single Python code block."
        ),
        "grade": lambda out: run_python_tests(
            extract_python_code(out),
            """
c = TTLLRUCache(2)
c.put("a", 1, ttl=5.0, now=0.0)
c.put("b", 2, ttl=10.0, now=1.0)
assert c.get("a", now=2.0) == 1  # refreshes 'a', so 'b' is LRU
c.put("c", 3, ttl=10.0, now=3.0)  # evicts 'b'
assert c.get("b", now=3.5) is None
assert c.get("a", now=4.9) == 1
assert c.get("a", now=5.0) is None  # expired at now >= 5.0
# Now 'a' is expired, 'c' is alive; inserting 'd' should evict expired 'a', NOT 'c'
c.put("d", 4, ttl=10.0, now=5.0)
assert c.get("c", now=6.0) == 3
assert c.get("d", now=6.0) == 4
# Updating existing key refreshes TTL
c.put("c", 30, ttl=10.0, now=12.0)
assert c.get("c", now=15.0) == 30
print("OK")
""",
        ),
    },
    # ---------- 2. HARD MATH & LOGIC (4 TASKS) ----------
    {
        "id": "math_mod_pow_sum",
        "category": "math",
        "prompt": (
            "Compute the remainder when `1^2026 + 2^2026 + 3^2026 + ... + 100^2026` is divided by `7`. "
            "Show concise reasoning and end with `FINAL ANSWER: <integer>`."
        ),
        # Proof: For k not div by 7, k^6 ≡ 1 (mod 7). 2026 = 6*337 + 4, so k^2026 ≡ k^4 (mod 7).
        # Residues 1..6 fourth powers mod 7: 1^4=1, 2^4=2, 3^4=4, 4^4=4, 5^4=2, 6^4=1 -> sum = 14 ≡ 0 (mod 7).
        # 1..98 is 14 complete blocks of 7 -> sum ≡ 0. Remaining: 99 ≡ 1 (mod 7) -> 1^4=1; 100 ≡ 2 (mod 7) -> 2^4=16≡2.
        # Total = 1 + 2 = 3.
        "grade": lambda out: (extract_final_number(out) == "3", f"got={extract_final_number(out)} exp=3"),
    },
    {
        "id": "math_derangement_constrained",
        "category": "math",
        "prompt": (
            "How many permutations of `{1, 2, 3, 4, 5, 6}` have NO fixed points (`p(i) != i` for all `i`) "
            "AND satisfy `p(1) != 2`? End with `FINAL ANSWER: <integer>`."
        ),
        # Total derangements D_6 = 265. By symmetry across the 5 choices for p(1) in {2,3,4,5,6},
        # exactly 1/5 have p(1) = 2 -> 265 / 5 = 53. Remaining = 265 - 53 = 212.
        "grade": lambda out: (extract_final_number(out) == "212", f"got={extract_final_number(out)} exp=212"),
    },
    {
        "id": "math_expected_rolls",
        "category": "math",
        "prompt": (
            "A fair 6-sided die is rolled repeatedly until the sum of the last two rolls equals 7 "
            "(requiring at least 2 rolls). What is the expected total number of rolls? "
            "End with `FINAL ANSWER: <integer>`."
        ),
        # After roll 1 (any face x in 1..6), every subsequent roll independently has probability 1/6
        # of being (7 - x) regardless of previous roll! So extra rolls ~ Geom(1/6) with mean 6.
        # Total expected rolls = 1 + 6 = 7.
        "grade": lambda out: (extract_final_number(out) == "7", f"got={extract_final_number(out)} exp=7"),
    },
    {
        "id": "math_diophantine_grid",
        "category": "math",
        "prompt": (
            "Find the number of ordered pairs of positive integers `(a, b)` such that `1/a + 1/b = 1/12`. "
            "End with `FINAL ANSWER: <integer>`."
        ),
        # (a-12)(b-12) = 144 = 2^4 * 3^2. Number of positive divisors = (4+1)*(2+1) = 15.
        "grade": lambda out: (extract_final_number(out) == "15", f"got={extract_final_number(out)} exp=15"),
    },
    # ---------- 3. STRICT TOOL-CALLING / JSON SCHEMA (2 TASKS) ----------
    {
        "id": "json_tool_plan",
        "category": "structured",
        "prompt": (
            "You are a GPU cluster scheduler. A user asks: 'Deploy Qwen4-35B-A3B across gpu0 (4GB VRAM) and "
            "gpu1 (8GB unified) with engram on nvme0, context 16384, and disable host-visible vidmem.'\n"
            "Return ONLY valid raw JSON (no markdown fences, no commentary) matching EXACTLY this schema:\n"
            '{"action": "deploy_model", "model": string, "devices": [{"id": string, "role": string}], '
            '"engram_drive": string, "ctx_size": integer, "env": {"GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM": "1"}}'
        ),
        "grade": lambda out: _grade_json_1(out),
    },
    {
        "id": "json_multi_tool_extract",
        "category": "structured",
        "prompt": (
            "Extract ALL 3 bugs from the log below and return ONLY valid raw JSON (no markdown fences) as an array "
            "of objects sorted by severity (`critical`, `high`, `medium`), each with exact keys "
            '`{"service": string, "severity": string, "error_code": integer, "retryable": boolean}`.\n'
            "LOG:\n"
            "[WARN] auth-svc returned 429 rate-limited (retryable) severity=medium\n"
            "[ERR] billing-db returned 5003 deadlock (not retryable) severity=critical\n"
            "[ERR] cache-proxy returned 504 timeout (retryable) severity=high"
        ),
        "grade": lambda out: _grade_json_2(out),
    },
    # ---------- 4. LONG-CONTEXT CODEBASE COMPREHENSION (~5.5K TOKENS, 2 TASKS) ----------
    {
        "id": "longctx_needle_token",
        "category": "long_context",
        "prompt": (
            "Below is a multi-file Python repository.\n\n"
            + LONG_REPO
            + "\n\nQUESTION: What is the exact `audit_token` string defined in `ShardRouter`, and what is "
            "`SHARD_EPOCH_SALT`? Reply concisely with both exact values."
        ),
        "grade": lambda out: (
            ("KESTREL-4928-ZETA" in out and "73917" in out),
            f"token={'KESTREL-4928-ZETA' in out}, salt={'73917' in out}",
        ),
    },
    {
        "id": "longctx_bug_fix",
        "category": "long_context",
        "prompt": (
            "Below is a multi-file Python repository.\n\n"
            + LONG_REPO
            + "\n\nQUESTION: Find the buggy class `QuorumReconciler` in the repository above, identify BOTH bugs "
            "in `apply_votes`, and write a corrected standalone Python `QuorumReconciler` class in a single Python code block."
        ),
        "grade": lambda out: run_python_tests(
            extract_python_code(out),
            """
q = QuorumReconciler(3)  # quorum_size should be 2
# Duplicate votes from same node must NOT achieve quorum!
assert q.apply_votes("k1", [("n1", 1), ("n1", 1), ("n1", 1)]) is False
assert "k1" not in q.committed_versions
# Exactly quorum_size (2) unique nodes MUST achieve quorum!
assert q.apply_votes("k2", [("n1", 5), ("n2", 5)]) is True
assert q.committed_versions["k2"] == 5
# Conflicting versions: 1 for v1, 2 unique for v2 -> v2 commits
assert q.apply_votes("k3", [("n1", 1), ("n2", 2), ("n3", 2)]) is True
assert q.committed_versions["k3"] == 2
print("OK")
""",
        ),
    },
]


def _strip_fences(text: str) -> str:
    t = text.strip()
    m = re.search(r"```(?:json)?\s*\n(.*?)```", t, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return t


def _grade_json_1(out: str) -> tuple[bool, str]:
    try:
        obj = json.loads(_strip_fences(out))
        assert isinstance(obj, dict)
        assert obj.get("action") == "deploy_model"
        assert "qwen4" in str(obj.get("model", "")).lower()
        assert isinstance(obj.get("devices"), list) and len(obj["devices"]) == 2
        assert obj.get("ctx_size") == 16384
        assert obj.get("env", {}).get("GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM") == "1"
        assert "nvme" in str(obj.get("engram_drive", "")).lower()
        return True, "PASS"
    except Exception as e:
        return False, f"FAIL: {e}"


def _grade_json_2(out: str) -> tuple[bool, str]:
    try:
        arr = json.loads(_strip_fences(out))
        assert isinstance(arr, list) and len(arr) == 3
        expected = [
            ("billing-db", "critical", 5003, False),
            ("cache-proxy", "high", 504, True),
            ("auth-svc", "medium", 429, True),
        ]
        for item, (svc, sev, code, ret) in zip(arr, expected):
            assert set(item.keys()) == {"service", "severity", "error_code", "retryable"}
            assert item["service"] == svc
            assert item["severity"] == sev
            assert item["error_code"] == code
            assert item["retryable"] is ret
        return True, "PASS"
    except Exception as e:
        return False, f"FAIL: {e}"
