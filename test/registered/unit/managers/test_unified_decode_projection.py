"""Unified admission projects exact-length decodes: each runs to its end,
fewest tokens left first, in place of charging every decode at once.

- Over a pool with no window, a unified budget gives every exact-length
  candidate the verdict a static budget of the same capacity gives.
- Over a pool with a window, whatever prefill admission admits runs to its end
  on the real allocator, with the scheduler's window retirement, without a
  failed take.
"""

import random
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from test_prefill_demand_agreement import _AdderCase, _req, _storage

from sglang.srt.managers.scheduler_components.prefill_admission import (
    AddReqResult,
    PrefillAdder,
)
from sglang.srt.mem_cache.base_prefix_cache import (
    DecLockRefResult,
    IncLockRefResult,
    TreeLock,
)
from sglang.srt.mem_cache.kv.advance import retire_window_rows
from sglang.srt.mem_cache.kv.alloc.demand import KVDemand, WindowRetirement
from sglang.srt.mem_cache.prefill_budget import PrefillBudget
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

PAGE, WINDOW, INTERVAL = 4, 8, 4


def setUpModule():
    # Decode allocates one row ahead and retires a window every INTERVAL rows,
    # as the simulation below retires it.
    patcher = patch(
        "sglang.srt.mem_cache.prefill_budget.window_retirement",
        return_value=WindowRetirement(0, 1, INTERVAL, shares_prefixes=False),
    )
    patcher.start()
    unittest.addModuleCleanup(patcher.stop)


def _tree(page=PAGE):
    """A tree that shares no prefix and holds nothing evictable."""
    tree = MagicMock()
    tree.full_evictable_size.return_value = 0
    tree.window_evictable_size.return_value = 0
    tree.evictable_size.return_value = 0
    tree.supports_mamba.return_value = False
    tree.supports_prefix_sharing.return_value = False
    tree.window_checkpoint_interval.return_value = 0
    tree.window_reprefill_tail_tokens.return_value = 0
    tree.sliding_window_size = WINDOW
    tree.window_retain_size.side_effect = lambda component: WINDOW
    tree.disable = False
    tree.inc_lock_ref.return_value = IncLockRefResult()
    tree.dec_lock_ref.return_value = DecLockRefResult()
    tree.lock.side_effect = lambda node: TreeLock(
        node, tree.inc_lock_ref(node).to_dec_params()
    )
    tree.unlock.side_effect = lambda lock: None
    tree.buffer_pipeline = None
    tree.transfers_in_flight.return_value = False
    tree.logical_page_size = page
    return tree


def _exact(rid, prompt, max_new_tokens, *, outputs=0, ignore_eos=True):
    req = _req(rid, prompt, max_new_tokens=max_new_tokens)
    req.origin_input_ids = list(range(prompt))
    req.output_ids = [0] * outputs
    req.sampling_params.ignore_eos = ignore_eos
    req.session = None
    req.decode_batch_idx = 0
    return req


def _adder(tree, allocator, running, ratio=1.0, page=PAGE):
    return PrefillAdder(
        page_size=page,
        tree_cache=tree,
        token_to_kv_pool_allocator=allocator,
        running_batch=SimpleNamespace(reqs=list(running)),
        new_token_ratio=ratio,
        rem_input_tokens=10**6,
        rem_chunk_tokens=None,
    )


def _admit_all(adder, candidates):
    """Offer ``candidates`` in order, as the scheduler does, until one is
    refused: the verdicts."""
    verdicts = []
    for req in candidates:
        verdicts.append(
            adder.add_one_req(req, has_chunked_req=False, truncation_align_size=None)
        )
        if verdicts[-1] != AddReqResult.CONTINUE:
            break
    return verdicts


class _Decoding:
    """Requests decoding on a real unified allocator: a token a step each,
    their window rows retired as the scheduler retires them
    (`retire_window_rows`, behind one row allocated ahead), every row taken
    and freed on the allocator. A take that fails is a budget that admitted
    more than the pool holds."""

    def __init__(self, allocator):
        self.allocator = allocator
        (self.window,) = allocator.window_pool_names()
        self.pool = SimpleNamespace(
            req_to_token=torch.zeros(64, 2048, dtype=torch.int64)
        )
        self.live = {}

    def _grow(self, req, tokens) -> bool:
        kv = req.kv
        held = -(-kv.kv_allocated_len // PAGE) * PAGE
        need = -(-(kv.kv_allocated_len + tokens) // PAGE) * PAGE - held
        if need:
            ids = self.allocator.alloc(need)
            if ids is None:
                return False
            self.pool.req_to_token[kv.req_pool_idx, held : held + need] = ids
        kv.allocate_decode(tokens)
        return True

    def prefill(self, req) -> bool:
        """Place ``req``'s prompt and the output it holds rows for (all but
        its last token); it decodes from the next step."""
        used = {r.kv.req_pool_idx for r in self.live.values()}
        req.kv.req_pool_idx = next(i for i in range(64) if i not in used)
        if not req.output_ids:
            # The prefill samples the first token.
            req.output_ids.append(0)
        if not self._grow(req, len(req.origin_input_ids) + len(req.output_ids) - 1):
            return False
        self.live[id(req)] = req
        return True

    def advance(self, req) -> bool:
        """One decode step of ``req``: retire, take its row, sample."""
        if req.decode_batch_idx >= 1:
            retire_window_rows(
                req,
                req.kv.kv_allocated_len - 1,
                window_sub_pool=self.window,
                sliding_window_size=WINDOW,
                page_size=PAGE,
                req_to_token_pool=self.pool,
                token_to_kv_pool_allocator=self.allocator,
                supports_prefix_sharing=False,
                eviction_interval=INTERVAL,
                free_segment=lambda ids, start_pos: self.allocator.free_window(
                    self.window, ids
                ),
            )
        if not self._grow(req, 1):
            return False
        req.output_ids.append(0)
        req.decode_batch_idx += 1
        return True

    def step(self) -> bool:
        for req in list(self.live.values()):
            if not self.advance(req):
                return False
            if len(req.output_ids) >= req.sampling_params.max_new_tokens:
                self.finish(req)
        return True

    def finish(self, req):
        kv = req.kv
        held = -(-kv.kv_allocated_len // PAGE) * PAGE
        self.allocator.free(self.pool.req_to_token[kv.req_pool_idx, :held].clone())
        del self.live[id(req)]

    def run(self) -> bool:
        while self.live:
            if not self.step():
                return False
        return True


class TestFullOnlyParity(_AdderCase):
    """A pool with no window is the case static budgets serve: there a unified
    budget must give every exact-length candidate their verdict. At page size 1,
    where the unified projection's page rounding adds nothing (the static one
    does not round)."""

    @staticmethod
    def _static_allocator(available):
        allocator = MagicMock()
        allocator.pools_share_memory = False
        allocator.has_window_pool = False
        allocator.available_size.return_value = available
        allocator.request_slot_reserve.return_value = 0
        allocator.page_size = 1
        allocator.create_prefill_budget.side_effect = lambda tree, **kwargs: (
            PrefillBudget(allocator, tree, **kwargs)
        )
        return allocator

    def test_unified_and_static_verdicts_agree(self):
        rng = random.Random(0)
        tree = _tree(page=1)
        outcomes = set()
        for trial in range(300):
            storage = _storage(
                windows=(), full_tokens=rng.choice((96, 160, 256)), page_size=1
            )
            allocator = storage.allocator
            running = []
            for i in range(rng.randint(0, 5)):
                exact = rng.random() < 0.75
                prompt = rng.randint(1, 40)
                outputs = rng.randint(1, 30)
                req = _exact(
                    f"r{i}",
                    prompt,
                    outputs + 2 * rng.randint(0, 40),
                    outputs=outputs,
                    ignore_eos=exact,
                )
                held = prompt + outputs
                if allocator.alloc(held) is None:
                    break
                req.kv.kv_allocated_len = held
                running.append(req)
            free = 0
            while allocator.admits(KVDemand(free + 1, {}), evictable={}):
                free += 1
            candidates = [
                _exact(f"c{i}", rng.randint(1, 48), rng.randint(1, 120))
                for i in range(rng.randint(1, 3))
            ]
            for req in candidates:
                req.full_untruncated_fill_ids = list(req.origin_input_ids)
            admitted = {}
            # Static admission is strict (`<`), the allocator's is not.
            for name, pool in (
                ("unified", allocator),
                ("static", self._static_allocator(free + 1)),
            ):
                for req in candidates:
                    req.extend_end = None
                adder = _adder(tree, pool, running, 0.5, page=1)
                _admit_all(adder, candidates)
                admitted[name] = [r.rid for r in adder.can_run_list]
            self.assertEqual(admitted["unified"], admitted["static"], f"trial {trial}")
            outcomes.add(len(admitted["unified"]) == len(candidates))
        self.assertEqual(outcomes, {True, False})


class TestWindowProjectionRunsToTheEnd(_AdderCase):
    """A scheduler loop over a pool with a window: each pass admits arrivals on
    a unified budget, then every request decodes a step. No take ever fails,
    and the projection admits what charging every decode at once refuses."""

    TRIALS, STEPS = 40, 150

    def _arrival(self, rng, rid, outputs=0):
        # Mostly exact lengths; an estimated one decodes all it may, which
        # ratio 1 charges at once.
        return _exact(
            rid,
            rng.randint(1, 48),
            rng.randint(2 + outputs, 120),
            outputs=outputs,
            ignore_eos=rng.random() < 0.85,
        )

    def _loop(self, rng, admit_pass):
        """Run a trial: ``admit_pass(sim, arrivals)`` admits from the head of
        ``arrivals`` and returns how many it admitted beyond charging at once."""
        tokens = rng.choice((192, 256, 384))
        storage = _storage(windows=(WINDOW,), full_tokens=tokens, window_tokens=tokens)
        sim = _Decoding(storage.allocator)
        arrivals = []
        relieved = 0
        for step in range(self.STEPS):
            while len(arrivals) < 4:
                arrivals.append(self._arrival(rng, f"q{step}-{len(arrivals)}"))
            relieved += admit_pass(storage, sim, arrivals)
            self.assertTrue(sim.step(), f"step {step}: a take failed")
        self.assertTrue(sim.run(), "draining: a take failed")
        return relieved

    def test_prefill_admission(self):
        rng = random.Random(1)
        tree = _tree()

        def admit_pass(storage, sim, arrivals):
            running = list(sim.live.values())
            for req in arrivals:
                req.extend_end = None
            with patch(
                "sglang.srt.mem_cache.prefill_budget.decodes_exact_length",
                return_value=False,
            ):
                at_once = _adder(tree, storage.allocator, running)
                _admit_all(at_once, arrivals)
            for req in arrivals:
                req.extend_end = None
            adder = _adder(tree, storage.allocator, running)
            _admit_all(adder, arrivals)
            for req in adder.can_run_list:
                arrivals.remove(req)
                self.assertTrue(sim.prefill(req), "prefill: a take failed")
            return len(adder.can_run_list) > len(at_once.can_run_list)

        relieved = sum(self._loop(rng, admit_pass) for _ in range(self.TRIALS))
        self.assertGreater(relieved, self.TRIALS)


if __name__ == "__main__":
    unittest.main()
