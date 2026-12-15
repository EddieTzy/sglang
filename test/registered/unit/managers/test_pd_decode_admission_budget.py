"""Over a shared memory, a PD decode server admits preallocations on a prefill
budget holding its pending work. The budget must hold exactly what the scalar
budgets counted from zero held beside each preallocation, so every admission
verdict is unchanged."""

import contextlib
import random
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from test_prefill_demand_agreement import _decode_queue, _storage, _tree_cache

from sglang.srt.disaggregation.utils import pre_alloc_fill_len
from sglang.srt.managers.req import ReqKvInfo
from sglang.srt.mem_cache.base_prefix_cache import evictable_by_sub_pool
from sglang.srt.mem_cache.kv.alloc.demand import (
    DemandPurpose,
    KVDemand,
    WindowRetirement,
)
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

CLIP = 4096


def _req(rng, rid):
    prompt = rng.randint(1, 120)
    req = SimpleNamespace(
        rid=rid,
        origin_input_ids=[0] * prompt,
        output_ids=[0] * rng.randint(0, 40),
        sampling_params=SimpleNamespace(max_new_tokens=rng.randint(1, 300)),
        kv=ReqKvInfo(),
    )
    req.sampling_params.max_new_tokens += len(req.output_ids)
    return req


# The scalar budgets counted from zero and the preallocation fit they fed, as
# they stood before the prefill budget held the pending work.


def _scalar_full_budget(q, *, retractable_tokens, count_retracted, extra, restore):
    reserved = q.num_reserved_decode_tokens * q._active_req_count(extra)
    budget = -max(reserved, q._need_space_for_single_req(retractable_tokens))
    last = q.scheduler.last_batch
    if last and last.forward_mode.is_prebuilt():
        budget -= q.num_reserved_decode_tokens * len(last.reqs)
    if count_retracted:
        budget -= q._retracted_token_counts()[0]
    return budget - restore


def _scalar_window_budgets(
    q, *, retractable_tokens, retractable_window_tokens, count_retracted, extra
):
    allocator = q.token_to_kv_pool_allocator
    n_active = q._active_req_count(extra)
    reserved = q.num_reserved_decode_tokens * n_active
    retained = q._storage().retained_window_lengths()
    running = q.scheduler.running_batch.reqs
    last = q.scheduler.last_batch
    prebuilt_n = len(last.reqs) if last and last.forward_mode.is_prebuilt() else 0
    retracted = q._retracted_token_counts()[1] if count_retracted else {}
    max_window = None
    if retractable_window_tokens is not None and running:
        max_window = {}
        for x in running:
            max_new = min(x.sampling_params.max_new_tokens, CLIP)
            for name, tail in q._window_tails(len(x.origin_input_ids)).items():
                max_window[name] = max(
                    max_window.get(name, tail + max_new), tail + max_new
                )
    budgets = {}
    for name in allocator.window_pool_names():
        need_single = q._need_space_for_single_req(retractable_tokens)
        if max_window is not None:
            need_single = max_window[name] - retractable_window_tokens[name]
        window = retained.get(name) or 0
        used = allocator.held_units(name) - q.tree_cache.window_evictable_size(name)
        growth = max(0, n_active * window - used)
        budget = -max(min(reserved, growth), need_single)
        if prebuilt_n:
            budget -= min(
                q.num_reserved_decode_tokens * prebuilt_n,
                max(0, prebuilt_n * window - used),
            )
        budgets[name] = budget - retracted.get(name, 0)
    return budgets


def _scalar_prealloc_fits(q, demand, full_budget, window_budgets):
    allocator = q.token_to_kv_pool_allocator
    demand = demand.checked(allocator.window_pool_names())
    windows = dict(demand.window_tokens)
    for name, budget in window_budgets.items():
        windows[name] += max(0, -budget)
    return allocator.admits(
        KVDemand(
            demand.full_tokens + max(0, -full_budget),
            windows,
            demand.state_slots,
            demand.request_rows,
        ),
        evictable=evictable_by_sub_pool(q.tree_cache, allocator),
    )


class TestAdmissionBudgetHoldsTheScalarReservations(CustomTestCase):
    def setUp(self):
        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))
        # Window retirement prices request demands, which the pending terms
        # never read.
        patcher = patch(
            "sglang.srt.mem_cache.prefill_budget.window_retirement",
            return_value=WindowRetirement(0, 0, 1),
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def _state(self, rng):
        """A decode server's queues over a pool partly held, at random."""
        page = rng.choice((1, 4))
        windows = rng.choice(((), (8,), (8, 24)))
        storage = _storage(
            windows=windows,
            state=rng.random() < 0.3,
            full_tokens=(tokens := rng.choice((256, 1024))),
            window_tokens=tokens,
            page_size=page,
            max_reqs=16,
        )
        allocator = storage.allocator
        names = allocator.window_pool_names()
        for _ in range(rng.randint(0, 40)):
            ids = allocator.alloc(page)
            if ids is None:
                break
            # Each window binds only a tail's pages (page 1 takes no tail).
            for name in names if page > 1 else ():
                if rng.random() < 0.5:
                    allocator.free_window(name, ids)
        tree = _tree_cache()
        tree.full_evictable_size.return_value = rng.randint(0, 8) * page
        evictable = {name: rng.randint(0, allocator.held_units(name)) for name in names}
        tree.window_evictable_size.side_effect = evictable.__getitem__
        reqs = iter(_req(rng, f"r{i}") for i in range(10**6))
        prebuilt = [next(reqs) for _ in range(rng.choice((0, 0, 1, 3)))]
        running = [next(reqs) for _ in range(rng.randint(0, 5))]
        transferring = [
            SimpleNamespace(req=next(reqs), host_staged=rng.random() < 0.3)
            for _ in range(rng.randint(0, 3))
        ]
        q = _decode_queue(
            storage,
            tail_prealloc=page > 1 and bool(names),
            tree_cache=tree,
            num_reserved_decode_tokens=rng.choice((0, 5, 64, 512)),
            retracted_queue=[next(reqs) for _ in range(rng.randint(0, 3))],
            transfer_queue=SimpleNamespace(
                queue=SimpleNamespace(items=lambda: transferring)
            ),
            scheduler=SimpleNamespace(
                running_batch=SimpleNamespace(reqs=running),
                waiting_queue=[next(reqs) for _ in range(rng.randint(0, 3))],
                last_batch=SimpleNamespace(
                    reqs=prebuilt,
                    forward_mode=SimpleNamespace(is_prebuilt=lambda: bool(prebuilt)),
                ),
            ),
            _host_staged_admission_stats=None,
        )
        return q, reqs

    @contextlib.contextmanager
    def _radix(self, radix):
        with contextlib.ExitStack() as stack:
            for target, value in (
                ("get_memory", SimpleNamespace(disable_radix_cache=not radix)),
                (
                    "get_disagg",
                    SimpleNamespace(
                        disaggregation_decode_enable_radix_cache=radix,
                        disaggregation_decode_retraction_backup=None,
                    ),
                ),
            ):
                stack.enter_context(
                    patch(
                        f"sglang.srt.disaggregation.decode.{target}", return_value=value
                    )
                )
            yield

    def test_every_pending_term_and_verdict_matches(self):
        rng = random.Random(0)
        verdicts = set()
        for trial in range(300):
            q, reqs = self._state(rng)
            names = q.token_to_kv_pool_allocator.window_pool_names()
            with self._radix(rng.random() < 0.5):
                transfer = rng.random() < 0.7
                running = q.scheduler.running_batch.reqs
                retractable = (
                    sum(len(r.origin_input_ids) + len(r.output_ids) for r in running)
                    if transfer
                    else None
                )
                retractable_windows = (
                    q._running_window_retractable_tokens()
                    if transfer and names
                    else None
                )
                args = dict(
                    count_retracted=transfer,
                    retractable_tokens=retractable,
                    retractable_window_tokens=retractable_windows,
                    extra_reserved_reqs=rng.randint(0, 3),
                    restore_tokens=rng.choice((0, 0, 7, 64)),
                )
                budget = q._admission_budget(**args)
                full = _scalar_full_budget(
                    q,
                    retractable_tokens=retractable,
                    count_retracted=transfer,
                    extra=args["extra_reserved_reqs"],
                    restore=args["restore_tokens"],
                )
                windows = _scalar_window_budgets(
                    q,
                    retractable_tokens=retractable,
                    retractable_window_tokens=retractable_windows,
                    count_retracted=transfer,
                    extra=args["extra_reserved_reqs"],
                )
                at = f"trial {trial} {args}"
                self.assertEqual(budget.total_offset, -full, at)
                self.assertEqual(
                    budget.window_offsets, {n: -b for n, b in windows.items()}, at
                )
                for _ in range(4):
                    req = next(reqs)
                    take = q._required_alloc_tokens(
                        fill_len=pre_alloc_fill_len(req), prefix_len=0
                    )
                    demand = q._prealloc_demand(
                        req,
                        q._required_admission_tokens(req, take, 0, retractable or 0),
                        reserved=True,
                        state_slots=q._pending_state_slots(req),
                    )
                    fits = budget.admits(demand)
                    self.assertEqual(
                        fits, _scalar_prealloc_fits(q, demand, full, windows), at
                    )
                    verdicts.add(fits)
                    # The intake ceiling: the demand alone in an empty pool.
                    ceiling = q._prealloc_demand(
                        req,
                        q._prealloc_required(req)[0],
                        reserved=True,
                        state_slots=q._state_slots(req, DemandPurpose.CEILING),
                    )
                    with patch("sglang.srt.disaggregation.decode.prepare_abort"):
                        refused = q._check_if_req_exceed_kv_capacity(req)
                    self.assertEqual(
                        refused,
                        not q.token_to_kv_pool_allocator.admits(
                            ceiling, empty_pool=True
                        ),
                        at,
                    )
        self.assertEqual(verdicts, {True, False})

    def test_a_budget_answers_as_memory_changes_under_it(self):
        """A pass asks one budget again after a take or a prefix match changed
        memory under it: it answers as a fresh budget holding the same."""
        from sglang.srt.mem_cache.capacity import create_prefill_budget

        rng = random.Random(1)
        verdicts = set()
        for _ in range(20):
            q, reqs = self._state(rng)
            allocator = q.token_to_kv_pool_allocator
            with self._radix(False):
                budget = q._admission_budget(count_retracted=True)
                req = next(reqs)
                demand = q._prealloc_demand(
                    req, q._prealloc_required(req)[0], reserved=True
                )
                while True:
                    fresh = create_prefill_budget(allocator, q.tree_cache)
                    fresh.commit(KVDemand(budget.total_offset, budget.window_offsets))
                    fits = budget.admits(demand)
                    self.assertEqual(fits, fresh.admits(demand))
                    verdicts.add(fits)
                    q.tree_cache.full_evictable_size.return_value = 0
                    if allocator.alloc(allocator.page_size) is None:
                        break
        self.assertEqual(verdicts, {True, False})

    def test_resume_admits_the_same_requests(self):
        """Each resume is priced beside what the scalar budgets, recomputed
        after every take, held for the requests resumed before it."""
        outcomes = set()
        for seed in range(60):
            resumed = []
            for scalar in (False, True):
                q, reqs = self._state(random.Random(seed))
                q.retracted_queue += [next(reqs) for _ in range(4)]
                allocator = q.token_to_kv_pool_allocator
                page = allocator.page_size

                def take(req, *_):
                    allocator.alloc(-(-pre_alloc_fill_len(req) // page) * page)

                with contextlib.ExitStack() as stack:
                    stack.enter_context(self._radix(seed % 2 == 0))
                    for target in ("ensure_mamba_capacity", "restore_kv_cache", "move"):
                        stack.enter_context(
                            patch(f"sglang.srt.disaggregation.decode.{target}")
                        )
                    stack.enter_context(
                        patch(
                            "sglang.srt.disaggregation.decode.get_schedule",
                            return_value=SimpleNamespace(launches_before_result=False),
                        )
                    )
                    q._pre_alloc = take
                    q._reset_window_floors = MagicMock()
                    if scalar:
                        resumed.append(self._scalar_resume(q, take))
                    else:
                        resumed.append([r.rid for r in q.move_resumed([])])
            self.assertEqual(resumed[0], resumed[1], f"seed {seed}")
            outcomes.add(len(resumed[0]) < len(q.retracted_queue))
        self.assertEqual(outcomes, {True, False})

    def _scalar_resume(self, q, take):
        from sglang.srt.mem_cache.capacity import reclaim_for_prealloc

        def budgets(extra):
            args = dict(retractable_tokens=None, count_retracted=False, extra=extra)
            windows = {}
            if q.token_to_kv_pool_allocator.window_pool_names():
                windows = _scalar_window_budgets(
                    q, retractable_window_tokens=None, **args
                )
            return _scalar_full_budget(q, restore=0, **args), windows

        full, windows = budgets(0)
        resumed = []
        for req in q.retracted_queue:
            state_slots = q._pending_state_slots(req)
            demand = q._prealloc_demand(
                req,
                q._prealloc_required(req)[0],
                reserved=True,
                state_slots=state_slots,
            )
            page = q.token_to_kv_pool_allocator.page_size
            rows = q._prealloc_demand(
                req,
                -(-pre_alloc_fill_len(req) // page) * page,
                reserved=False,
                state_slots=state_slots,
            )
            if not _scalar_prealloc_fits(q, demand, full, windows):
                break
            if reclaim_for_prealloc(q.tree_cache, q.token_to_kv_pool_allocator, rows):
                break
            resumed.append(req.rid)
            take(req)
            full, windows = budgets(len(resumed))
        return resumed


if __name__ == "__main__":
    unittest.main()
