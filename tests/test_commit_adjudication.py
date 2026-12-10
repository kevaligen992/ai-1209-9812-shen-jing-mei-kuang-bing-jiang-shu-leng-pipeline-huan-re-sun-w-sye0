"""Regression tests: replay/conflict adjudication must never pollute the active model.

Covers the commit-time adjudication order (idempotency ledger first, version fence
second, both before any live-model mutation), stale-version legitimate retries,
microbatch/full-batch parity, and scale-invariant adjudication cost.
"""

from __future__ import annotations

from dataclasses import asdict
import threading
import time
import tracemalloc
import unittest

from ice_slurry_mine.chill_parity_check.service import generate_shift_readings
from ice_slurry_mine.cooling_ckpt_repo import EpochConflictError
from ice_slurry_mine.http_api import CoolingApiRouter
from ice_slurry_mine.pipeline import CoolingAlignmentPipeline


def _payload(batch_key: str, expected_epoch: int, seed: int, count: int = 12,
             microbatch_size: int = 3, shift_id: str | None = None) -> dict:
    readings, policy = generate_shift_readings(count=count, seed=seed)
    return {
        "batch_key": batch_key,
        "shift_id": shift_id or policy.shift_id,
        "expected_epoch": expected_epoch,
        "microbatch_size": microbatch_size,
        "window_start_ts": policy.window_start_ts,
        "window_cutoff_ts": policy.window_cutoff_ts,
        "readings": [asdict(r) for r in readings],
    }


class TestCommitAdjudication(unittest.TestCase):
    def setUp(self) -> None:
        self.pipeline = CoolingAlignmentPipeline(db_path=":memory:")

    def tearDown(self) -> None:
        self.pipeline.close()

    def _live_state(self, shift_id: str):
        accum = self.pipeline._accumulators[shift_id]
        guard = self.pipeline._guards[shift_id]
        ledger = self.pipeline._ledgers[shift_id]
        return {
            "weights": accum.weights,
            "accum_epoch": accum.calibration_epoch,
            "accum_step_index": accum.step_index,
            "accum_pending": accum.pending_count,
            "guard_epoch": guard.calibration_epoch,
            "guard_holds": guard.active_holds,
            "ledger_epoch": ledger.calibration_epoch,
        }

    def test_stale_version_retry_of_committed_batch_replays_without_pollution(self) -> None:
        p1 = _payload("bk-1", expected_epoch=0, seed=101)
        shift_id = p1["shift_id"]
        out1 = self.pipeline.commit_shift_payload(p1)
        self.assertFalse(out1["receipt"]["idempotent_replay"])

        # Advance the version with a second batch.
        p2 = _payload("bk-2", expected_epoch=1, seed=202, shift_id=shift_id)
        self.pipeline.commit_shift_payload(p2)
        state_before = self._live_state(shift_id)
        epochs_before = self.pipeline.list_epochs(shift_id=shift_id)

        # Legitimate network retry of bk-1 carrying its ORIGINAL (now stale) version.
        retry = self.pipeline.commit_shift_payload(p1)
        self.assertTrue(retry["receipt"]["idempotent_replay"])
        self.assertIsNone(retry["step"])
        self.assertEqual(retry["receipt"]["batch_key"], "bk-1")

        # Zero pollution of the active model and no overwrite of committed history.
        self.assertEqual(self._live_state(shift_id), state_before)
        self.assertEqual(self.pipeline.list_epochs(shift_id=shift_id), epochs_before)
        self.assertEqual(
            retry["receipt"]["total_heat_loss_dec"],
            epochs_before[-1]["total_heat_loss_dec"],
        )

    def test_replay_with_refreshed_epoch_does_not_step_weights(self) -> None:
        p1 = _payload("bk-1", expected_epoch=0, seed=303)
        shift_id = p1["shift_id"]
        out1 = self.pipeline.commit_shift_payload(p1)
        committed_weights = out1["receipt"]["model_weights"]
        state_before = self._live_state(shift_id)

        # Retry the same batch_key with the refreshed current epoch: the ledger
        # must still recognize it as a replay instead of stepping weights again.
        retry = self.pipeline.commit_shift_payload(dict(p1, expected_epoch=1))
        self.assertTrue(retry["receipt"]["idempotent_replay"])
        self.assertEqual(self._live_state(shift_id), state_before)
        self.assertEqual(tuple(committed_weights), tuple(state_before["weights"]))
        self.assertEqual(len(self.pipeline.list_epochs(shift_id=shift_id)), 1)

    def test_epoch_conflict_rejection_leaves_active_model_untouched(self) -> None:
        p1 = _payload("bk-1", expected_epoch=0, seed=404)
        shift_id = p1["shift_id"]
        self.pipeline.commit_shift_payload(p1)
        # Retraction advances the ledger epoch beyond the in-memory fence.
        self.pipeline.retract_batch("bk-1")
        state_before = self._live_state(shift_id)
        epochs_before = self.pipeline.list_epochs(shift_id=shift_id)

        stale = _payload("bk-conflict", expected_epoch=1, seed=505, shift_id=shift_id)
        with self.assertRaises(EpochConflictError):
            self.pipeline.commit_shift_payload(stale)

        self.assertEqual(self._live_state(shift_id), state_before)
        self.assertEqual(self.pipeline.list_epochs(shift_id=shift_id), epochs_before)
        # The rejected batch_key was never recorded, so a corrected retry commits.
        fixed = self.pipeline.commit_shift_payload(
            dict(stale, expected_epoch=epochs_before[-1]["calibration_epoch"])
        )
        self.assertFalse(fixed["receipt"]["idempotent_replay"])

    def test_microbatch_and_full_batch_commits_agree(self) -> None:
        results = []
        for micro_size in (1, 4, 64):
            pipe = CoolingAlignmentPipeline(db_path=":memory:")
            try:
                out = pipe.commit_shift_payload(
                    _payload("bk-parity", expected_epoch=0, seed=606, count=24,
                             microbatch_size=micro_size)
                )
                results.append(out["receipt"])
            finally:
                pipe.close()
        ref = results[0]
        for receipt in results[1:]:
            self.assertEqual(receipt["total_heat_loss_dec"], ref["total_heat_loss_dec"])
            self.assertEqual(receipt["active_segment_count"], ref["active_segment_count"])
            for got, want in zip(receipt["model_weights"], ref["model_weights"]):
                self.assertAlmostEqual(got, want, places=12)

    def test_concurrent_retries_and_conflicts_keep_model_consistent(self) -> None:
        p1 = _payload("bk-1", expected_epoch=0, seed=707)
        shift_id = p1["shift_id"]
        self.pipeline.commit_shift_payload(p1)
        state_before = self._live_state(shift_id)

        outcomes: list[tuple[str, object]] = []
        barrier = threading.Barrier(9)

        def _retry(idx: int) -> None:
            barrier.wait()
            out = self.pipeline.commit_shift_payload(dict(p1, expected_epoch=0))
            outcomes.append((f"retry-{idx}", out["receipt"]["idempotent_replay"]))

        def _conflict(idx: int) -> None:
            barrier.wait()
            try:
                bad = _payload(f"bk-race-{idx}", expected_epoch=0, seed=800 + idx,
                               count=6, shift_id=shift_id)
                self.pipeline.commit_shift_payload(bad)
                outcomes.append((f"conflict-{idx}", "committed"))
            except EpochConflictError:
                outcomes.append((f"conflict-{idx}", "rejected"))

        threads = [
            threading.Thread(target=(_retry if i % 2 == 0 else _conflict), args=(i,))
            for i in range(8)
        ]
        for t in threads:
            t.start()
        barrier.wait()
        for t in threads:
            t.join(timeout=30)

        self.assertEqual(len(outcomes), 8)
        for name, result in outcomes:
            if name.startswith("retry"):
                self.assertIs(result, True, name)
            else:
                self.assertEqual(result, "rejected", name)
        # Zero pollution: live model and committed history exactly as before the race.
        self.assertEqual(self._live_state(shift_id), state_before)
        self.assertEqual(len(self.pipeline.list_epochs(shift_id=shift_id)), 1)

        # The pipeline still accepts the next legitimate commit afterwards.
        nxt = self.pipeline.commit_shift_payload(
            _payload("bk-2", expected_epoch=1, seed=909, shift_id=shift_id)
        )
        self.assertEqual(nxt["receipt"]["calibration_epoch"], 2)

    def test_adjudication_cost_does_not_grow_with_history(self) -> None:
        shift_id = None
        for epoch in range(120):
            p = _payload(f"bk-{epoch}", expected_epoch=epoch, seed=1000 + epoch,
                         count=4, shift_id=shift_id)
            shift_id = p["shift_id"]
            self.pipeline.commit_shift_payload(p)

        stale_retry = _payload("bk-0", expected_epoch=0, seed=1000, count=4,
                               shift_id=shift_id)
        conflict = _payload("bk-new", expected_epoch=0, seed=2000, count=4,
                            shift_id=shift_id)

        tracemalloc.start()
        start = time.perf_counter()
        try:
            for _ in range(150):
                out = self.pipeline.commit_shift_payload(stale_retry)
                self.assertTrue(out["receipt"]["idempotent_replay"])
                with self.assertRaises(EpochConflictError):
                    self.pipeline.commit_shift_payload(conflict)
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        elapsed = time.perf_counter() - start

        # 300 adjudications over a 120-batch history: indexed O(1) probes must stay
        # in the microsecond range; the bounds below allow orders of magnitude of
        # headroom while still catching any history-proportional scan or allocation.
        self.assertLess(elapsed, 2.0)
        self.assertLess(peak_bytes, 2 * 1024 * 1024)
        self.assertEqual(len(self.pipeline.list_epochs(shift_id=shift_id)), 120)


class TestCommitAdjudicationHttp(unittest.TestCase):
    def setUp(self) -> None:
        self.pipeline = CoolingAlignmentPipeline(db_path=":memory:")
        self.router = CoolingApiRouter(self.pipeline)

    def tearDown(self) -> None:
        self.pipeline.close()

    def test_http_replay_and_conflict_codes(self) -> None:
        p1 = _payload("bk-1", expected_epoch=0, seed=111)
        shift_id = p1["shift_id"]
        s1, res1 = self.router.dispatch("POST", "/api/v1/cooling/commit", p1)
        self.assertEqual(s1, 200)
        self.assertFalse(res1["receipt"]["idempotent_replay"])

        p2 = _payload("bk-2", expected_epoch=1, seed=222, shift_id=shift_id)
        s2, _ = self.router.dispatch("POST", "/api/v1/cooling/commit", p2)
        self.assertEqual(s2, 200)

        # Stale-version legitimate retry is accepted as an idempotent replay.
        s_re, res_re = self.router.dispatch("POST", "/api/v1/cooling/commit", p1)
        self.assertEqual(s_re, 200)
        self.assertTrue(res_re["receipt"]["idempotent_replay"])
        self.assertEqual(res_re["receipt"]["calibration_epoch"], 2)

        # Unknown batch_key with a stale version is a 409 conflict.
        bad = _payload("bk-3", expected_epoch=0, seed=333, shift_id=shift_id)
        s_conf, err = self.router.dispatch("POST", "/api/v1/cooling/commit", bad)
        self.assertEqual(s_conf, 409)
        self.assertEqual(err["code"], "epoch_conflict")

        # Neither the replay nor the conflict advanced the ledger.
        s_ep, epochs = self.router.dispatch(
            "GET", f"/api/v1/cooling/epochs?shift_id={shift_id}"
        )
        self.assertEqual(s_ep, 200)
        self.assertEqual(epochs["count"], 2)


if __name__ == "__main__":
    unittest.main()
