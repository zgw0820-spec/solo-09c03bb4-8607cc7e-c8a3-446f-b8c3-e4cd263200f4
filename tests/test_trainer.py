import asyncio

import numpy as np
import pytest

from app.data import build_dataset
from app.model import mse_gradient, mse_loss
from app.trainer import MAX_STALENESS, Trainer, TrainerConfig


def run(coro):
    return asyncio.run(coro)


@pytest.fixture()
def trainer():
    return Trainer(TrainerConfig(n_batches=8, learning_rate=0.1))


def test_dataset_is_deterministic_and_complete():
    a = build_dataset()
    b = build_dataset()
    assert np.array_equal(a.X, b.X)
    assert np.array_equal(a.y, b.y)
    assert len(a.batches) == 36
    assert sum(bt.size for bt in a.batches) == a.X.shape[0]
    assert a.X.shape[1] == 3


def test_gradient_matches_finite_difference():
    ds = build_dataset()
    rng = np.random.default_rng(0)
    w = rng.standard_normal(ds.n_features)
    b = 0.3
    gw, gb = mse_gradient(ds.X, ds.y, w, b)
    eps = 1e-6
    for i in range(ds.n_features):
        wp = w.copy()
        wp[i] += eps
        num = (mse_loss(ds.X, ds.y, wp, b) - mse_loss(ds.X, ds.y, w, b)) / eps
        assert abs(num - gw[i]) < 1e-6
    num_b = (
        mse_loss(ds.X, ds.y, w, b + eps) - mse_loss(ds.X, ds.y, w, b)
    ) / eps
    assert abs(num_b - gb) < 1e-6


def test_fresh_claim_applies_at_current_version(trainer):
    async def go():
        c = await trainer.claim("A", "batch-000")
        r = await trainer.submit("A", c["job_id"])
        assert r["status"] == "applied"
        assert r["stale_steps"] == 0
        assert r["update_step"] == 1
        b = await trainer.batch_detail("batch-000")
        assert b["computed_version"] == 0
        assert b["update_step"] == 1
        assert b["applications"] == 1

    run(go())


def test_one_step_behind_is_accepted(trainer):
    async def go():
        a = await trainer.claim("A", "batch-000", delay_ms=20)
        b = await trainer.claim("B", "batch-001")
        assert (await trainer.submit("B", b["job_id"]))["update_step"] == 1
        r = await trainer.submit("A", a["job_id"])
        assert r["status"] == "applied"
        assert r["stale_steps"] == 1
        assert r["update_step"] == 2

    run(go())


def test_two_steps_behind_forces_recompute(trainer):
    async def go():
        a = await trainer.claim("A", "batch-000", delay_ms=30)
        for bid in ("batch-001", "batch-002"):
            c = await trainer.claim("B", bid)
            await trainer.submit("B", c["job_id"])
        r = await trainer.submit("A", a["job_id"])
        assert r["status"] == "recompute_required"
        assert r["stale_steps"] == 2 > MAX_STALENESS
        assert (await trainer.recompute_status())["active"]["batch_id"] == "batch-000"
        # batch was not updated
        assert (await trainer.batch_detail("batch-000"))["applied"] is False

    run(go())


def test_recompute_allows_one_other_update_then_blocks(trainer):
    async def go():
        a = await trainer.claim("A", "batch-000", delay_ms=30)
        for bid in ("batch-001", "batch-002"):
            c = await trainer.claim("B", bid)
            await trainer.submit("B", c["job_id"])
        await trainer.submit("A", a["job_id"])  # schedules recompute @ v2

        b1 = await trainer.claim("B", "batch-003")
        r1 = await trainer.submit("B", b1["job_id"])
        assert r1["status"] == "applied"

        b2 = await trainer.claim("B", "batch-004")
        r2 = await trainer.submit("B", b2["job_id"])
        assert r2["status"] == "deferred"
        assert r2["reason"] == "waiting_for_recompute"

        rec = await trainer.claim("A", "batch-000", phase="recompute")
        rr = await trainer.submit("A", rec["job_id"])
        assert rr["status"] == "applied"
        assert rr["recompute_resolved"] is True
        assert (await trainer.recompute_status())["active"] is None

        r2b = await trainer.submit("B", b2["job_id"])
        assert r2b["status"] == "applied"

    run(go())


def test_batch_updates_only_once(trainer):
    async def go():
        c = await trainer.claim("A", "batch-000")
        first = await trainer.submit("A", c["job_id"])
        again = await trainer.submit("A", c["job_id"])
        assert again["status"] == "already_applied"
        assert again["update_step"] == first["update_step"]
        assert again["repeated"] is True
        c2 = await trainer.claim("A", "batch-000")
        assert c2["status"] == "already_applied"
        assert c2["update_step"] == first["update_step"]
        detail = await trainer.batch_detail("batch-000")
        assert detail["applications"] == 1
        assert (await trainer.model_snapshot())["version"] == 1

    run(go())


def test_pending_batch_is_not_reclaimed(trainer):
    async def go():
        c = await trainer.claim("A", "batch-000")
        c2 = await trainer.claim("B", "batch-000")
        assert c2["status"] == "already_pending"
        assert c2["pending_job_id"] == c["job_id"]

    run(go())


def test_claim_lease_expires_and_allows_reclaim():
    trainer = Trainer(
        TrainerConfig(n_batches=4, learning_rate=0.1, claim_lease_ms=40)
    )

    async def go():
        a = await trainer.claim("A", "batch-000")
        assert a["lease_active"] is True
        blocked = await trainer.claim("B", "batch-000")
        assert blocked["status"] == "already_pending"
        await asyncio.sleep(0.06)
        b = await trainer.claim("B", "batch-000")
        assert b["status"] == "claimed"
        assert b["lease_active"] is True
        # The abandoned job can no longer be applied.
        stale = await trainer.submit("A", a["job_id"])
        assert stale["status"] == "superseded"
        applied = await trainer.submit("B", b["job_id"])
        assert applied["status"] == "applied"
        assert (await trainer.model_snapshot())["stats"]["leases_expired"] == 1

    run(go())


def test_recompute_claimed_before_allowance_still_applies(trainer):
    """With a one-step allowance, a recompute job is at most one step behind."""

    async def go():
        a = await trainer.claim("A", "batch-000", delay_ms=30)
        for bid in ("batch-001", "batch-002"):
            c = await trainer.claim("B", bid)
            await trainer.submit("B", c["job_id"])
        await trainer.submit("A", a["job_id"])  # schedules recompute @ v2

        # Claim the recompute at v2, then let B use the single allowance.
        rec = await trainer.claim("A", "batch-000", phase="recompute", delay_ms=30)
        b1 = await trainer.claim("B", "batch-003")
        await trainer.submit("B", b1["job_id"])
        r = await trainer.submit("A", rec["job_id"])
        assert r["status"] == "applied"
        assert r["computed_version"] == 2
        assert r["stale_steps"] == 1
        assert r["recompute_resolved"] is True
        assert (await trainer.recompute_status())["active"] is None

    run(go())


def test_normal_claim_on_active_recompute_is_deferred(trainer):
    async def go():
        a = await trainer.claim("A", "batch-000", delay_ms=20)
        for bid in ("batch-001", "batch-002"):
            c = await trainer.claim("B", bid)
            await trainer.submit("B", c["job_id"])
        await trainer.submit("A", a["job_id"])
        c = await trainer.claim("A", "batch-000", phase="normal")
        assert c["status"] == "deferred"

    run(go())


def test_recompute_claim_supersedes_inflight_normal_job(trainer):
    async def go():
        a = await trainer.claim("A", "batch-000", delay_ms=20)
        for bid in ("batch-001", "batch-002"):
            c = await trainer.claim("B", bid)
            await trainer.submit("B", c["job_id"])
        await trainer.submit("A", a["job_id"])  # recompute pending for batch-000

        inflight = await trainer.claim(
            "A", "batch-000", delay_ms=40, phase="recompute"
        )
        assert inflight["status"] == "claimed"
        # The stale normal job (scheduled for recompute) yielded its slot.
        stale = await trainer.submit("A", a["job_id"])
        assert stale["status"] == "superseded"

        rr = await trainer.submit("A", inflight["job_id"])
        assert rr["status"] == "applied"
        assert rr["recompute_resolved"] is True

    run(go())


def test_two_workers_full_protocol_converges(trainer):
    async def go():
        initial = (await trainer.model_snapshot())["training_mse"]
        worker_batches = {
            "A": [f"batch-{i:03d}" for i in range(0, 4)],
            "B": [f"batch-{i:03d}" for i in range(4, 8)],
        }

        async def worker(name):
            for bid in worker_batches[name]:
                while True:
                    c = await trainer.claim(name, bid, delay_ms=1)
                    if c["status"] == "already_applied":
                        break
                    assert c["status"] == "claimed", c
                    r = await trainer.submit(name, c["job_id"])
                    if r["status"] == "applied":
                        break
                    if r["status"] == "recompute_required":
                        await asyncio.sleep(0.002)
                        continue
                    if r["status"] == "deferred":
                        await asyncio.sleep(0.002)
                        continue
                    raise AssertionError(r)

        await asyncio.gather(worker("A"), worker("B"))
        snap = await trainer.model_snapshot()
        assert snap["applied_batches"] == 8
        assert snap["version"] == 8
        assert snap["training_mse"] < initial

    run(go())


# --------------------------------------------------------------------- scoring
from app.trainer import MAX_PARALLEL_SCORES  # noqa: E402


def _score_key(trainer, job_id):
    job = trainer._jobs[job_id]
    return job.update_round_id, job.update_step


def test_applied_score_matches_applied_weights_and_step(trainer):
    async def go():
        c = await trainer.claim("A", "batch-000")
        r = await trainer.submit("A", c["job_id"])
        assert r["status"] == "applied"
        assert r["scored_version"] == r["update_step"] == 1
        expected = mse_loss(
            trainer.dataset.X, trainer.dataset.y,
            np.asarray(r["weights"]), r["bias"],
        )
        assert abs(r["training_mse"] - expected) < 1e-12
        assert r["score_error"] is None
        snap = await trainer.model_snapshot()
        assert snap["scored_version"] == snap["version"] == 1
        assert abs(snap["training_mse"] - expected) < 1e-12
        state = await trainer.state()
        assert state["model"]["scored_version"] == 1

    run(go())


def test_concurrent_reads_of_same_step_score_once():
    trainer = Trainer(
        TrainerConfig(n_batches=4, score_delay_ms=120, learning_rate=0.1)
    )

    async def go():
        # Version 0 of the current round is unscored right after reset.
        snapshots = await asyncio.gather(
            *[trainer.model_snapshot() for _ in range(5)]
        )
        stats = (await trainer.model_snapshot())["stats"]
        assert stats["score_computations"] == 1
        assert stats["score_cache_hits"] >= 1
        values = [s["training_mse"] for s in snapshots]
        assert values == [values[0]] * len(values)

    run(go())


def test_at_most_two_full_scores_run_in_parallel():
    trainer = Trainer(
        TrainerConfig(n_batches=8, score_delay_ms=80, learning_rate=0.1)
    )

    async def go():
        # Apply five distinct steps without triggering scoring (test hook),
        # then ask for all five scores at once.
        keys = []
        for i in range(5):
            c = await trainer.claim("A", f"batch-{i:03d}")
            _, key = trainer._submit_unlocked("A", c["job_id"])
            keys.append(key)
        await asyncio.gather(*[trainer._score_step(*k) for k in keys])
        stats = (await trainer.model_snapshot())["stats"]
        assert stats["score_computations"] == 5
        assert stats["score_max_active"] == MAX_PARALLEL_SCORES

    run(go())


def test_scoring_wait_does_not_block_claim_update_or_predict():
    trainer = Trainer(
        TrainerConfig(n_batches=6, score_delay_ms=250, learning_rate=0.1)
    )

    async def go():
        c1 = await trainer.claim("A", "batch-000")
        slow = asyncio.create_task(trainer.submit("A", c1["job_id"]))
        # Give the slow submit time to apply step 1 and start waiting on its
        # full-MSE score.
        await asyncio.sleep(0.03)

        c2 = await trainer.claim("B", "batch-001", delay_ms=1)
        # The second worker can still land its update while the first waits.
        quick = asyncio.create_task(trainer.submit("B", c2["job_id"]))
        await asyncio.sleep(0.03)
        # Read the version without going through /model, whose own score
        # request would queue behind the first one.
        assert trainer.version == 2
        assert not slow.done()
        assert not quick.done()

        prediction = await asyncio.wait_for(trainer.predict(), timeout=0.02)
        assert prediction["model_version"] == 2

        r1, r2 = await asyncio.gather(slow, quick)
        assert r1["training_mse"] is not None
        assert r2["training_mse"] is not None

    run(go())


def test_reset_returns_before_pending_score_finishes():
    trainer = Trainer(
        TrainerConfig(n_batches=4, score_delay_ms=300, learning_rate=0.1)
    )

    async def go():
        c = await trainer.claim("A", "batch-000")
        waiting = asyncio.create_task(trainer.submit("A", c["job_id"]))
        await asyncio.sleep(0.03)
        reset = await asyncio.wait_for(trainer.reset(), timeout=0.05)
        assert reset["version"] == 0
        assert waiting.done() is False
        waiting.cancel()
        await asyncio.gather(waiting, return_exceptions=True)

    run(go())


def test_waiter_before_reset_keeps_old_round_score():
    trainer = Trainer(
        TrainerConfig(n_batches=4, score_delay_ms=200, learning_rate=0.1)
    )

    async def go():
        # Round R: apply batch-000 (step 1), then resubmit it so the score
        # request is delayed while it waits on the semaphore/delay.
        c = await trainer.claim("A", "batch-000")
        await trainer.submit("A", c["job_id"])
        old_round = trainer.round_id
        old_weights = trainer.weights.copy()
        old_bias = float(trainer.bias)
        old_mse = mse_loss(
            trainer.dataset.X, trainer.dataset.y, old_weights, old_bias
        )

        # Reset while the old round's step-1 score is still being requested.
        # Use a slow score via direct _score_step to control timing.
        trainer.config.score_delay_ms = 200
        waiter = asyncio.create_task(trainer._score_step(old_round, 1))
        await asyncio.sleep(0.02)
        await trainer.reset()
        assert trainer.round_id == old_round + 1

        # New round: land a *different* step 1 (different weights).
        c2 = await trainer.claim("A", "batch-001")
        _, new_key = trainer._submit_unlocked("A", c2["job_id"])
        assert new_key == (trainer.round_id, 1)
        new_weights = trainer.weights.copy()
        new_bias = float(trainer.bias)
        new_mse = mse_loss(
            trainer.dataset.X, trainer.dataset.y, new_weights, new_bias
        )
        assert abs(new_mse - old_mse) > 1e-6

        old_score = await waiter
        assert old_score["round_id"] == old_round
        assert old_score["version"] == 1
        assert abs(old_score["mse"] - old_mse) < 1e-12

        new_score = await trainer._score_step(*new_key)
        assert new_score["round_id"] == new_round_id(trainer)
        assert abs(new_score["mse"] - new_mse) < 1e-12

    run(go())


def new_round_id(trainer) -> int:
    return trainer.round_id


def test_score_failure_reports_step_and_recovers_on_resubmit():
    trainer = Trainer(
        TrainerConfig(n_batches=4, learning_rate=0.1)
    )

    async def go():
        await trainer.set_score_fault(2, "injected score outage")
        c = await trainer.claim("A", "batch-000")
        r = await trainer.submit("A", c["job_id"])
        # The update is effective even though scoring failed.
        assert r["status"] == "applied"
        assert r["update_step"] == 1
        assert r["scored_version"] == 1
        assert r["training_mse"] is None
        assert "injected score outage" in r["score_error"]

        # /model retries the score; the second injected fault hits it too.
        snap = await trainer.model_snapshot()
        assert snap["version"] == 1
        assert snap["training_mse"] is None
        assert snap["scored_version"] == 1
        assert snap["score_error"] is not None

        # The failure was not cached: resubmitting the same job retrieves
        # step 1's score without updating the batch again.
        again = await trainer.submit("A", c["job_id"])
        assert again["status"] == "already_applied"
        assert again["repeated"] is True
        assert again["update_step"] == 1
        assert again["scored_version"] == 1
        assert again["training_mse"] is not None
        assert again["score_error"] is None
        expected = mse_loss(
            trainer.dataset.X, trainer.dataset.y, trainer.weights, trainer.bias
        )
        assert abs(again["training_mse"] - expected) < 1e-12

        detail = await trainer.batch_detail("batch-000")
        assert detail["applications"] == 1
        stats = (await trainer.model_snapshot())["stats"]
        assert stats["score_failures"] == 2

    run(go())
