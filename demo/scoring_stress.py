"""Live scoring-concurrency checks against a running service.

Exercises the four guarantees added for full-dataset MSE scoring:

1. Same ``(round_id, version)`` requested concurrently is computed once.
2. At most ``max_parallel_scores`` (=2) full scorings run at once.
3. While a submit waits on a score, other batches keep applying and
   ``/predict`` still answers.
4. A reset returns immediately and a waiter that started before it still
   receives the *old* round's score; the new round scores its own step
   independently.  Finally, a scoring failure returns the effective step
   plus ``score_error`` and a resubmit recovers that step's score.

Start the service with some scoring latency so the windows are observable:

    TRAIN_SCORE_DELAY_MS=250 TRAIN_CLAIM_LEASE_MS=20000 \\
      uvicorn app.main:app --port 8000
    python demo/scoring_stress.py            # needs pip install httpx
"""

from __future__ import annotations

import asyncio
import os
import sys
import time

import httpx

BASE = os.getenv("PUMP_API", "http://localhost:8000")


async def get(client, path):
    r = await client.get(f"{BASE}{path}")
    r.raise_for_status()
    return r.json()


async def post(client, path, payload=None):
    r = await client.post(f"{BASE}{path}", json=payload or {})
    r.raise_for_status()
    return r.json()


async def train_one(client, worker, batch, results):
    for _ in range(600):
        c = await post(client, "/claim", {"worker_id": worker, "batch_id": batch})
        if c["status"] == "already_applied":
            return
        if c["status"] in ("deferred", "already_pending"):
            await asyncio.sleep(0.01)
            continue
        if c["status"] != "claimed":
            raise RuntimeError(c)
        job = c["job_id"]
        for _ in range(600):
            r = await post(client, "/submit", {"worker_id": worker, "job_id": job})
            if r["status"] in ("applied", "already_applied"):
                results.append(r)
                return
            if r["status"] in ("deferred", "recompute_required"):
                await asyncio.sleep(0.01)
                continue
            break
    raise RuntimeError(f"{batch} did not converge")


def score_stats(model):
    return {k: v for k, v in model["stats"].items() if k.startswith("score")}


async def main() -> None:
    async with httpx.AsyncClient(timeout=120.0) as client:
        print("config:", (await get(client, "/config")))

        # --- 1. single-flight on the same step -------------------------------
        await post(client, "/admin/reset")
        # Warm the step: the first read computes it; a second read is a cache
        # hit and therefore reports the settled counters.
        await get(client, "/model")
        before = score_stats(await get(client, "/model"))
        t = time.monotonic()
        snaps = await asyncio.gather(*[get(client, "/model") for _ in range(8)])
        took = time.monotonic() - t
        after = score_stats(await get(client, "/model"))
        print(f"8 concurrent /model on step 0: {took*1000:.0f} ms, "
              f"computations +{after['score_computations'] - before['score_computations']}, "
              f"cache_hits +{after['score_cache_hits'] - before['score_cache_hits']}")
        assert after["score_computations"] == before["score_computations"]
        assert len({s["training_mse"] for s in snaps}) == 1

        # --- 2 & 3. two workers; probe /predict and /claim during waits -----
        results: list[dict] = []
        stop = asyncio.Event()
        latencies = {"predict": [], "claim": []}

        async def probe():
            while not stop.is_set():
                t0 = time.monotonic()
                await post(client, "/predict")
                latencies["predict"].append(time.monotonic() - t0)
                applied = [r["batch_id"] for r in results]
                if applied:
                    t0 = time.monotonic()
                    await post(client, "/claim",
                               {"worker_id": "probe", "batch_id": applied[-1]})
                    latencies["claim"].append(time.monotonic() - t0)
                await asyncio.sleep(0.02)

        async def run_worker(name, own):
            for b in own:
                await train_one(client, name, b, results)

        batches = [f"batch-{i:03d}" for i in range(36)]
        t0 = time.monotonic()
        prober = asyncio.create_task(probe())
        await asyncio.gather(run_worker("A", batches[:18]),
                             run_worker("B", batches[18:]))
        stop.set()
        await prober
        wall = time.monotonic() - t0

        model = await get(client, "/model")
        print(f"two workers: wall={wall:.2f}s version={model['version']} "
              f"applied={model['applied_batches']}/36 "
              f"mse={model['training_mse']:.6f} "
              f"scored_version={model['scored_version']}")
        print("score stats:", score_stats(model))
        for name, samples in latencies.items():
            p = sorted(samples)
            print(f"probe {name}: n={len(p)} p50={p[len(p)//2]*1000:.0f} ms "
                  f"max={max(p)*1000:.0f} ms")
        assert model["version"] == 36
        assert model["scored_version"] == model["version"]
        assert model["stats"]["score_max_active"] <= 2
        assert all(r["scored_version"] == r["update_step"] for r in results)
        errors = [r for r in results if r["score_error"]]
        assert not errors, errors

        # --- 4. reset while a score is pending ------------------------------
        await post(client, "/admin/score-fault", {"fail_next": 0})
        await post(client, "/admin/reset")
        c = await post(client, "/claim", {"worker_id": "A", "batch_id": "batch-000"})
        p1 = await post(client, "/submit", {"worker_id": "A", "job_id": c["job_id"]})
        old_mse = p1["training_mse"]
        old_round = (await get(client, "/state"))["model"]["round_id"]

        pending = asyncio.create_task(
            post(client, "/submit", {"worker_id": "A", "job_id": c["job_id"]})
        )
        await asyncio.sleep(0.3)  # let it block on the slow score
        t = time.monotonic()
        rst = await post(client, "/admin/reset")
        reset_ms = (time.monotonic() - t) * 1000
        print(f"reset during pending score: {reset_ms:.0f} ms -> version {rst['version']}")
        assert reset_ms < 100
        old = await pending
        print(f"pre-reset waiter -> round {old_round}, step {old['update_step']}, "
              f"mse {old['training_mse']:.6f}")
        assert old["training_mse"] == old_mse

        c2 = await post(client, "/claim", {"worker_id": "B", "batch_id": "batch-010"})
        p2 = await post(client, "/submit", {"worker_id": "B", "job_id": c2["job_id"]})
        print(f"new round step {p2['update_step']} mse {p2['training_mse']:.6f} "
              f"(scored_version={p2['scored_version']})")
        assert abs(p2["training_mse"] - old_mse) > 1e-9
        assert (await get(client, "/batches/batch-010"))["applications"] == 1

        # --- 5. scoring failure: effective step + error, resubmit recovers --
        await post(client, "/admin/reset")
        await post(client, "/admin/score-fault",
                   {"fail_next": 2, "message": "boom"})
        c3 = await post(client, "/claim", {"worker_id": "A", "batch_id": "batch-000"})
        r3 = await post(client, "/submit", {"worker_id": "A", "job_id": c3["job_id"]})
        print("failed score submit ->", {
            "status": r3["status"], "update_step": r3["update_step"],
            "scored_version": r3["scored_version"],
            "training_mse": r3["training_mse"], "score_error": r3["score_error"],
        })
        assert r3["status"] == "applied" and r3["update_step"] == 1
        assert r3["training_mse"] is None and "boom" in r3["score_error"]
        m = await get(client, "/model")
        print("failed score /model ->", {
            "version": m["version"], "scored_version": m["scored_version"],
            "training_mse": m["training_mse"], "score_error": m["score_error"],
        })
        assert m["scored_version"] == m["version"] and m["score_error"]
        again = await post(client, "/submit",
                           {"worker_id": "A", "job_id": c3["job_id"]})
        print("resubmit ->", {
            "status": again["status"], "update_step": again["update_step"],
            "scored_version": again["scored_version"],
            "training_mse": again["training_mse"],
        })
        assert again["status"] == "already_applied"
        assert again["update_step"] == 1 and again["training_mse"] is not None
        assert (await get(client, "/batches/batch-000"))["applications"] == 1

        print("ALL SCORING CHECKS PASSED")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except httpx.ConnectError:
        print(f"Could not reach {BASE}; start the service first.", file=sys.stderr)
        sys.exit(1)
