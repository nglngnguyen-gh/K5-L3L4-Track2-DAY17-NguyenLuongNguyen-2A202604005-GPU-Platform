"""Section 2 · autoscaling policies.  YOU EDIT THIS FILE (policy_queue).

A policy is called every DECIDE_EVERY seconds with an observation and a dict it may use
as memory. It returns the number of workers it wants (the controller clamps to [MIN, MAX]).

    Obs fields:
      t            seconds since start
      waiting      tasks in the queue, not started
      running      tasks being served right now
      ready        workers that finished cold start and take work
      starting     workers still in cold start (they cost money, serve nothing)
      cpu          mean CPU utilisation of ready workers, 0..1
      cold_s       cold start of one worker, seconds (from your Section 1 result)
      capacity     tasks/s one ready worker can serve
"""
from __future__ import annotations

import math
from dataclasses import dataclass

MIN_WORKERS, MAX_WORKERS = 1, 16
DECIDE_EVERY = 5


@dataclass
class Obs:
    t: float
    waiting: int
    running: int
    ready: int
    starting: int
    cpu: float
    cold_s: float
    capacity: float


def policy_cpu(obs: Obs, mem: dict) -> int:
    """Baseline, shaped like the Kubernetes HPA: desired = ceil(current * metric / target),
    tolerance 10 %, scale-down only after the recommendation has stayed lower for 30 s."""
    target, tol, window = 0.60, 0.10, 30
    current = obs.ready + obs.starting
    ratio = obs.cpu / target
    desired = current if abs(ratio - 1) <= tol else math.ceil(current * ratio)
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, desired))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= window]
    if desired < current:
        desired = max(d for _, d in hist)
    return desired


def policy_queue(obs: Obs, mem: dict) -> int:
    """TODO (section 2, stage 6): scale on the work that is waiting, not on CPU.

    Things a good answer thinks about (no formula given on purpose):
      * how much work one worker clears per decision interval
      * workers that are still starting will help soon, but not now
      * a burst that lasts less than one cold start
      * scaling down too eagerly, then paying the cold start again
    """
    dt = DECIDE_EVERY
    # 1. Arrival rate. `running` = tasks served this second; the change in the queue over the
    #    last interval adds what arrived but was not served. Smooth it, but react to rises fast.
    prev_waiting = mem.get("waiting", obs.waiting)
    lam_now = max(0.0, obs.running + (obs.waiting - prev_waiting) / dt)
    mem["waiting"] = obs.waiting
    lam_avg = 0.5 * mem.get("lam", lam_now) + 0.5 * lam_now
    mem["lam"] = lam_avg
    lam = max(lam_now, lam_avg)

    # 2. Workers to keep up with arrivals, with 30 % headroom for Poisson noise.
    keep_up = lam * 1.3 / obs.capacity

    # 3. Workers to drain the backlog. New workers only help after a cold start, so spread
    #    the backlog over half a cold start (at least one decision interval).
    horizon = max(dt, 0.5 * obs.cold_s)
    drain = obs.waiting / (obs.capacity * horizon)

    desired = math.ceil(keep_up + drain)

    # 4. Target counts ready + starting together (desired is a total), so workers still in
    #    cold start are not ordered twice. Scale down only to the highest recommendation of the
    #    last max(10 s, cold start): dropping a worker we need again soon would cost a full
    #    cold start, so waiting about one cold start before releasing it is cheaper.
    window = max(10.0, obs.cold_s)
    hist = [(t, d) for t, d in mem.get("recs", []) if obs.t - t < window] + [(obs.t, desired)]
    mem["recs"] = hist
    current = obs.ready + obs.starting
    if desired < current:
        desired = min(current, max(d for _, d in hist))
    return desired


POLICIES = {"cpu": policy_cpu, "queue": policy_queue}
