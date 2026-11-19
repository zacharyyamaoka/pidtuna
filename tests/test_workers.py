"""The sim pool's size: the CPUs this process may run on, and a cap a shared machine sets without touching the code."""

from __future__ import annotations

import os

from pidtuna.plants.servo_sim import WORKERS_ENV, pool_workers


def test_the_pool_never_exceeds_the_cpus_this_process_may_use(monkeypatch):
    monkeypatch.delenv(WORKERS_ENV, raising=False)
    allowed = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    assert 1 <= pool_workers(100) <= max(1, allowed - 2)
    assert pool_workers(1) == 1


def test_an_environment_variable_caps_the_pool(monkeypatch):
    monkeypatch.setenv(WORKERS_ENV, "2")
    assert pool_workers(100) <= 2
    monkeypatch.setenv(WORKERS_ENV, "0")
    assert pool_workers(100) == 1  # never below one process
