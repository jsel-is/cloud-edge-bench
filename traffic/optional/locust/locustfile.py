"""Optional Locust script for manual Boutique load tests (not used by experiments)."""

import math
import random
import time

from locust import HttpUser, TaskSet, between, events, task


class BoutiqueTasks(TaskSet):
    """Online Boutique browsing tasks."""

    ENDPOINTS = [
        ("/", 40),
        ("/product/OLJCESPC7Z", 20),
        ("/cart", 15),
        ("/api/recommendations?productIds=OLJCESPC7Z", 15),
        ("/api/currency", 10),
    ]

    @task
    def browse(self) -> None:
        paths = [e[0] for e in self.ENDPOINTS]
        weights = [e[1] for e in self.ENDPOINTS]
        path = random.choices(paths, weights=weights, k=1)[0]
        self.client.get(path, name=path.split("?")[0])


class BoutiqueUser(HttpUser):
    """Standard boutique user."""

    tasks = [BoutiqueTasks]
    wait_time = between(0.5, 2.0)


_profile_state = {"start_time": time.time(), "profile": "constant", "params": {}}


@events.init_command_line_parser.add_listener
def add_custom_args(parser) -> None:
    parser.add_argument("--traffic-profile", type=str, default="constant")
    parser.add_argument("--profile-params", type=str, default="{}")


@events.test_start.add_listener
def on_test_start(environment, **kwargs) -> None:
    opts = environment.parsed_options
    _profile_state["profile"] = getattr(opts, "traffic_profile", "constant")
    _profile_state["start_time"] = time.time()
    import json

    try:
        _profile_state["params"] = json.loads(getattr(opts, "profile_params", "{}"))
    except json.JSONDecodeError:
        _profile_state["params"] = {}


@events.spawning_complete.add_listener
def adjust_users(environment, **kwargs) -> None:
    """Dynamically adjust user count based on traffic profile."""
    profile = _profile_state["profile"]
    params = _profile_state["params"]
    elapsed = time.time() - _profile_state["start_time"]

    target = _compute_target_users(profile, params, elapsed)
    if target != environment.runner.target_user_count:
        environment.runner.start(target, spawn_rate=max(1, target // 10))


def _compute_target_users(profile: str, params: dict, elapsed: float) -> int:
    if profile == "constant":
        return int(params.get("users", 50))
    if profile == "sinusoidal":
        min_u = int(params.get("min_users", 20))
        max_u = int(params.get("max_users", 200))
        period = float(params.get("period_seconds", 120))
        mid = (min_u + max_u) / 2
        amp = (max_u - min_u) / 2
        return int(mid + amp * math.sin(2 * math.pi * elapsed / period))
    if profile == "flash_crowd":
        base = int(params.get("base_users", 20))
        peak = int(params.get("peak_users", 500))
        ramp = float(params.get("ramp_seconds", 30))
        hold = float(params.get("hold_seconds", 120))
        if elapsed < ramp:
            return int(base + (peak - base) * (elapsed / ramp))
        if elapsed < ramp + hold:
            return peak
        return base
    if profile == "poisson":
        lam = float(params.get("lambda", 50))
        burst = int(params.get("burst_size", 10))
        return burst if random.random() < lam / 100 else random.randint(1, burst // 2)
    if profile == "diurnal":
        peak = int(params.get("peak_users", 150))
        trough = int(params.get("trough_users", 20))
        period = float(params.get("period_hours", 24)) * 3600
        mid = (peak + trough) / 2
        amp = (peak - trough) / 2
        return int(mid + amp * math.sin(2 * math.pi * elapsed / period - math.pi / 2))
    return int(params.get("users", 50))
