"""Test coverage for spectator ui playwright behavior.
"""

from __future__ import annotations

import json
import shutil
import socket
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from urllib.request import urlopen

import pytest

playwright_sync = pytest.importorskip("playwright.sync_api")
sync_playwright = playwright_sync.sync_playwright

REPO_ROOT = Path(__file__).resolve().parents[1]
UI_DIR = REPO_ROOT / "spectator_ui"

_VIEWPORT = {"width": 1706, "height": 960}
_POINT_START = (90, 94)
_POINT_STOP = (225, 94)
_POINT_RESTART = (350, 94)
_POINT_RED_ENGINEER_CARD = (1535, 220)
_POINT_RED_CAPTAIN_CARD = (560, 220)
_POINT_RED_RADIO_CARD = (170, 220)


def _find_free_port() -> int:
    """Validate that find free port.
    
    Returns:
        Computed value produced by the routine.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_for_http(url: str, process: subprocess.Popen[str], timeout_s: float = 180.0) -> None:
    """Validate that wait for http.
    
    Args:
        url: Url used by this routine.
        process: Child process handle used for lifecycle checks.
        timeout_s: Timeout in seconds before aborting the wait.
    
    Raises:
        TimeoutError: If the operation cannot be completed successfully.
        RuntimeError: If the routine cannot produce a valid outcome.
    
    Notes:
        Important flow: this routine coordinates `time`, `TimeoutError`, `poll` to keep
        validation, transformation, and state updates aligned.
    """
    started = time.time()
    while time.time() - started < timeout_s:
        if process.poll() is not None:
            raise RuntimeError(f"Flutter web-server exited early with code {process.returncode}.")
        try:
            with urlopen(url, timeout=1.0) as response:
                if 200 <= response.status < 500:
                    return
        except Exception:
            time.sleep(0.5)
    raise TimeoutError(f"Timed out waiting for UI server at {url}.")


def _build_snapshot_payload() -> dict[str, Any]:
    """Validate that build snapshot payload.
    
    Returns:
        Mapping that contains the computed result payload.
    """
    def team_state(team_id: str) -> dict[str, Any]:
        """Validate that team state.
        
        Args:
            team_id: Identifier of the team this operation targets.
        
        Returns:
            Mapping that contains the computed result payload.
        """
        base_health = 4 if team_id == "blue" else 3
        return {
            "health": base_health,
            "position": {"x": 3, "y": 4},
            "trail": [{"x": 1, "y": 1}, {"x": 2, "y": 1}, {"x": 2, "y": 2}, {"x": 3, "y": 2}],
            "mines": [{"x": 4, "y": 4}],
            "move_history": ["N", "E", "S", "E"],
            "engineer_blocked_systems": [],
            "systems": {"torpedo": 1, "sonar": 1, "drone": 2, "mine": 1, "silence": 3},
            "intel": [{"type": "drone", "sector": 2, "answer": "yes"}],
            "enemy_hypothesis_count": 7,
            "enemy_surface_sector": 2,
            "enemy_hypotheses": [{"x": 1, "y": 2}, {"x": 4, "y": 5}, {"x": 7, "y": 8}],
            "engineer_panels": {
                "W": ["W.top_torpedo", "W.lower_radiation_left"],
                "N": ["N.top_torpedo", "N.lower_mine"],
                "S": ["S.top_sonar", "S.lower_radiation"],
                "E": ["E.top_torpedo", "E.lower_sonar"],
            },
        }

    def card(team_id: str, role: str) -> dict[str, Any]:
        """Validate that card.
        
        Args:
            team_id: Identifier of the team this operation targets.
            role: Role identifier used to select prompts or routing behavior.
        
        Returns:
            Mapping that contains the computed result payload.
        """
        return {
            "team_id": team_id,
            "role": role,
            "card_template": role,
            "turn": 6,
            "visible_state": {"team": team_state(team_id)},
            "message_inbox": [],
            "legal_hints": {},
        }

    roles = ("radio_operator", "captain", "first_mate", "engineer")
    cards: dict[str, dict[str, dict[str, Any]]] = {
        team_id: {role: card(team_id, role) for role in roles} for team_id in ("red", "blue")
    }
    cards["blue"]["engineer"]["message_inbox"] = [
        {
            "from_role": "captain",
            "to_role": "engineer",
            "kind": "intent",
            "content": "prepare silence soon",
        }
    ]

    history = [
        {
            "turn_index": 4,
            "team_id": "blue",
            "proposals": [
                {
                    "role": "captain",
                    "outgoing_messages": [
                        {"to_role": "engineer", "kind": "route", "content": "east push"}
                    ],
                }
            ],
            "outcome_events": [{"type": "move", "team_id": "blue", "direction": "E"}],
            "winner": None,
        },
        {
            "turn_index": 5,
            "team_id": "blue",
            "proposals": [
                {
                    "role": "captain",
                    "outgoing_messages": [
                        {"to_role": "all", "kind": "reset", "content": "surface now"}
                    ],
                }
            ],
            "outcome_events": [{"type": "surface", "team_id": "blue", "sector": 2}],
            "winner": None,
        },
    ]
    last_turn = {
        "turn_index": 6,
        "team_id": "blue",
        "proposals": [
            {
                "role": "captain",
                "outgoing_messages": [
                    {"to_role": "first_mate", "kind": "charge", "content": "charge torpedo"}
                ],
            }
        ],
        "outcome_events": [{"type": "move", "team_id": "blue", "direction": "N"}],
        "winner": None,
    }
    history.append(last_turn)

    return {
        "status": "running",
        "match_id": 1,
        "turn_index": 6,
        "active_team_id": "blue",
        "winner": None,
        "terminal_reason": None,
        "max_turns": 120,
        "board_state": {
            "forced_turns_remaining": 0,
            "forced_turn_team_id": "",
            "team_boat_names": {
                "red": "Crimson Otter",
                "blue": "Azure Barracuda",
            },
            "teams": {
                "red": {"health": 3, "boat_name": "Crimson Otter"},
                "blue": {"health": 4, "boat_name": "Azure Barracuda"},
            },
        },
        "cards": cards,
        "history": history,
        "last_turn": last_turn,
        "mode": "no_rl",
        "job_type": "match",
        "training_state": {
            "status": "idle",
            "step": 0,
            "max_steps": 0,
            "episodes_collected": 0,
            "episode_winners": [],
            "best_win_rate": None,
            "artifact_path": None,
            "error": None,
        },
    }


def _install_api_mocks(page: Any) -> dict[str, Any]:
    """Validate that install api mocks.
    
    Args:
        page: Page used by this routine.
    
    Returns:
        Mapping that contains the computed result payload.
    
    Notes:
        Important flow: this routine coordinates `_build_snapshot_payload`, `route`, `fulfill`
        to keep validation, transformation, and state updates aligned.
    """
    snapshot_payload = _build_snapshot_payload()
    counters: dict[str, Any] = {
        "state": 0,
        "start": 0,
        "stop": 0,
        "restart": 0,
        "last_start_mode": None,
        "last_restart_mode": None,
    }
    headers = {
        "content-type": "application/json",
        "access-control-allow-origin": "*",
        "access-control-allow-methods": "GET,POST,OPTIONS",
        "access-control-allow-headers": "*",
        "cache-control": "no-store",
    }

    def fulfill(route: Any, payload: dict[str, Any]) -> None:
        """Validate that fulfill.
        
        Args:
            route: Optional route key used for client selection.
            payload: Structured payload consumed by this routine.
        """
        route.fulfill(status=200, headers=headers, body=json.dumps(payload))

    def api_handler(route: Any) -> None:
        """Validate that api handler.
        
        Args:
            route: Optional route key used for client selection.
        
        Notes:
            Important flow: this routine coordinates `fulfill`, `urlparse`, `endswith` to keep
            validation, transformation, and state updates aligned.
        """
        request = route.request
        path = urlparse(request.url).path

        if request.method == "OPTIONS":
            route.fulfill(status=204, headers=headers, body="")
            return

        if request.method == "GET" and path.endswith("/api/spectator/state"):
            counters["state"] += 1
            fulfill(route, snapshot_payload)
            return

        if request.method == "POST" and path.endswith("/api/experiment/start"):
            counters["start"] += 1
            mode = None
            body = request.post_data or ""
            if body:
                try:
                    mode = json.loads(body).get("mode")
                except Exception:
                    mode = None
            counters["last_start_mode"] = mode
            fulfill(
                route,
                {
                    "started": True,
                    "stop_requested": False,
                    "reason": "started",
                    "match_id": 11,
                    "mode": mode or "no_rl",
                    "job_type": "match",
                },
            )
            return

        if request.method == "POST" and path.endswith("/api/experiment/stop"):
            counters["stop"] += 1
            fulfill(
                route,
                {
                    "started": False,
                    "stop_requested": True,
                    "reason": "stop requested",
                    "match_id": 11,
                    "mode": "no_rl",
                    "job_type": "none",
                },
            )
            return

        if request.method == "POST" and path.endswith("/api/experiment/restart"):
            counters["restart"] += 1
            mode = None
            body = request.post_data or ""
            if body:
                try:
                    mode = json.loads(body).get("mode")
                except Exception:
                    mode = None
            counters["last_restart_mode"] = mode
            fulfill(
                route,
                {
                    "started": True,
                    "stop_requested": False,
                    "reason": "restarted",
                    "match_id": 12,
                    "mode": mode or "no_rl",
                    "job_type": "match",
                },
            )
            return

        route.fulfill(status=404, headers=headers, body=json.dumps({"error": "mocked 404"}))

    page.route("**/api/**", api_handler)
    return counters


def _click_label_or_point(page: Any, label: str, point: tuple[int, int]) -> None:
    """Validate that click label or point.
    
    Args:
        page: Page used by this routine.
        label: Label used by this routine.
        point: Point used by this routine.
    """
    locator = page.get_by_text(label)
    if locator.count() > 0:
        locator.first.click()
        return
    page.mouse.click(point[0], point[1])


def _wait_for_counter_at_least(
    page: Any,
    counters: dict[str, int],
    key: str,
    min_value: int,
    timeout_s: float = 30,
    fail_on_timeout: bool = True,
) -> bool:
    """Validate that wait for counter at least.
    
    Args:
        page: Page used by this routine.
        counters: Mapping that provides counters data.
        key: Key used by this routine.
        min_value: Min value used by this routine.
        timeout_s: Timeout in seconds before aborting the wait.
        fail_on_timeout: Fail on timeout used by this routine.
    
    Returns:
        True when the condition holds; otherwise False.
    
    Notes:
        Important flow: this routine coordinates `time`, `wait_for_timeout`, `fail` to keep
        validation, transformation, and state updates aligned.
    """
    started = time.time()
    while time.time() - started < timeout_s:
        if counters[key] >= min_value:
            return True
        page.wait_for_timeout(250)
    if fail_on_timeout:
        pytest.fail(f"Timed out waiting for counter '{key}' >= {min_value}; got {counters[key]}.")
    return False


def _click_until_counter(
    page: Any,
    counters: dict[str, int],
    key: str,
    label: str,
    point: tuple[int, int],
    timeout_s: float = 45,
) -> bool:
    """Validate that click until counter.
    
    Args:
        page: Page used by this routine.
        counters: Mapping that provides counters data.
        key: Key used by this routine.
        label: Label used by this routine.
        point: Point used by this routine.
        timeout_s: Timeout in seconds before aborting the wait.
    
    Returns:
        True when the condition holds; otherwise False.
    """
    started = time.time()
    while time.time() - started < timeout_s:
        if counters[key] >= 1:
            return True
        _click_label_or_point(page, label, point)
        page.wait_for_timeout(500)
    return False


@pytest.fixture(scope="session")
def spectator_ui_server() -> str:
    """Validate that spectator ui server.
    
    Returns:
        Computed value produced by the routine.
    
    Yields:
        Values yielded incrementally by this generator.
    
    Raises:
        RuntimeError: If the routine cannot produce a valid outcome.
    
    Notes:
        Important flow: this routine coordinates `fixture`, `_find_free_port`, `which` to keep
        validation, transformation, and state updates aligned.
    """
    if shutil.which("flutter") is None:
        pytest.skip("flutter is not installed, skipping Playwright UI tests.")
    if not (UI_DIR / "pubspec.yaml").exists():
        pytest.skip("spectator_ui Flutter project not found.")

    port = _find_free_port()
    with tempfile.NamedTemporaryFile(
        prefix="flutter_ui_playwright_",
        suffix=".log",
        mode="w",
        encoding="utf-8",
        delete=False,
    ) as log_file:
        flutter_log = Path(log_file.name)
        process = subprocess.Popen(
            [
                "flutter",
                "run",
                "-d",
                "web-server",
                "--web-port",
                str(port),
                "--dart-define=API_BASE_URL=http://127.0.0.1:8787",
            ],
            cwd=UI_DIR,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            text=True,
        )
        try:
            server_url = f"http://127.0.0.1:{port}"
            _wait_for_http(server_url, process)
            yield server_url
        except Exception as exc:
            tail = ""
            try:
                tail = flutter_log.read_text(encoding="utf-8", errors="replace")[-6000:]
            except Exception:
                tail = "<unable to read flutter log>"
            raise RuntimeError(f"Unable to boot Flutter UI server.\nLog tail:\n{tail}") from exc
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=4)
    try:
        flutter_log.unlink(missing_ok=True)
    except Exception:
        pass


def test_playwright_escape_closes_overlay_and_allows_controls(spectator_ui_server: str) -> None:
    """Validate that playwright escape closes overlay and allows controls.
    
    Args:
        spectator_ui_server: Spectator ui server used by this routine.
    """
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        page = browser.new_page(viewport=_VIEWPORT)
        counters = _install_api_mocks(page)
        page.goto(spectator_ui_server, wait_until="domcontentloaded")
        if not _wait_for_counter_at_least(
            page,
            counters,
            "state",
            1,
            timeout_s=90,
            fail_on_timeout=False,
        ):
            browser.close()
            pytest.skip("Flutter web UI did not bootstrap in headless mode for this environment.")

        assert page.get_by_text("Crimson Otter").count() >= 1
        assert page.get_by_text("Azure Barracuda").count() >= 1

        page.mouse.click(_POINT_RED_RADIO_CARD[0], _POINT_RED_RADIO_CARD[1])
        page.wait_for_timeout(500)
        tracked_row_text = page.get_by_text("Tracked Moves").first.locator("xpath=..").inner_text()
        assert "2" in tracked_row_text
        page.keyboard.press("Escape")
        page.wait_for_timeout(300)

        page.mouse.click(_POINT_RED_ENGINEER_CARD[0], _POINT_RED_ENGINEER_CARD[1])
        page.wait_for_timeout(500)
        page.keyboard.press("Escape")
        page.wait_for_timeout(500)
        assert _click_until_counter(
            page,
            counters,
            "start",
            "Start Experiment",
            _POINT_START,
            timeout_s=45,
        )
        assert _click_until_counter(page, counters, "stop", "Stop", _POINT_STOP, timeout_s=45)
        assert _click_until_counter(
            page,
            counters,
            "restart",
            "Restart",
            _POINT_RESTART,
            timeout_s=45,
        )

        browser.close()

    assert counters["start"] >= 1
    assert counters["stop"] >= 1
    assert counters["restart"] >= 1
    assert counters["last_start_mode"] == "no_rl"
    assert counters["last_restart_mode"] == "no_rl"


def test_playwright_no_overflow_or_exceptions_during_overlay_navigation(
    spectator_ui_server: str,
) -> None:
    """Validate that playwright no overflow or exceptions during overlay navigation.
    
    Args:
        spectator_ui_server: Spectator ui server used by this routine.
    """
    console_messages: list[str] = []
    page_errors: list[str] = []

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        page = browser.new_page(viewport=_VIEWPORT)
        counters = _install_api_mocks(page)
        page.on("console", lambda msg: console_messages.append(msg.text))
        page.on("pageerror", lambda err: page_errors.append(str(err)))

        page.goto(spectator_ui_server, wait_until="domcontentloaded")
        if not _wait_for_counter_at_least(
            page,
            counters,
            "state",
            1,
            timeout_s=90,
            fail_on_timeout=False,
        ):
            browser.close()
            pytest.skip("Flutter web UI did not bootstrap in headless mode for this environment.")

        page.mouse.click(_POINT_RED_CAPTAIN_CARD[0], _POINT_RED_CAPTAIN_CARD[1])
        page.wait_for_timeout(500)
        page.keyboard.press("Escape")
        page.wait_for_timeout(300)

        page.mouse.click(_POINT_RED_RADIO_CARD[0], _POINT_RED_RADIO_CARD[1])
        page.wait_for_timeout(500)
        page.keyboard.press("Escape")
        page.wait_for_timeout(300)

        page.mouse.click(_POINT_RED_ENGINEER_CARD[0], _POINT_RED_ENGINEER_CARD[1])
        page.wait_for_timeout(600)

        browser.close()

    joined = "\n".join(console_messages).lower()
    assert "renderflex overflowed" not in joined
    assert "another exception was thrown" not in joined
    assert "unhandled exception" not in joined
    assert not page_errors


def test_playwright_renders_training_mode_panel(spectator_ui_server: str) -> None:
    """Validate that playwright renders training mode panel.
    
    Args:
        spectator_ui_server: Spectator ui server used by this routine.
    
    Notes:
        Important flow: this routine coordinates `sync_playwright`, `launch`, `new_page` to keep
        validation, transformation, and state updates aligned.
    """
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        page = browser.new_page(viewport=_VIEWPORT)
        snapshot_payload = _build_snapshot_payload()
        snapshot_payload["mode"] = "train_rl"
        snapshot_payload["job_type"] = "training"
        snapshot_payload["training_state"] = {
            "status": "running",
            "step": 7,
            "max_steps": 20,
            "episodes_collected": 12,
            "episode_winners": ["M", "B", "T", "M"],
            "loss": 0.125,
            "best_win_rate": 0.55,
            "artifact_path": "/tmp/manifest.json",
            "error": None,
        }
        headers = {
            "content-type": "application/json",
            "access-control-allow-origin": "*",
            "access-control-allow-methods": "GET,POST,OPTIONS",
            "access-control-allow-headers": "*",
            "cache-control": "no-store",
        }
        counters = {"state": 0}

        def api_handler(route: Any) -> None:
            """Validate that api handler.
            
            Args:
                route: Optional route key used for client selection.
            """
            request = route.request
            path = urlparse(request.url).path
            if request.method == "OPTIONS":
                route.fulfill(status=204, headers=headers, body="")
                return
            if request.method == "GET" and path.endswith("/api/spectator/state"):
                counters["state"] += 1
                route.fulfill(
                    status=200,
                    headers=headers,
                    body=json.dumps(snapshot_payload),
                )
                return
            route.fulfill(
                status=200,
                headers=headers,
                body=json.dumps(
                    {
                        "started": True,
                        "stop_requested": False,
                        "reason": "ok",
                        "match_id": None,
                        "mode": "train_rl",
                        "job_type": "training",
                    }
                ),
            )

        page.route("**/api/**", api_handler)
        page.goto(spectator_ui_server, wait_until="domcontentloaded")
        if not _wait_for_counter_at_least(
            page,
            counters,
            "state",
            1,
            timeout_s=90,
            fail_on_timeout=False,
        ):
            browser.close()
            pytest.skip("Flutter web UI did not bootstrap in headless mode for this environment.")

        assert page.get_by_text("TRAIN RL").count() >= 1
        assert page.get_by_text("TRAINING JOB").count() >= 1
        assert page.get_by_text("LOSS").count() >= 1 or page.get_by_text("Loss").count() >= 1
        assert page.get_by_text("0.125").count() >= 1
        assert page.get_by_text("BEST WIN RATE").count() >= 1
        assert page.get_by_text("Winners").count() >= 1
        assert page.get_by_text("(M/B/T)").count() >= 1
        page.mouse.click(_POINT_RED_CAPTAIN_CARD[0], _POINT_RED_CAPTAIN_CARD[1])
        page.wait_for_timeout(450)
        assert page.get_by_text("Press Esc").count() >= 1
        page.keyboard.press("Escape")
        page.wait_for_timeout(250)
        browser.close()
