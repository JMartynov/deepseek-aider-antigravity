"""
Deep Test Suite: Delegation Modes (--mode) plus the two live-session hardening
fixes in scripts/aider_bridge.py (pre-worktree COST-GUARD ordering and
state.json / reply_session context-settings persistence).
"""

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import aider_bridge


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _boom(*a, **k):
    raise AssertionError("unexpected call (network/subprocess/scope/turn)")


def _mock_aider_subprocess(monkeypatch, stdout="", stderr="", returncode=0, raise_exc=None):
    """Mock subprocess.run for aider (uvx) + git, capturing uvx invocations."""
    calls = []

    def mock_run(cmd, cwd=None, capture_output=True, text=True, env=None, **kwargs):
        if cmd and cmd[0] == "uvx":
            if raise_exc is not None:
                raise raise_exc
            calls.append(list(cmd))
            if "--chat-history-file" in cmd:
                ch_path = Path(cmd[cmd.index("--chat-history-file") + 1])
                ch_path.parent.mkdir(parents=True, exist_ok=True)
                ch_path.touch()
        return SimpleNamespace(returncode=returncode, stdout=stdout, stderr=stderr)

    monkeypatch.setattr(aider_bridge.subprocess, "run", mock_run)
    monkeypatch.setattr(aider_bridge, "fetch_account_balance", lambda *a, **k: None)
    return calls


def _run_main(monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", ["aider_bridge.py"] + argv)
    aider_bridge.main()


def _capture_turn(monkeypatch):
    captured = {}

    def fake_run_turn(task_id, message, files, cwd, **kwargs):
        captured["task_id"] = task_id
        captured["message"] = message
        captured["files"] = list(files)
        captured["kwargs"] = kwargs

    monkeypatch.setattr(aider_bridge, "run_turn", fake_run_turn)
    return captured


def _capture_search(monkeypatch):
    captured = {}

    def fake_run_search(query, cwd, **kwargs):
        captured["query"] = query
        captured["kwargs"] = kwargs

    monkeypatch.setattr(aider_bridge, "run_search", fake_run_search)
    return captured


def _awaiting_state(task_id, files, *, max_context_kb, allow_large_context, mode="medium"):
    return {
        "task_id": task_id,
        "status": "AWAITING_DECISION",
        "stage": "IMPLEMENTATION",
        "pending_qid": "q_1",
        "files": list(files),
        "read_files": [],
        "model": "deepseek/deepseek-flash",
        "thinking": "auto",
        "reasoning_effort": "low",
        "map_tokens": 512,
        "architect": False,
        "editor_model": None,
        "test_cmd": None,
        "lint_cmd": None,
        "turn_count": 2,
        "auto_merge": True,
        "worktree": False,
        "mode": mode,
        "max_context_kb": max_context_kb,
        "allow_large_context": allow_large_context,
    }


def _write_state(root: Path, task_id: str, state: dict) -> Path:
    sd = root / ".aider-sessions" / task_id
    sd.mkdir(parents=True, exist_ok=True)
    (sd / "state.json").write_text(json.dumps(state))
    return sd


def _read_state(root: Path, task_id: str) -> dict:
    return json.loads((root / ".aider-sessions" / task_id / "state.json").read_text())


# ---------------------------------------------------------------------------
# 1. SUPPORTED_MODES & --mode CLI wiring / persistence
# ---------------------------------------------------------------------------

def test_supported_modes_constant():
    assert aider_bridge.SUPPORTED_MODES == (
        "auto", "max-delegate", "medium", "detailed", "research",
    )


@pytest.mark.parametrize("mode_val", ["auto", "max-delegate", "medium", "detailed", "research"])
def test_dispatch_forwards_mode_to_run_dispatch(monkeypatch, mode_val):
    captured = {}

    def fake_run_dispatch(task_id, message, files, cwd, **kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(aider_bridge, "run_dispatch", fake_run_dispatch)
    _run_main(monkeypatch, [
        "dispatch", "--task-id", "m_fwd", "--message", "Do work",
        "--files", "app.py", "--mode", mode_val, "--cwd", ".",
    ])
    assert captured["mode"] == mode_val


@pytest.mark.parametrize("mode_val", ["auto", "max-delegate", "medium", "detailed", "research"])
def test_run_turn_persists_mode_in_state(monkeypatch, tmp_path, mode_val):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    _mock_aider_subprocess(monkeypatch, stdout="Applied edit to app.py\n")
    task_id = "persist_" + mode_val.replace("-", "_")
    with pytest.raises(SystemExit) as exc:
        aider_bridge.run_turn(task_id, "msg", ["app.py"], tmp_path, mode=mode_val)
    assert exc.value.code == 0
    assert _read_state(tmp_path, task_id)["mode"] == mode_val


def test_dispatch_mode_medium_persists_mode_in_state(monkeypatch, tmp_path):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    _mock_aider_subprocess(monkeypatch, stdout="Applied edit to app.py\n")
    with pytest.raises(SystemExit) as exc:
        _run_main(monkeypatch, [
            "dispatch", "--task-id", "disp_med", "--message", "Implement helper",
            "--files", "app.py", "--mode", "medium", "--cwd", str(tmp_path),
        ])
    assert exc.value.code == 0
    assert _read_state(tmp_path, "disp_med")["mode"] == "medium"


# ---------------------------------------------------------------------------
# 2a. Mode `auto` — backward-compatible classification
# ---------------------------------------------------------------------------

def test_mode_auto_backward_compatible_classification(monkeypatch):
    captured = _capture_turn(monkeypatch)
    cases = [
        (["docs/page.md"], "Update page", "patch"),
        (["a.py", "b.py"], "Add helper", "surgical"),
        ([f"m{i}.py" for i in range(6)], "Update modules", "architect"),
        (["a.py"], "refactor ast visitors", "architect"),
    ]
    for files, message, expected in cases:
        argv = [
            "dispatch", "--task-id", "auto_" + expected,
            "--message", message, "--mode", "auto", "--cwd", "."] + ["--files"] + files
        _run_main(monkeypatch, argv)
        assert captured["kwargs"]["tier"] == expected


def test_mode_auto_no_files_routes_to_research(monkeypatch):
    monkeypatch.setattr(aider_bridge, "run_turn", _boom)
    captured = _capture_search(monkeypatch)
    _run_main(monkeypatch, [
        "dispatch", "--task-id", "auto_res", "--message", "What is PEP 695?",
        "--mode", "auto", "--cwd", ".",
    ])
    assert captured["query"] == "What is PEP 695?"


# ---------------------------------------------------------------------------
# 2b. Mode `detailed`
# ---------------------------------------------------------------------------

def test_mode_detailed_requires_files_exit_2(monkeypatch, capsys):
    monkeypatch.setattr(aider_bridge, "run_scope", _boom)
    monkeypatch.setattr(aider_bridge, "run_turn", _boom)
    monkeypatch.setattr(aider_bridge, "run_search", _boom)
    monkeypatch.setattr(aider_bridge, "create_task_worktree", _boom)
    monkeypatch.setattr(aider_bridge.subprocess, "run", _boom)
    with pytest.raises(SystemExit) as exc:
        _run_main(monkeypatch, [
            "dispatch", "--task-id", "det_nofiles", "--message", "Do work",
            "--mode", "detailed", "--auto-scope", "--cwd", ".",
        ])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "[MODE:detailed] Error: --files is required in detailed mode." in err


def test_mode_detailed_forces_defaults_over_tier(monkeypatch):
    captured = _capture_turn(monkeypatch)
    files = [f"m{i}.py" for i in range(6)]
    argv = [
        "dispatch", "--task-id", "det_defaults",
        "--message", "refactor ast visitors", "--mode", "detailed", "--cwd", ".",
    ] + ["--files"] + files
    _run_main(monkeypatch, argv)
    kw = captured["kwargs"]
    assert kw["model"] == "deepseek/deepseek-flash"
    assert kw["thinking"] == "off"
    assert kw["reasoning_effort"] is None
    assert kw["map_tokens"] == 0
    assert kw["architect"] is False
    assert kw["editor_model"] is None
    assert kw["plan_align"] is False


# ---------------------------------------------------------------------------
# 2c. Mode `medium`
# ---------------------------------------------------------------------------

def test_mode_medium_auto_scopes_with_1024(monkeypatch):
    scope_calls = []

    def fake_run_scope(message, cwd, map_tokens=1536, **kwargs):
        scope_calls.append(map_tokens)
        return {
            "editable_files": ["a.py", "b.py"],
            "read_files": ["contracts.py"],
            "suggested_test_cmd": "uv run pytest tests/test_a.py -q",
            "confidence": "high",
        }

    monkeypatch.setattr(aider_bridge, "run_scope", fake_run_scope)
    captured = _capture_turn(monkeypatch)
    _run_main(monkeypatch, [
        "dispatch", "--task-id", "med_scope", "--message", "Implement verify_token",
        "--mode", "medium", "--cwd", ".",
    ])
    assert scope_calls == [1024]
    kw = captured["kwargs"]
    assert captured["files"] == ["a.py", "b.py"]
    assert "contracts.py" in kw["read_files"]
    assert kw["test_cmd"] == "uv run pytest tests/test_a.py -q"
    assert kw["map_tokens"] == 512
    assert kw["model"] == "deepseek/deepseek-flash"
    assert kw["thinking"] == "auto"
    assert kw["reasoning_effort"] == "low"
    assert kw["architect"] is False
    assert kw["plan_align"] is False


@pytest.mark.parametrize("mode_val", ["medium", "max-delegate"])
@pytest.mark.parametrize("scope_result", [
    {"editable_files": [], "confidence": "low"},
    {"editable_files": [], "confidence": "high"},
], ids=["low-confidence", "empty-editable"])
def test_scope_gate_exits_14(monkeypatch, capsys, mode_val, scope_result):
    monkeypatch.setattr(aider_bridge, "run_scope", lambda *a, **k: scope_result)
    monkeypatch.setattr(aider_bridge, "run_turn", _boom)
    with pytest.raises(SystemExit) as exc:
        _run_main(monkeypatch, [
            "dispatch", "--task-id", "scope_gate", "--message", "Do work",
            "--mode", mode_val, "--cwd", ".",
        ])
    assert exc.value.code == 14
    assert "escalate to Antigravity research subagent" in capsys.readouterr().out


def test_mode_medium_explicit_files_skips_scope(monkeypatch):
    monkeypatch.setattr(aider_bridge, "run_scope", _boom)
    captured = _capture_turn(monkeypatch)
    _run_main(monkeypatch, [
        "dispatch", "--task-id", "med_explicit", "--message", "Implement verify_token",
        "--files", "a.py", "--test-cmd", "pytest -q", "--mode", "medium", "--cwd", ".",
    ])
    kw = captured["kwargs"]
    assert kw["map_tokens"] == 0
    assert kw["model"] == "deepseek/deepseek-flash"
    assert kw["thinking"] == "auto"
    assert kw["reasoning_effort"] == "low"
    assert kw["architect"] is False
    assert kw["test_cmd"] == "pytest -q"


def test_mode_medium_sets_architect_for_many_files(monkeypatch):
    captured = _capture_turn(monkeypatch)
    files = [f"m{i}.py" for i in range(6)]
    argv = [
        "dispatch", "--task-id", "med_arch", "--message", "Update modules",
        "--mode", "medium", "--cwd", ".",
    ] + ["--files"] + files
    _run_main(monkeypatch, argv)
    assert captured["kwargs"]["architect"] is True


def test_mode_medium_sets_architect_for_forced_tier(monkeypatch):
    captured = _capture_turn(monkeypatch)
    _run_main(monkeypatch, [
        "dispatch", "--task-id", "med_arch_forced", "--message", "Update module",
        "--files", "a.py", "--tier", "architect", "--mode", "medium", "--cwd", ".",
    ])
    assert captured["kwargs"]["architect"] is True


# ---------------------------------------------------------------------------
# 2d. Mode `max-delegate`
# ---------------------------------------------------------------------------

def test_mode_max_delegate_auto_scopes_with_1536(monkeypatch):
    scope_calls = []

    def fake_run_scope(message, cwd, map_tokens=1536, **kwargs):
        scope_calls.append(map_tokens)
        return {
            "editable_files": ["a.py"],
            "read_files": ["util.py"],
            "suggested_test_cmd": "uv run pytest tests/test_a.py -q",
            "confidence": "high",
        }

    monkeypatch.setattr(aider_bridge, "run_scope", fake_run_scope)
    captured = _capture_turn(monkeypatch)
    _run_main(monkeypatch, [
        "dispatch", "--task-id", "max_scope", "--message", "Implement verify_token",
        "--mode", "max-delegate", "--cwd", ".",
    ])
    assert scope_calls == [1536]
    kw = captured["kwargs"]
    assert captured["files"] == ["a.py"]
    assert "util.py" in kw["read_files"]
    assert kw["test_cmd"] == "uv run pytest tests/test_a.py -q"
    assert kw["map_tokens"] == 512
    assert kw["plan_align"] is False
    assert kw["architect"] is False
    assert kw["thinking"] == "auto"
    assert kw["reasoning_effort"] == "low"


def test_mode_max_delegate_bumps_map_tokens_for_explicit_files(monkeypatch):
    captured = _capture_turn(monkeypatch)
    _run_main(monkeypatch, [
        "dispatch", "--task-id", "max_bump", "--message", "Fix typo",
        "--files", "a.py", "--mode", "max-delegate", "--cwd", ".",
    ])
    kw = captured["kwargs"]
    assert kw["map_tokens"] == 512
    assert kw["thinking"] == "auto"
    assert kw["reasoning_effort"] == "low"
    assert kw["architect"] is False


@pytest.mark.parametrize("files,message", [
    ([f"m{i}.py" for i in range(6)], "Update modules"),
    (["a.py"], "refactor ast visitors"),
], ids=["many-files", "architect-keywords"])
def test_mode_max_delegate_upgrades_to_architect(monkeypatch, files, message):
    captured = _capture_turn(monkeypatch)
    argv = [
        "dispatch", "--task-id", "max_arch", "--message", message,
        "--mode", "max-delegate", "--cwd", ".",
    ] + ["--files"] + files
    _run_main(monkeypatch, argv)
    kw = captured["kwargs"]
    assert kw["architect"] is True
    assert kw["model"] == "deepseek/deepseek-reasoner"
    assert kw["editor_model"] == "deepseek/deepseek-flash"
    assert kw["thinking"] == "on"
    assert kw["reasoning_effort"] == "high"


def test_mode_max_delegate_plan_align_only_when_flagged(monkeypatch):
    captured = _capture_turn(monkeypatch)
    _run_main(monkeypatch, [
        "dispatch", "--task-id", "max_plan", "--message", "Update module",
        "--files", "a.py", "--mode", "max-delegate", "--cwd", ".",
    ])
    assert captured["kwargs"]["plan_align"] is False

    _run_main(monkeypatch, [
        "dispatch", "--task-id", "max_plan2", "--message", "Update module",
        "--files", "a.py", "--mode", "max-delegate", "--plan-align", "--cwd", ".",
    ])
    assert captured["kwargs"]["plan_align"] is True


# ---------------------------------------------------------------------------
# 2e. Mode `research`
# ---------------------------------------------------------------------------

def test_mode_research_web_lookup(monkeypatch):
    monkeypatch.setattr(aider_bridge, "run_scope", _boom)
    monkeypatch.setattr(aider_bridge, "run_turn", _boom)
    captured = _capture_search(monkeypatch)
    _run_main(monkeypatch, [
        "dispatch", "--task-id", "res_web", "--message", "What is PEP 695?",
        "--mode", "research", "--count", "7", "--need-content", "--json", "--cwd", ".",
    ])
    assert captured["query"] == "What is PEP 695?"
    assert captured["kwargs"] == {"count": 7, "need_content": True, "as_json": True}


@pytest.mark.parametrize("extra", [
    ["--files", "app.py"],
    ["--read-files", "util.py"],
    ["--auto-scope"],
], ids=["files", "read-files", "auto-scope"])
def test_mode_research_local_scope_is_read_only(monkeypatch, extra):
    seen = {}

    def fake_run_scope(message, cwd, map_tokens=1536, **kwargs):
        seen["map_tokens"] = map_tokens
        seen["model"] = kwargs.get("model")
        seen["thinking"] = kwargs.get("thinking")
        return {"editable_files": [], "confidence": "high"}

    monkeypatch.setattr(aider_bridge, "run_scope", fake_run_scope)
    monkeypatch.setattr(aider_bridge, "run_turn", _boom)
    monkeypatch.setattr(aider_bridge, "run_search", _boom)
    _run_main(monkeypatch, [
        "dispatch", "--task-id", "res_local", "--message", "Analyze code",
        "--mode", "research", "--cwd", ".",
    ] + extra)
    assert seen["map_tokens"] == 1536
    assert seen["model"] == "deepseek/deepseek-flash"
    assert seen["thinking"] == "off"


# ---------------------------------------------------------------------------
# 3. Explicit CLI overrides beat mode defaults
# ---------------------------------------------------------------------------

def test_mode_detailed_cli_overrides(monkeypatch):
    captured = _capture_turn(monkeypatch)
    _run_main(monkeypatch, [
        "dispatch", "--task-id", "det_ovr", "--message", "Implement helper",
        "--files", "app.py", "--mode", "detailed",
        "--thinking", "on", "--model", "deepseek/deepseek-reasoner",
        "--map-tokens", "256", "--plan-align", "--reasoning-effort", "high",
        "--architect", "--editor-model", "deepseek/deepseek-flash",
        "--test-cmd", "pytest -q", "--cwd", ".",
    ])
    kw = captured["kwargs"]
    assert kw["thinking"] == "on"
    assert kw["model"] == "deepseek/deepseek-reasoner"
    assert kw["map_tokens"] == 256
    assert kw["plan_align"] is True
    assert kw["reasoning_effort"] == "high"
    assert kw["architect"] is True
    assert kw["editor_model"] == "deepseek/deepseek-flash"
    assert kw["test_cmd"] == "pytest -q"


def test_mode_medium_cli_overrides(monkeypatch):
    captured = _capture_turn(monkeypatch)
    _run_main(monkeypatch, [
        "dispatch", "--task-id", "med_ovr", "--message", "Implement helper",
        "--files", "app.py", "--mode", "medium",
        "--thinking", "off", "--model", "deepseek/deepseek-reasoner",
        "--map-tokens", "1024", "--plan-align", "--cwd", ".",
    ])
    kw = captured["kwargs"]
    assert kw["thinking"] == "off"
    assert kw["model"] == "deepseek/deepseek-reasoner"
    assert kw["map_tokens"] == 1024
    assert kw["plan_align"] is True


def test_mode_max_delegate_cli_overrides(monkeypatch):
    captured = _capture_turn(monkeypatch)
    _run_main(monkeypatch, [
        "dispatch", "--task-id", "max_ovr", "--message", "Update module",
        "--files", "a.py", "--mode", "max-delegate",
        "--map-tokens", "0", "--plan-align", "--thinking", "off", "--cwd", ".",
    ])
    kw = captured["kwargs"]
    assert kw["map_tokens"] == 0
    assert kw["plan_align"] is True
    assert kw["thinking"] == "off"


# ---------------------------------------------------------------------------
# 4. --dry-run across every mode (no API / subprocess / scope calls)
# ---------------------------------------------------------------------------

DRY_RUN_CASES = [
    ("auto", ["--files", "app.py", "--message", "Do work"]),
    ("medium", ["--files", "app.py", "--message", "Do work"]),
    ("max-delegate", ["--files", "app.py", "--message", "Do work"]),
    ("detailed", ["--files", "app.py", "--message", "Do work"]),
    ("research", ["--message", "What is PEP 695?"]),
    ("research", ["--files", "app.py", "--message", "Analyze code"]),
]


@pytest.mark.parametrize(
    "mode_val,extra_args", DRY_RUN_CASES,
    ids=["auto", "medium", "max-delegate", "detailed", "research-web", "research-local"],
)
def test_dry_run_all_modes(monkeypatch, capsys, mode_val, extra_args):
    monkeypatch.setattr(aider_bridge, "run_turn", _boom)
    monkeypatch.setattr(aider_bridge, "run_search", _boom)
    monkeypatch.setattr(aider_bridge, "run_scope", _boom)
    monkeypatch.setattr(aider_bridge.subprocess, "run", _boom)
    argv = [
        "dispatch", "--task-id", "dry_run", "--mode", mode_val,
        "--dry-run", "--cwd", ".",
    ] + extra_args
    with pytest.raises(SystemExit) as exc:
        _run_main(monkeypatch, argv)
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert f"Mode: {mode_val}" in out
    assert "[STATUS] DRY_RUN" in out


# ---------------------------------------------------------------------------
# 5. Live-session hardening fixes
# ---------------------------------------------------------------------------

def test_cost_guard_trips_before_worktree_creation(monkeypatch, tmp_path):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    monkeypatch.setattr(aider_bridge, "create_task_worktree", _boom)
    monkeypatch.setattr(aider_bridge.subprocess, "run", _boom)
    (tmp_path / "big.py").write_text("x" * 4096)
    with pytest.raises(SystemExit) as exc:
        aider_bridge.run_turn(
            "guard_wt", "msg", ["big.py"], tmp_path,
            worktree=True, max_context_kb=1,
        )
    assert exc.value.code == 14
    assert not (tmp_path / ".worktrees").exists()


def test_run_turn_persists_context_settings(monkeypatch, tmp_path):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    _mock_aider_subprocess(monkeypatch, stdout="Applied edit to app.py\n")
    with pytest.raises(SystemExit) as exc:
        aider_bridge.run_turn(
            "persist_ctx", "msg", ["app.py"], tmp_path,
            mode="medium", max_context_kb=64, allow_large_context=True,
        )
    assert exc.value.code == 0
    state = _read_state(tmp_path, "persist_ctx")
    assert state["mode"] == "medium"
    assert state["max_context_kb"] == 64
    assert state["allow_large_context"] is True


def test_reply_session_forwards_persisted_context_settings(monkeypatch, tmp_path):
    _write_state(tmp_path, "rep_fwd", _awaiting_state(
        "rep_fwd", ["app.py"], max_context_kb=64, allow_large_context=True,
        mode="medium",
    ))
    captured = _capture_turn(monkeypatch)
    aider_bridge.reply_session("rep_fwd", "Use OAuth", tmp_path)
    kw = captured["kwargs"]
    assert kw["mode"] == "medium"
    assert kw["max_context_kb"] == 64
    assert kw["allow_large_context"] is True


def test_reply_cli_allow_large_context_override(monkeypatch, tmp_path):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    _mock_aider_subprocess(monkeypatch, stdout="Applied edit to big.py\n")
    (tmp_path / "big.py").write_text("x" * 4096)
    _write_state(tmp_path, "rep_big", _awaiting_state(
        "rep_big", ["big.py"], max_context_kb=1, allow_large_context=False,
    ))
    with pytest.raises(SystemExit) as exc:
        _run_main(monkeypatch, [
            "reply", "--task-id", "rep_big", "--answer", "Proceed",
            "--allow-large-context", "--cwd", str(tmp_path),
        ])
    assert exc.value.code == 0


def test_reply_without_allow_large_context_trips_cost_guard(monkeypatch, tmp_path):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    _mock_aider_subprocess(monkeypatch, stdout="Applied edit to big.py\n")
    (tmp_path / "big.py").write_text("x" * 4096)
    _write_state(tmp_path, "rep_big2", _awaiting_state(
        "rep_big2", ["big.py"], max_context_kb=1, allow_large_context=False,
    ))
    with pytest.raises(SystemExit) as exc:
        _run_main(monkeypatch, [
            "reply", "--task-id", "rep_big2", "--answer", "Proceed", "--cwd", str(tmp_path),
        ])
    assert exc.value.code == 14


def test_live_session_pause_and_reply_with_large_context(monkeypatch, tmp_path):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    (tmp_path / "app.py").write_text("x" * 70000)

    # Phase 1: escalating question pauses the session (exit 10)
    _mock_aider_subprocess(
        monkeypatch,
        stdout="QUESTION: [CATEGORY: SECURITY] [IMPACT: HIGH]\nWhich auth flow?\n",
    )
    with pytest.raises(SystemExit) as exc:
        aider_bridge.run_turn(
            "live_e2e", "Implement auth", ["app.py"], tmp_path,
            max_context_kb=64, allow_large_context=True,
        )
    assert exc.value.code == 10
    paused = _read_state(tmp_path, "live_e2e")
    assert paused["status"] == "AWAITING_DECISION"
    assert paused["allow_large_context"] is True
    assert paused["max_context_kb"] == 64

    # Phase 2: reply resumes with persisted allow_large_context (exit 0)
    _mock_aider_subprocess(monkeypatch, stdout="Applied edit to app.py\n")
    with pytest.raises(SystemExit) as exc:
        aider_bridge.reply_session("live_e2e", "Use OAuth 2.1", tmp_path)
    assert exc.value.code == 0
    assert _read_state(tmp_path, "live_e2e")["status"] == "COMPLETED"


# ---------------------------------------------------------------------------
# 6. Aider dotfile hardening (scope read-files + scope command history)
# ---------------------------------------------------------------------------

def test_discover_read_files_ignores_aider_dotfiles(tmp_path):
    (tmp_path / "lib.py").write_text(
        "def verify_token(token):\n    return token\n"
    )
    (tmp_path / ".aider.chat.history.md").write_text(
        "We discussed verify_token several times.\n"
    )
    read_files, _matching_tests = aider_bridge.discover_read_files(
        [], ["verify_token"], tmp_path
    )
    assert "lib.py" in read_files
    assert ".aider.chat.history.md" not in read_files


def test_discover_read_files_skips_repo_meta_noise(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "engine.py").write_text(
        "def process_pipeline():\n    return True\n"
    )
    meta_files = (
        "README.md", "AGENTS.md", "TASK_BOARD.md", "CHANGELOG.md",
        "mkdocs.yml", "action.yml",
    )
    for meta in meta_files:
        (tmp_path / meta).write_text("process_pipeline\n")

    read_files, _matching_tests = aider_bridge.discover_read_files(
        [], ["process_pipeline"], tmp_path
    )
    assert "src/engine.py" in read_files
    for meta in meta_files:
        assert meta not in read_files


def test_run_scope_passes_devnull_history_files(monkeypatch, tmp_path):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    calls = _mock_aider_subprocess(monkeypatch, stdout="")
    result = aider_bridge.run_scope("Do work", tmp_path, map_tokens=1024)
    assert isinstance(result, dict)
    assert calls, "expected a uvx aider invocation"
    cmd = calls[0]
    assert "--chat-history-file" in cmd
    assert cmd[cmd.index("--chat-history-file") + 1] == os.devnull
    assert "--input-history-file" in cmd
    assert cmd[cmd.index("--input-history-file") + 1] == os.devnull


# ---------------------------------------------------------------------------
# 7. Gateway improvements: read-file pruning, no-questions, pre-flight guards
# ---------------------------------------------------------------------------

def test_discover_read_files_prunes_tests_meta_dotfiles_and_caps(tmp_path):
    (tmp_path / "src").mkdir()
    for i in range(6):
        (tmp_path / "src" / f"mod{i}.py").write_text(
            "def verify_token():\n    return True\n"
        )
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_x.py").write_text("def verify_token():\n    pass\n")
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "tests").mkdir()
    (tmp_path / "pkg" / "tests" / "helper.py").write_text(
        "def verify_token():\n    pass\n"
    )
    for meta in (
        ".pre-commit-hooks.yaml", "pyproject.toml", "setup.cfg",
        "setup.py", "tox.ini",
    ):
        (tmp_path / meta).write_text("verify_token\n")
    (tmp_path / ".hidden.py").write_text("def verify_token():\n    pass\n")

    read_files, _matching = aider_bridge.discover_read_files(
        [], ["verify_token"], tmp_path
    )

    assert len(read_files) == 4
    for rf in read_files:
        assert "tests" not in Path(rf).parts
        assert not Path(rf).name.startswith(".")
        assert Path(rf).name not in {
            ".pre-commit-hooks.yaml", "pyproject.toml", "setup.cfg",
            "setup.py", "tox.ini",
        }
    assert all(rf.startswith("src/") for rf in read_files)


def test_dispatch_no_questions_flag_forwards_true(monkeypatch):
    captured = {}

    def fake_run_turn(task_id, message, files, cwd, **kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(aider_bridge, "run_turn", fake_run_turn)
    _run_main(monkeypatch, [
        "dispatch", "--task-id", "nq_forward", "--message", "Fix bug",
        "--files", "app.py", "--mode", "auto", "--no-questions", "--cwd", ".",
    ])
    assert captured["no_questions"] is True


def test_dispatch_allow_questions_overrides_default(monkeypatch):
    captured = {}

    def fake_run_turn(task_id, message, files, cwd, **kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(aider_bridge, "run_turn", fake_run_turn)
    _run_main(monkeypatch, [
        "dispatch", "--task-id", "nq_allow", "--message", "Implement",
        "--files", "app.py", "--mode", "medium", "--test-cmd", "pytest -q",
        "--allow-questions", "--cwd", ".",
    ])
    assert captured["no_questions"] is False


@pytest.mark.parametrize("mode_val", ["medium", "detailed"])
def test_dispatch_default_no_questions_true_with_test_cmd(monkeypatch, mode_val):
    captured = {}

    def fake_run_turn(task_id, message, files, cwd, **kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(aider_bridge, "run_turn", fake_run_turn)
    _run_main(monkeypatch, [
        "dispatch", "--task-id", "nq_default", "--message", "Implement",
        "--files", "app.py", "--mode", mode_val, "--test-cmd", "pytest -q",
        "--cwd", ".",
    ])
    assert captured["no_questions"] is True


@pytest.mark.parametrize("mode_val", ["medium", "detailed"])
def test_dispatch_no_test_cmd_keeps_no_questions_false(monkeypatch, mode_val):
    captured = {}

    def fake_run_turn(task_id, message, files, cwd, **kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(aider_bridge, "run_turn", fake_run_turn)
    _run_main(monkeypatch, [
        "dispatch", "--task-id", "nq_notest", "--message", "Implement",
        "--files", "app.py", "--mode", mode_val, "--cwd", ".",
    ])
    assert captured["no_questions"] is False


def test_run_turn_no_questions_injects_non_interactive_directive(monkeypatch, tmp_path):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    (tmp_path / "app.py").write_text("x = 1\n")
    captured = {}

    def mock_run(cmd, cwd=None, capture_output=True, text=True, env=None):
        if cmd and cmd[0] == "uvx":
            captured["cmd"] = list(cmd)
        return SimpleNamespace(returncode=0, stdout="Applied edit to app.py\n", stderr="")

    monkeypatch.setattr(aider_bridge.subprocess, "run", mock_run)
    monkeypatch.setattr(aider_bridge, "fetch_account_balance", lambda *a, **k: None)

    with pytest.raises(SystemExit) as exc:
        aider_bridge.run_turn(
            "nq_turn", "Implement feature", ["app.py"], tmp_path,
            test_cmd="pytest -q", no_questions=True,
        )
    assert exc.value.code == 0
    cmd = captured["cmd"]
    msg = cmd[cmd.index("--message") + 1]
    assert "NON-INTERACTIVE MODE" in msg
    assert "Immediately output 'QUESTION:" not in msg
    assert "verify against `pytest -q`" in msg
    assert _read_state(tmp_path, "nq_turn")["no_questions"] is True


def test_run_turn_no_questions_restore_preserves_prefix_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    (tmp_path / "app.py").write_text("x = 1\n")
    sd = tmp_path / ".aider-sessions" / "nq_restore"
    sd.mkdir(parents=True)
    (sd / "chat_history.md").write_text("prior turn\n")
    captured = {}

    def mock_run(cmd, cwd=None, capture_output=True, text=True, env=None):
        if cmd and cmd[0] == "uvx":
            captured["cmd"] = list(cmd)
        return SimpleNamespace(returncode=0, stdout="Applied edit to app.py\n", stderr="")

    monkeypatch.setattr(aider_bridge.subprocess, "run", mock_run)
    monkeypatch.setattr(aider_bridge, "fetch_account_balance", lambda *a, **k: None)

    with pytest.raises(SystemExit) as exc:
        aider_bridge.run_turn(
            "nq_restore", "RESUME ONLY", ["app.py"], tmp_path,
            test_cmd="pytest -q", no_questions=True, restore=True,
        )
    assert exc.value.code == 0
    cmd = captured["cmd"]
    assert cmd[cmd.index("--message") + 1] == "RESUME ONLY"
    assert "--restore-chat-history" in cmd


def test_preflight_missing_cwd_exits_14_before_worktree(monkeypatch, tmp_path, capsys):
    missing = tmp_path / "no_such_dir"
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setattr(aider_bridge, "create_task_worktree", _boom)

    def boom_subproc(*a, **k):
        raise AssertionError("subprocess.run must not be called")

    monkeypatch.setattr(aider_bridge.subprocess, "run", boom_subproc)

    with pytest.raises(SystemExit) as exc:
        aider_bridge.run_turn("miss_cwd", "msg", [], missing)
    assert exc.value.code == 14
    out, err = capsys.readouterr()
    assert "[STATUS] PREFLIGHT_FAILED" in out
    assert "Invalid --cwd" in err
    assert str(missing) in err


def test_preflight_non_git_cwd_with_worktree_exits_14(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    monkeypatch.setattr(aider_bridge, "create_task_worktree", _boom)

    def mock_run(cmd, cwd=None, capture_output=True, text=True, env=None):
        return SimpleNamespace(returncode=128, stdout="", stderr="not a git repo")

    monkeypatch.setattr(aider_bridge.subprocess, "run", mock_run)

    with pytest.raises(SystemExit) as exc:
        aider_bridge.run_turn("nongit_wt", "msg", [], tmp_path, worktree=True)
    assert exc.value.code == 14
    assert not (tmp_path / ".worktrees").exists()
    err = capsys.readouterr().err
    assert "--worktree requires" in err
    assert str(tmp_path) in err


def test_preflight_missing_read_file_with_worktree_exits_14(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    aider_bridge.subprocess.run(
        ["git", "init", "-b", "main"], cwd=tmp_path, check=True, capture_output=True
    )
    (tmp_path / "app.py").write_text("x = 1\n")

    with pytest.raises(SystemExit) as exc:
        aider_bridge.run_turn(
            "missing_read_wt", "msg", ["app.py"], tmp_path,
            read_files=["contracts.py"], worktree=True,
        )
    assert exc.value.code == 14
    assert not (tmp_path / ".worktrees").exists()
    branches = aider_bridge.subprocess.run(
        ["git", "branch", "--list", "task/missing_read_wt"],
        cwd=tmp_path, capture_output=True, text=True,
    )
    assert branches.stdout.strip() == ""
    err = capsys.readouterr().err
    assert "contracts.py" in err
    assert str(tmp_path) in err


def test_preflight_nonexistent_target_file_warns_and_proceeds(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    captured = {}

    def mock_run(cmd, cwd=None, capture_output=True, text=True, env=None):
        if cmd and cmd[0] == "uvx":
            captured["cmd"] = list(cmd)
        return SimpleNamespace(returncode=0, stdout="Applied edit to new_mod.py\n", stderr="")

    monkeypatch.setattr(aider_bridge.subprocess, "run", mock_run)
    monkeypatch.setattr(aider_bridge, "fetch_account_balance", lambda *a, **k: None)

    with pytest.raises(SystemExit) as exc:
        aider_bridge.run_turn("new_file", "Create module", ["new_mod.py"], tmp_path)
    assert exc.value.code == 0
    assert "cmd" in captured
    err = capsys.readouterr().err
    assert "[WARN] Target file 'new_mod.py' does not exist" in err
