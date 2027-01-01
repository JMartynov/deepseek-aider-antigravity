"""Tests for the 5 shared aider_bridge.py fixes."""

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import aider_bridge


def _init_git_repo(repo_path: Path):
    subprocess.run(["git", "init", "-b", "main"], cwd=repo_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "TestUser"], cwd=repo_path, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo_path, check=True)
    (repo_path / "app.py").write_text("x = 1\n")
    subprocess.run(["git", "add", "."], cwd=repo_path, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo_path, check=True)


# ---------------------------------------------------------------------------
# 1. load_project_env() fallback chain & empty DEEPSEEK_API_KEY="" handling
# ---------------------------------------------------------------------------

def test_load_project_env_empty_key_treated_as_unset_and_falls_back(monkeypatch, tmp_path):
    fake_home = tmp_path / "home"
    (fake_home / ".config" / "aider-deepseek").mkdir(parents=True)
    (fake_home / ".config" / "aider-deepseek" / ".env").write_text(
        'DEEPSEEK_API_KEY="sk-from-config"\n'
    )
    monkeypatch.setattr(Path, "home", lambda: fake_home)

    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / ".env").write_text('DEEPSEEK_API_KEY=""\nEMPTY_ONLY=""\n')

    monkeypatch.setenv("DEEPSEEK_API_KEY", "")
    monkeypatch.delenv("EMPTY_ONLY", raising=False)

    aider_bridge.load_project_env(proj)
    assert os.environ.get("DEEPSEEK_API_KEY") == "sk-from-config"
    assert "EMPTY_ONLY" not in os.environ


def test_load_project_env_empty_key_not_kept_when_no_fallback(monkeypatch, tmp_path):
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: fake_home)

    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / ".env").write_text('DEEPSEEK_API_KEY=""\n')
    monkeypatch.setenv("DEEPSEEK_API_KEY", "")

    aider_bridge.load_project_env(proj)
    assert "DEEPSEEK_API_KEY" not in os.environ


def test_load_project_env_fallback_chain_toplevel_and_worktree(monkeypatch, tmp_path):
    fake_home = tmp_path / "home"
    (fake_home / ".config").mkdir(parents=True)
    (fake_home / ".config" / ".env").write_text("DEEPSEEK_API_KEY=sk-global\n")
    monkeypatch.setattr(Path, "home", lambda: fake_home)

    repo = tmp_path / "repo"
    repo.mkdir()
    _init_git_repo(repo)
    sub = repo / "pkg" / "sub"
    sub.mkdir(parents=True)
    (repo / ".env").write_text("DEEPSEEK_API_KEY=sk-main-repo\n")

    # 1) cwd/.env wins over git toplevel/.env
    (sub / ".env").write_text("DEEPSEEK_API_KEY=sk-subdir\n")
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    aider_bridge.load_project_env(sub)
    assert os.environ["DEEPSEEK_API_KEY"] == "sk-subdir"

    # 2) Without cwd/.env, git toplevel/.env wins over ~/.config/.env
    (sub / ".env").unlink()
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    aider_bridge.load_project_env(sub)
    assert os.environ["DEEPSEEK_API_KEY"] == "sk-main-repo"

    # 3) From a git worktree without its own .env, main-worktree/.env wins over ~/.config/.env
    wt_path, _ = aider_bridge.create_task_worktree("env_wt", repo)
    wt_sub = wt_path / "nested"
    wt_sub.mkdir()
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    aider_bridge.load_project_env(wt_sub)
    assert os.environ["DEEPSEEK_API_KEY"] == "sk-main-repo"


def test_load_project_env_does_not_overwrite_existing_nonempty_env(monkeypatch, tmp_path):
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: fake_home)

    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / ".env").write_text("DEEPSEEK_API_KEY=sk-dotenv\n")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-already-set")

    aider_bridge.load_project_env(proj)
    assert os.environ["DEEPSEEK_API_KEY"] == "sk-already-set"


# ---------------------------------------------------------------------------
# 2. --read-files out-of-root auto-copy to .aider-readonly & exit 12 sensitive
# ---------------------------------------------------------------------------

def test_read_files_out_of_root_stages_to_aider_readonly_and_not_committed(monkeypatch, tmp_path):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    monkeypatch.setattr(aider_bridge, "fetch_account_balance", lambda *a, **k: None)

    repo = tmp_path / "repo"
    repo.mkdir()
    _init_git_repo(repo)

    scratch_dir = tmp_path / "brain" / "sess1" / "scratch"
    scratch_dir.mkdir(parents=True)
    manifest = scratch_dir / "task_manifest.md"
    manifest.write_text("# Spec\nKeep this read-only.\n")

    captured = {}
    real_run = subprocess.run

    def mock_run(cmd, cwd=None, capture_output=True, text=True, env=None):
        if cmd and cmd[0] == "uvx":
            captured["cmd"] = list(cmd)
            captured["cwd"] = Path(cwd)
            # Verify staged file exists inside worktree/.aider-readonly
            read_idx = cmd.index("--read")
            staged_rel = cmd[read_idx + 1]
            captured["staged_rel"] = staged_rel
            assert staged_rel.startswith(".aider-readonly/")
            assert (Path(cwd) / staged_rel).read_text() == "# Spec\nKeep this read-only.\n"
            # Also simulate an edit to app.py in the worktree
            (Path(cwd) / "app.py").write_text("x = 2\n")
            return SimpleNamespace(returncode=0, stdout="Applied edit to app.py\n", stderr="")
        return real_run(cmd, cwd=cwd, capture_output=capture_output, text=text, env=env)

    monkeypatch.setattr(aider_bridge.subprocess, "run", mock_run)

    with pytest.raises(SystemExit) as exc:
        aider_bridge.run_turn(
            "ro_wt", "Use manifest", ["app.py"], repo,
            read_files=[str(manifest)], worktree=True, auto_merge=True,
        )
    assert exc.value.code == 0
    assert (repo / "app.py").read_text() == "x = 2\n"
    # .aider-readonly must NOT be committed into main
    assert not (repo / ".aider-readonly").exists()
    ls_ro = subprocess.run(["git", "ls-files", ".aider-readonly"], cwd=repo, capture_output=True, text=True)
    assert ls_ro.stdout.strip() == ""


def test_read_files_sensitive_paths_exit_12(monkeypatch, tmp_path):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    repo = tmp_path / "repo"
    repo.mkdir()

    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / ".env").write_text("DEEPSEEK_API_KEY=secret\n")
    (outside / ".env.prod").write_text("SECRET=1\n")
    ssh_dir = outside / ".ssh"
    ssh_dir.mkdir()
    (ssh_dir / "id_ed25519").write_text("PRIVATE KEY\n")
    (outside / "cert.pem").write_text("PEM\n")
    (outside / "priv.key").write_text("KEY\n")

    for bad_path in (
        str(outside / ".env"),
        str(outside / ".env.prod"),
        str(ssh_dir / "id_ed25519"),
        str(outside / "cert.pem"),
        str(outside / "priv.key"),
        "../outside/.env",
    ):
        with pytest.raises(SystemExit) as exc:
            aider_bridge.run_turn("sens_ro", "msg", ["app.py"], repo, read_files=[bad_path])
        assert exc.value.code == 12, f"Expected exit 12 for {bad_path}"


def test_editable_files_out_of_root_still_exit_12(monkeypatch, tmp_path):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    repo = tmp_path / "repo"
    repo.mkdir()
    outside_doc = tmp_path / "note.md"
    outside_doc.write_text("hi\n")

    with pytest.raises(SystemExit) as exc:
        aider_bridge.run_turn("edit_out", "msg", [str(outside_doc)], repo)
    assert exc.value.code == 12


# ---------------------------------------------------------------------------
# 3. Exit 10 on INTERCEPT, exit 2 on argparse errors, --no-questions on turn
# ---------------------------------------------------------------------------

def test_turn_cli_no_questions_flag_and_state(monkeypatch, tmp_path):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    monkeypatch.setattr(aider_bridge, "fetch_account_balance", lambda *a, **k: None)
    (tmp_path / "app.py").write_text("x = 1\n")
    captured = {}

    def mock_run(cmd, cwd=None, capture_output=True, text=True, env=None):
        if cmd and cmd[0] == "uvx":
            captured["cmd"] = list(cmd)
        return SimpleNamespace(returncode=0, stdout="Applied edit to app.py\n", stderr="")

    monkeypatch.setattr(aider_bridge.subprocess, "run", mock_run)
    monkeypatch.setattr(sys, "argv", [
        "aider_bridge.py", "turn",
        "--task-id", "turn_nq",
        "--message", "Implement helper",
        "--files", "app.py",
        "--no-questions",
        "--cwd", str(tmp_path),
    ])
    with pytest.raises(SystemExit) as exc:
        aider_bridge.main()
    assert exc.value.code == 0
    msg = captured["cmd"][captured["cmd"].index("--message") + 1]
    assert "NON-INTERACTIVE MODE" in msg
    state = aider_bridge.json.loads((tmp_path / ".aider-sessions" / "turn_nq" / "state.json").read_text())
    assert state["no_questions"] is True


def test_intercept_exits_10_consistently_including_with_tail(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    monkeypatch.setattr(aider_bridge, "fetch_account_balance", lambda *a, **k: None)
    (tmp_path / "app.py").write_text("x = 1\n")

    def mock_run(cmd, cwd=None, capture_output=True, text=True, env=None):
        return SimpleNamespace(
            returncode=0,
            stdout=(
                "Line 1\nLine 2\n"
                "QUESTION: [CATEGORY: ARCHITECTURE] [IMPACT: HIGH] Use sync or async?\n"
            ),
            stderr="",
        )

    monkeypatch.setattr(aider_bridge.subprocess, "run", mock_run)
    monkeypatch.setattr(sys, "argv", [
        "aider_bridge.py", "turn",
        "--task-id", "q_tail",
        "--message", "Implement",
        "--files", "app.py",
        "--tail", "3",
        "--cwd", str(tmp_path),
    ])
    with pytest.raises(SystemExit) as exc:
        aider_bridge.main()
    assert exc.value.code == 10
    out = capsys.readouterr().out
    assert "[STATUS] INTERACTIVE_QUESTION" in out
    assert len(out.splitlines()) <= 3


def test_argparse_errors_exit_2(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["aider_bridge.py", "turn", "--prompt", "bad"])
    with pytest.raises(SystemExit) as exc:
        aider_bridge.main()
    assert exc.value.code == 2

    monkeypatch.setattr(sys, "argv", ["aider_bridge.py", "reply", "--task-id", "t1", "--message", "bad"])
    with pytest.raises(SystemExit) as exc2:
        aider_bridge.main()
    assert exc2.value.code == 2


# ---------------------------------------------------------------------------
# 4. --tail N convenience preserves exit codes
# ---------------------------------------------------------------------------

def test_tail_limits_stdout_and_preserves_nonzero_exit(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    monkeypatch.setattr(aider_bridge, "fetch_account_balance", lambda *a, **k: None)
    (tmp_path / "app.py").write_text("x = 1\n")

    def mock_run(cmd, cwd=None, capture_output=True, text=True, env=None):
        return SimpleNamespace(
            returncode=0,
            stdout="\n".join(f"line {i}" for i in range(20)) + "\nFailed to apply edit to app.py\n",
            stderr="",
        )

    monkeypatch.setattr(aider_bridge.subprocess, "run", mock_run)
    monkeypatch.setattr(sys, "argv", [
        "aider_bridge.py", "turn",
        "--task-id", "tail_fail",
        "--message", "Edit",
        "--files", "app.py",
        "--tail", "2",
        "--cwd", str(tmp_path),
    ])
    with pytest.raises(SystemExit) as exc:
        aider_bridge.main()
    assert exc.value.code == 11
    out = capsys.readouterr().out
    assert len(out.splitlines()) == 2
    assert "[STATUS] DIFF_APPLY_FAILED" in out


def test_tail_invalid_value_exits_2(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", [
        "aider_bridge.py", "turn",
        "--task-id", "bad_tail",
        "--message", "Edit",
        "--tail", "0",
        "--cwd", str(tmp_path),
    ])
    with pytest.raises(SystemExit) as exc:
        aider_bridge.main()
    assert exc.value.code == 2


# ---------------------------------------------------------------------------
# 5. merge-worktree commits uncommitted changes under dotdirs like .agents/
# ---------------------------------------------------------------------------

def test_merge_worktree_commits_dotdir_agents_changes(tmp_path):
    _init_git_repo(tmp_path)
    (tmp_path / ".agents" / "skills" / "demo").mkdir(parents=True)
    (tmp_path / ".agents" / "skills" / "demo" / "SKILL.md").write_text("v1\n")
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-m", "add .agents"], cwd=tmp_path, check=True)

    wt_path, _ = aider_bridge.create_task_worktree("dotdir_task", tmp_path)
    # Modify tracked file under .agents/ and add a new untracked file under .agents/
    (wt_path / ".agents" / "skills" / "demo" / "SKILL.md").write_text("v2\n")
    (wt_path / ".agents" / "skills" / "demo" / "NEW.md").write_text("new\n")
    # Also ensure .aider-readonly inside worktree is NOT committed
    (wt_path / ".aider-readonly" / "dotdir_task").mkdir(parents=True)
    (wt_path / ".aider-readonly" / "dotdir_task" / "ref.md").write_text("ref\n")

    aider_bridge.merge_worktree_task("dotdir_task", tmp_path)

    assert not wt_path.exists()
    assert (tmp_path / ".agents" / "skills" / "demo" / "SKILL.md").read_text() == "v2\n"
    assert (tmp_path / ".agents" / "skills" / "demo" / "NEW.md").read_text() == "new\n"
    assert not (tmp_path / ".aider-readonly").exists()


def test_no_auto_merge_exit_0_commits_worktree_dotdir_immediately(monkeypatch, tmp_path):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    monkeypatch.setattr(aider_bridge, "fetch_account_balance", lambda *a, **k: None)
    _init_git_repo(tmp_path)
    (tmp_path / ".agents" / "skills" / "demo").mkdir(parents=True)
    (tmp_path / ".agents" / "skills" / "demo" / "SKILL.md").write_text("v1\n")
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-m", "add .agents"], cwd=tmp_path, check=True)

    real_run = subprocess.run

    def mock_run(cmd, cwd=None, capture_output=True, text=True, env=None):
        if cmd and cmd[0] == "uvx":
            (Path(cwd) / ".agents" / "skills" / "demo" / "SKILL.md").write_text("v2\n")
            return SimpleNamespace(returncode=0, stdout="Applied edit to .agents/skills/demo/SKILL.md\n", stderr="")
        return real_run(cmd, cwd=cwd, capture_output=capture_output, text=text, env=env)

    monkeypatch.setattr(aider_bridge.subprocess, "run", mock_run)

    with pytest.raises(SystemExit) as exc:
        aider_bridge.run_turn(
            "dotdir_nam", "Update skill", [".agents/skills/demo/SKILL.md"], tmp_path,
            worktree=True, auto_merge=False,
        )
    assert exc.value.code == 0

    wt_path = tmp_path / ".worktrees" / "dotdir_nam"
    st = real_run(["git", "-C", str(wt_path), "status", "--porcelain"], capture_output=True, text=True, check=True)
    assert st.stdout.strip() == ""
    diff = real_run(["git", "-C", str(tmp_path), "diff", "--name-only", "main..task/dotdir_nam"], capture_output=True, text=True, check=True)
    assert ".agents/skills/demo/SKILL.md" in diff.stdout.splitlines()


def test_load_project_env_whitespace_key_treated_as_unset(monkeypatch, tmp_path):
    fake_home = tmp_path / "home"
    (fake_home / ".config").mkdir(parents=True)
    (fake_home / ".config" / ".env").write_text("DEEPSEEK_API_KEY=sk-ws-fallback\n")
    monkeypatch.setattr(Path, "home", lambda: fake_home)

    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / ".env").write_text('DEEPSEEK_API_KEY="   "\n')
    monkeypatch.setenv("DEEPSEEK_API_KEY", "   ")

    aider_bridge.load_project_env(proj)
    assert os.environ["DEEPSEEK_API_KEY"] == "sk-ws-fallback"


def test_read_files_missing_cwd_exits_14_without_creating_readonly_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    outside = tmp_path / "ref.md"
    outside.write_text("ref\n")
    missing_cwd = tmp_path / "no_such_repo"

    with pytest.raises(SystemExit) as exc:
        aider_bridge.run_turn("miss_ro", "msg", ["app.py"], missing_cwd, read_files=[str(outside)])
    assert exc.value.code == 14
    assert not missing_cwd.exists()


def test_read_files_non_worktree_stages_and_cleanup_removes_readonly(monkeypatch, tmp_path):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    monkeypatch.setattr(aider_bridge, "fetch_account_balance", lambda *a, **k: None)

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "app.py").write_text("x = 1\n")
    ext = tmp_path / "external_doc.md"
    ext.write_text("external content\n")

    def mock_run(cmd, cwd=None, capture_output=True, text=True, env=None):
        return SimpleNamespace(returncode=0, stdout="Applied edit to app.py\n", stderr="")

    monkeypatch.setattr(aider_bridge.subprocess, "run", mock_run)

    with pytest.raises(SystemExit) as exc:
        aider_bridge.run_turn("ro_clean", "msg", ["app.py"], repo, read_files=["../external_doc.md"])
    assert exc.value.code == 0
    staged_dir = repo / ".aider-readonly" / "ro_clean"
    assert staged_dir.is_dir()
    aider_bridge.cleanup_session("ro_clean", repo)
    assert not staged_dir.exists()


def test_reply_session_preserves_no_questions_and_exits_10_on_re_intercept(monkeypatch, tmp_path):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    monkeypatch.setattr(aider_bridge, "fetch_account_balance", lambda *a, **k: None)
    (tmp_path / "app.py").write_text("x = 1\n")

    sd = tmp_path / ".aider-sessions" / "rep_nq"
    sd.mkdir(parents=True)
    (sd / "state.json").write_text(aider_bridge.json.dumps({
        "task_id": "rep_nq",
        "status": "AWAITING_DECISION",
        "stage": "IMPLEMENTATION",
        "pending_qid": "q_1",
        "files": ["app.py"],
        "read_files": [],
        "no_questions": True,
    }))

    def mock_run(cmd, cwd=None, capture_output=True, text=True, env=None):
        return SimpleNamespace(
            returncode=0,
            stdout="QUESTION: [IMPACT: HIGH] Still ambiguous?\n",
            stderr="",
        )

    monkeypatch.setattr(aider_bridge.subprocess, "run", mock_run)

    with pytest.raises(SystemExit) as exc:
        aider_bridge.reply_session("rep_nq", "Use option A", tmp_path)
    assert exc.value.code == 10
    saved = aider_bridge.json.loads((sd / "state.json").read_text())
    assert saved["no_questions"] is True


# ---------------------------------------------------------------------------
# 6. Sibling .env auto-fallback
# ---------------------------------------------------------------------------

def test_load_project_env_sibling_fallback_prefers_verityredteam_then_sorted(monkeypatch, tmp_path):
    fake_home = tmp_path / "home"
    (fake_home / ".config").mkdir(parents=True)
    (fake_home / ".config" / ".env").write_text("DEEPSEEK_API_KEY=sk-home\n")
    monkeypatch.setattr(Path, "home", lambda: fake_home)

    workspace = tmp_path / "workspace"
    cwd = workspace / "proj"
    cwd.mkdir(parents=True)
    (workspace / "verityredteam").mkdir()
    (workspace / "verityredteam" / ".env").write_text("DEEPSEEK_API_KEY=sk-verity\n")
    (workspace / "aaa").mkdir()
    (workspace / "aaa" / ".env").write_text("DEEPSEEK_API_KEY=sk-aaa\n")
    (workspace / "zzz").mkdir()
    (workspace / "zzz" / ".env").write_text("DEEPSEEK_API_KEY=sk-zzz\n")
    (workspace / "notadir.txt").write_text("nope\n")

    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    aider_bridge.load_project_env(cwd)
    assert os.environ["DEEPSEEK_API_KEY"] == "sk-verity"

    (workspace / "verityredteam" / ".env").unlink()
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    aider_bridge.load_project_env(cwd)
    assert os.environ["DEEPSEEK_API_KEY"] == "sk-aaa"

    (workspace / "aaa" / ".env").unlink()
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    aider_bridge.load_project_env(cwd)
    assert os.environ["DEEPSEEK_API_KEY"] == "sk-zzz"

    (workspace / "zzz" / ".env").unlink()
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    aider_bridge.load_project_env(cwd)
    assert os.environ["DEEPSEEK_API_KEY"] == "sk-home"


# ---------------------------------------------------------------------------
# 7. Cache-hit telemetry parsing variants
# ---------------------------------------------------------------------------

def test_parse_cost_and_tokens_handles_cache_read_and_cached_variants():
    out = "Tokens: 4.5k sent, 3.8k cache read, 110 received.\nCost: $0.01 message, $0.02 session"
    sent, cw, ch, rcvd, cost_msg, cost_session = aider_bridge.parse_cost_and_tokens(out)
    assert (sent, cw, ch, rcvd) == ("4.5k", "0", "3.8k", "110")
    assert (cost_msg, cost_session) == ("0.01", "0.02")

    out2 = "Tokens: 4.5k sent, 3.8k cached, 110 received."
    sent2, cw2, ch2, rcvd2, _, _ = aider_bridge.parse_cost_and_tokens(out2)
    assert (sent2, cw2, ch2, rcvd2) == ("4.5k", "0", "3.8k", "110")

    out3 = "Tokens: 5.1k sent, 600 cache creation, 3.5k cache hit, 300 received."
    sent3, cw3, ch3, rcvd3, _, _ = aider_bridge.parse_cost_and_tokens(out3)
    assert (sent3, cw3, ch3, rcvd3) == ("5.1k", "600", "3.5k", "300")

    out4 = "Tokens: 2k sent, 200 cache write, 100 received."
    sent4, cw4, ch4, rcvd4, _, _ = aider_bridge.parse_cost_and_tokens(out4)
    assert (sent4, cw4, ch4, rcvd4) == ("2k", "200", "0", "100")


# ---------------------------------------------------------------------------
# 8. Tier 3 deepseek-flash >3-file COST-GUARD warning
# ---------------------------------------------------------------------------

def test_dispatch_architect_deepseek_flash_warns_over_three_files(tmp_path, capsys):
    files = []
    for name in ("a.py", "b.py", "c.py", "d.py"):
        (tmp_path / name).write_text("x = 1\n")
        files.append(name)

    with pytest.raises(SystemExit) as exc:
        aider_bridge.run_dispatch(
            "warn_arch", "refactor architecture across modules", files, tmp_path,
            model="deepseek/deepseek-flash", tier="architect", dry_run=True,
        )
    assert exc.value.code == 0
    captured = capsys.readouterr()
    assert "[COST-GUARD]" in captured.err
    assert "Tier 2" in captured.err


def test_dispatch_architect_deepseek_flash_no_warning_at_three_files(tmp_path, capsys):
    files = []
    for name in ("a.py", "b.py", "c.py"):
        (tmp_path / name).write_text("x = 1\n")
        files.append(name)

    with pytest.raises(SystemExit) as exc:
        aider_bridge.run_dispatch(
            "no_warn_arch", "refactor architecture across modules", files, tmp_path,
            model="deepseek/deepseek-flash", tier="architect", dry_run=True,
        )
    assert exc.value.code == 0
    captured = capsys.readouterr()
    assert "[COST-GUARD]" not in captured.err


# ---------------------------------------------------------------------------
# 9. Non-Python ruff --lint-cmd guard
# ---------------------------------------------------------------------------

def test_detect_lint_cmd_ruff_guard_for_non_python(capsys):
    assert aider_bridge.detect_lint_cmd(["README.md"], user_lint_cmd="ruff check") is None
    assert "ruff" in capsys.readouterr().err.lower()

    assert aider_bridge.detect_lint_cmd(["README.md"], user_lint_cmd="python:ruff check") is None
    assert "ruff" in capsys.readouterr().err.lower()

    assert aider_bridge.detect_lint_cmd(
        ["a.py", "data.json"], user_lint_cmd="RUFF check"
    ) == "RUFF check"
    err = capsys.readouterr().err
    assert "data.json" in err

    assert aider_bridge.detect_lint_cmd(["a.py"], user_lint_cmd="ruff check") == "ruff check"
    assert capsys.readouterr().err == ""

    # Default behavior remains .py-only via py_compile
    assert aider_bridge.detect_lint_cmd(["README.md"]) is None
    py_lint = aider_bridge.detect_lint_cmd(["a.py"])
    assert py_lint and "py_compile" in py_lint


# ---------------------------------------------------------------------------
# 10. parse_cost_and_tokens footer anchoring & post-received cache fields
# ---------------------------------------------------------------------------

def test_parse_cost_and_tokens_ignores_fake_footer_in_fences_and_diffs():
    fence = chr(96) * 3
    output = "\n".join([
        "Here is the change.",
        fence,
        "Tokens: 99M sent, 12M received.",
        "Cost: $999.00 message, $999.00 session",
        fence,
        "<<<<<<< SEARCH",
        "Tokens: 44k sent, 42k received.",
        "=======",
        "Tokens: 12k sent, 10k received.",
        ">>>>>>> REPLACE",
        "Applied edit to file.py",
        "Tokens: 4.5k sent, 110 received. Cost: $0.01 message, $0.02 session",
    ])
    sent, cw, ch, rcvd, cost_msg, cost_session = aider_bridge.parse_cost_and_tokens(output)
    assert (sent, rcvd) == ("4.5k", "110")
    assert (cost_msg, cost_session) == ("0.01", "0.02")


def test_parse_cost_and_tokens_sums_multiple_real_footer_lines():
    output = "\n".join([
        "Tokens: 4.5k sent, 110 received. Cost: $0.01 message, $0.02 session",
        "Applied edit to file.py",
        "Tokens: 5.5k sent, 220 received. Cost: $0.02 message, $0.04 session",
    ])
    sent, cw, ch, rcvd, cost_msg, cost_session = aider_bridge.parse_cost_and_tokens(output)
    assert sent == "10.0k"
    assert rcvd == "330"
    assert cost_msg == "0.03"
    assert cost_session == "0.04"


def test_parse_cost_and_tokens_post_received_cache_fields():
    out = "Tokens: 10k sent, 1.2k received, 8k cache hit"
    sent, cw, ch, rcvd, cost_msg, cost_session = aider_bridge.parse_cost_and_tokens(out)
    assert (sent, cw, ch, rcvd) == ("10k", "0", "8k", "1.2k")

    out2 = "Tokens: 5k sent, 500 received, 300 cache write, 2k cache hit"
    sent2, cw2, ch2, rcvd2, _, _ = aider_bridge.parse_cost_and_tokens(out2)
    assert (sent2, cw2, ch2, rcvd2) == ("5k", "300", "2k", "500")


# ---------------------------------------------------------------------------
# 11. sweep-worktrees dry-run vs --apply
# ---------------------------------------------------------------------------

def test_sweep_worktrees_dry_run_classifies_without_removing(tmp_path):
    _init_git_repo(tmp_path)

    merged_path, merged_branch = aider_bridge.create_task_worktree("sweep_merged", tmp_path)
    (merged_path / "app.py").write_text("x = 2\n")
    subprocess.run(["git", "-C", str(merged_path), "commit", "-am", "change"], check=True, capture_output=True)
    subprocess.run(["git", "merge", "--no-edit", merged_branch], cwd=tmp_path, check=True, capture_output=True)

    unmerged_path, _ = aider_bridge.create_task_worktree("sweep_unmerged", tmp_path)
    (unmerged_path / "app.py").write_text("x = 3\n")
    subprocess.run(["git", "-C", str(unmerged_path), "commit", "-am", "change"], check=True, capture_output=True)

    dirty_path, _ = aider_bridge.create_task_worktree("sweep_dirty", tmp_path)
    (dirty_path / "app.py").write_text("x = 4\n")

    report = aider_bridge.sweep_worktrees(tmp_path, apply=False)

    assert merged_path.exists()
    assert unmerged_path.exists()
    assert dirty_path.exists()
    assert report["removed"] == []
    assert "sweep_merged" in {i["id"] for i in report["clean_merged"]}
    assert "sweep_unmerged" in {i["id"] for i in report["clean_unmerged"]}
    assert "sweep_dirty" in {i["id"] for i in report["dirty"]}


def test_sweep_worktrees_apply_removes_only_clean_merged(tmp_path):
    _init_git_repo(tmp_path)

    merged_path, merged_branch = aider_bridge.create_task_worktree("sweep_ap_merged", tmp_path)
    (merged_path / "app.py").write_text("x = 2\n")
    subprocess.run(["git", "-C", str(merged_path), "commit", "-am", "change"], check=True, capture_output=True)
    subprocess.run(["git", "merge", "--no-edit", merged_branch], cwd=tmp_path, check=True, capture_output=True)

    unmerged_path, _ = aider_bridge.create_task_worktree("sweep_ap_unmerged", tmp_path)
    (unmerged_path / "app.py").write_text("x = 3\n")
    subprocess.run(["git", "-C", str(unmerged_path), "commit", "-am", "change"], check=True, capture_output=True)

    dirty_path, _ = aider_bridge.create_task_worktree("sweep_ap_dirty", tmp_path)
    (dirty_path / "app.py").write_text("x = 4\n")

    report = aider_bridge.sweep_worktrees(tmp_path, apply=True)

    assert not merged_path.exists()
    assert unmerged_path.exists()
    assert dirty_path.exists()
    assert "sweep_ap_merged" in report["removed"]

    deleted = subprocess.run(
        ["git", "branch", "--list", merged_branch],
        cwd=tmp_path, capture_output=True, text=True, check=True,
    )
    assert deleted.stdout.strip() == ""

    still_there = subprocess.run(
        ["git", "branch", "--list", "task/sweep_ap_unmerged"],
        cwd=tmp_path, capture_output=True, text=True, check=True,
    )
    assert "task/sweep_ap_unmerged" in still_there.stdout
