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
