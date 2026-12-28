"""Checks that catch the two mistakes this repository has already made:
an env var the code reads but nobody documented, and a committed .env.
"""
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ENV_READ = re.compile(r"""os\.(?:getenv|environ\.get)\(\s*["']([A-Z0-9_]+)["']""")


def tracked_files():
    if not shutil.which("git") or not (ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    done = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files"], capture_output=True, text=True, check=True
    )
    return set(done.stdout.split())


def test_every_env_var_the_code_reads_is_in_env_example():
    documented = (ROOT / ".env.example").read_text(encoding="utf-8")
    read_by_code = {
        name
        for source in ROOT.joinpath("app").rglob("*.py")
        for name in ENV_READ.findall(source.read_text(encoding="utf-8"))
    }
    missing = sorted(name for name in read_by_code if name not in documented)
    assert not missing, (
        f"add {missing} to .env.example, or the app will fail at startup for anyone who clones it"
    )


def test_env_is_not_tracked():
    tracked = tracked_files()
    leaked = sorted(name for name in tracked if name == ".env" or name.startswith(".env."))
    assert leaked == [".env.example"], (
        f"{leaked} is tracked; only .env.example belongs in git. Run `git rm --cached <file>`"
    )


def test_no_byte_compiled_caches_are_tracked():
    junk = sorted(
        name for name in tracked_files() if name.endswith(".pyc") or "__pycache__" in name
    )
    assert not junk, f"{junk} is build output. Run `git rm -r --cached <path>`"
