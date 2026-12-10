#!/usr/bin/env python3
"""Prove that `sethmoji.py deliver` writes where SETHMOJIS_REPO says, and nowhere else.

    python3 test_sethmoji_deliver.py

Five claims, run against `sethmoji.py` itself in a child process for each case:

1. **With SETHMOJIS_REPO set, the meme's files land in that folder's `docs/`** and its `build.py`
   runs once.
2. **The default folder is not touched** when SETHMOJIS_REPO names another one. The child gets a
   temporary HOME, so `~/dev/sethmojis` is a folder of the test too.
3. **Without SETHMOJIS_REPO, the files land in `~/dev/sethmojis`**, as before.
4. **An empty SETHMOJIS_REPO is the same as none.**
5. **A folder that is not a checkout of the sethmojis repo is refused** before any file is copied.

No GPU, no network, no writes outside a temporary folder, apart from Python's own `__pycache__`.
"""
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
FILES = ["probe-seth.gif", "probe-seth-comparison.gif", "probe-seth-full.gif"]
BUILD = 'import os\nopen(os.path.join(os.path.dirname(os.path.abspath(__file__)), "built"), "a").write("x")\n'


def make_repo(path):
    os.makedirs(f"{path}/docs")
    with open(f"{path}/build.py", "w") as f:
        f.write(BUILD)


def state(path):
    built = f"{path}/built"
    return sorted(os.listdir(f"{path}/docs")), os.path.getsize(built) if os.path.exists(built) else 0


def deliver(home, repo=None):
    env = {k: v for k, v in os.environ.items() if k not in ("SETHMOJIS_REPO", "SETHMOJI_MAC")}
    env["HOME"] = home
    if repo is not None:
        env["SETHMOJIS_REPO"] = repo
    return subprocess.run([sys.executable, f"{HERE}/sethmoji.py", "deliver", "probe"],
                          env=env, capture_output=True, text=True)


def main():
    failed = 0

    def check(claim, ok, detail=""):
        nonlocal failed
        failed += 0 if ok else 1
        print(("ok   " if ok else "FAIL ") + claim + (f": {detail}" if detail and not ok else ""))

    with tempfile.TemporaryDirectory() as home:
        scratch = f"{home}/scratch/sethmoji/probe"
        os.makedirs(scratch)
        for name in FILES:
            with open(f"{scratch}/{name}", "wb") as f:
                f.write(b"GIF89a")
        default, worktree = f"{home}/dev/sethmojis", f"{home}/dev/wt/sethmojis-probe"
        make_repo(default)
        make_repo(worktree)

        r = deliver(home, worktree)
        check("deliver with SETHMOJIS_REPO exits 0", r.returncode == 0, r.stderr[-300:])
        check("the files are in the named folder and build.py ran once", state(worktree) == (sorted(FILES), 1),
              str(state(worktree)))
        check("the default folder is not touched", state(default) == ([], 0), str(state(default)))

        r = deliver(home)
        check("deliver without SETHMOJIS_REPO exits 0", r.returncode == 0, r.stderr[-300:])
        check("the files are in ~/dev/sethmojis and build.py ran once", state(default) == (sorted(FILES), 1),
              str(state(default)))
        check("the named folder did not change", state(worktree) == (sorted(FILES), 1), str(state(worktree)))

        r = deliver(home, "")
        check("deliver with an empty SETHMOJIS_REPO exits 0", r.returncode == 0, r.stderr[-300:])
        check("the files are in ~/dev/sethmojis and build.py ran again", state(default) == (sorted(FILES), 2),
              str(state(default)))

        bare = f"{home}/dev/wt/not-a-checkout"
        os.makedirs(bare)
        r = deliver(home, bare)
        check("a folder with no docs/ and no build.py is refused", r.returncode != 0 and "not a checkout" in r.stderr,
              f"exit {r.returncode}: {r.stderr[-300:]}")
        check("nothing was written into that folder", os.listdir(bare) == [], str(os.listdir(bare)))

    print("FAILED" if failed else "all claims hold")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
