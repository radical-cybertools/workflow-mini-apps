"""The AUTONMI release this example is tested on, and the check of the AUTONMI a run imports.

The framework is installed separately (the README's recipe), so nothing else ties the example to
the API it was written for. `AUTONMI_VERSION` is that release, as `autonmi-py` on PyPI, and
`AUTONMI_COMMIT` its commit, for a clone; the README names both, and a test keeps them equal. A
run warns on stderr when the framework it imports is another release, at another commit, at an
unknown one, or has changed files, and records what it found and the pin in
`<run-dir>/autonmi.json`. The check is advisory: it never stops a run.

Nothing here imports the framework, so its tests run without it.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from importlib import metadata
from pathlib import Path

# AUTONMI 0.1.1, on PyPI as autonmi-py; its tag v0.1.1 is this commit
AUTONMI_VERSION = "0.1.1"
AUTONMI_COMMIT = "56da705c31ab38d401168cd0a7a898ae077f6254"

_HEX = re.compile(r"[0-9a-f]{7,40}")


def commit_of(package: Path, name: str | None = None) -> dict:
    """The commit of the package in directory `package`, and where it was read (`from`):

    - `git`: the package's own clone (an editable install), and whether the files under the package
      differ from that commit (`dirty`);
    - `.git-commit`: a file beside the package, or above its `src/`, for a copy made without git
      (`git archive <commit> | tar -x -C DIR; echo <commit> > DIR/.git-commit`);
    - `direct_url.json`: the installer's record of a package installed from git (`name`'s
      distribution).

    `commit` is None when none of them says; `dirty` is None when it cannot be known. A file that
    cannot be read or parsed counts as absent."""
    name = name or package.name

    def git(*args: str) -> str:
        cmd = ["git", "-C", str(package), *args]
        return subprocess.run(
            cmd, capture_output=True, text=True, timeout=10, check=True
        ).stdout.strip()

    try:
        git("ls-files", "--error-unmatch", "__init__.py")  # its own clone, not a repository above
        changed = git("status", "--porcelain", "--untracked-files=no", "--", ".")
        return {"commit": git("rev-parse", "HEAD").lower(), "dirty": bool(changed), "from": "git"}
    except (OSError, subprocess.SubprocessError):
        pass
    for root in (package.parent, package.parent.parent):  # beside the package, or above `src/`
        try:
            words = (root / ".git-commit").read_text().split()
        except (OSError, ValueError):  # absent, unreadable, or not text
            continue
        commit = words[0].lower() if words else ""
        if _HEX.fullmatch(commit):
            return {"commit": commit, "dirty": None, "from": ".git-commit"}
    try:
        for dist in metadata.packages_distributions().get(name, []):
            record = json.loads(metadata.distribution(dist).read_text("direct_url.json") or "{}")
            commit = str((record.get("vcs_info") or {}).get("commit_id") or "").lower()
            if _HEX.fullmatch(commit):
                return {"commit": commit, "dirty": None, "from": "direct_url.json"}
    except (OSError, ValueError, AttributeError, ImportError):  # a malformed or missing record
        pass
    return {"commit": None, "dirty": None, "from": None}


def release_of(package: Path, name: str | None = None) -> dict:
    """The version of the distribution whose files are the package in directory `package`
    (`name`'s), and whether it came from a package index such as PyPI (`index`): its files are
    then the release's, though no record names their commit. An install from a URL, a directory
    or a clone leaves the installer's `direct_url.json` (PEP 610), so it is not a release from an
    index. `version` is None when no installed distribution holds these files."""
    name = name or package.name
    try:
        for dist_name in metadata.packages_distributions().get(name, []):
            dist = metadata.distribution(dist_name)
            if Path(dist.locate_file(name)).resolve() != package.resolve():
                continue  # another copy of the package, not the one in `package`
            return {"version": dist.version, "index": dist.read_text("direct_url.json") is None}
    except (OSError, ValueError, AttributeError, ImportError):  # a malformed or missing record
        pass
    return {"version": None, "index": False}


def installed(package: Path, name: str | None = None) -> dict:
    """What is known of the package in directory `package`: its commit (`commit_of`) and its
    distribution's `version`. When no record gives the commit but the package is a release from
    a package index, `from` is `index`: the version names its files."""
    got = commit_of(package, name)
    release = release_of(package, name)
    got["version"] = release["version"]
    if got["commit"] is None and release["index"]:
        got["from"] = "index"
    return got


def check(
    got: dict,
    where: Path | str | None = None,
    pin: str = AUTONMI_COMMIT,
    version: str = AUTONMI_VERSION,
) -> dict:
    """`got` (from `installed`) against the pin, for the run's record: `pin` (the commit),
    `pin_version` (the release), and `matches_pin`. A package whose commit is known matches when
    it is the pinned commit (a short commit matches its full one) and its files are not known to
    differ; a release from a package index matches when it is the pinned release. One warning on
    stderr when it does not match; `where`, the package's directory, is named in the warning only,
    as run records name no local path."""
    commit = got.get("commit") or ""
    if commit:
        same = len(commit) >= 7 and pin.startswith(commit)
        matches = same and got.get("dirty") is not True
    else:
        same = matches = got.get("from") == "index" and got.get("version") == version
    out = {**got, "pin": pin, "pin_version": version, "matches_pin": matches}
    if not matches:
        if commit and same:
            what = f"at the pinned {pin[:12]}, but with changed files"
        elif commit:
            what = f"at {commit[:12]}, not at the pinned {pin[:12]}"
        elif got.get("from") == "index":
            what = f"release {got.get('version')}, not the pinned {version}"
        else:
            what = f"at an unknown commit, not the pinned release {version} ({pin[:12]})"
        print(
            f"[screening] warning: the autonmi package imported{f' ({where})' if where else ''} is "
            f"{what} (AUTONMI {version}, commit {pin[:12]}: the pin in screening/pin.py)",
            file=sys.stderr,
            flush=True,
        )
    return out


def autonmi_pin() -> dict:
    """The check of the autonmi package this process imports."""
    import autonmi

    package = Path(autonmi.__file__).resolve().parent
    return check(installed(package, "autonmi"), where=package)
