"""Refresh the selected ABACUS files in a standalone checkout. Defaults to a preview."""
import argparse
from pathlib import Path
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[1]


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args])


def snapshot(repo, revision, names):
    entries = git(repo, "ls-tree", "-rz", revision, "--", *names)
    result = {}
    for entry in entries.split(b"\0"):
        if not entry:
            continue
        metadata, path = entry.split(b"\t", 1)
        mode, kind, oid = metadata.split()
        if kind != b"blob" or mode not in (b"100644", b"100755"):
            raise SystemExit(f"Review upstream file type for {path.decode()}")
        result[path.decode()] = oid.decode()
    return result


def destination(root, name):
    path = Path(name)
    if path.is_absolute() or ".." in path.parts:
        raise SystemExit(f"Invalid manifest path {name}")
    if name.startswith(("source/", "cmake/")):
        return root / "vendor/abacus" / path
    if name == "LICENSE" or name.startswith("tests/"):
        return root / path
    raise SystemExit(f"Unexpected manifest entry {name}")


def merge(local, base, incoming):
    if local == base or local == incoming:
        return incoming
    if base is None:
        return None
    with tempfile.TemporaryDirectory() as directory:
        files = [Path(directory) / name for name in ("local", "base", "upstream")]
        for path, data in zip(files, (local, base, incoming)):
            path.write_bytes(data)
        result = subprocess.run(["git", "merge-file", "-p", *files], stdout=subprocess.PIPE)
        return result.stdout if result.returncode == 0 else None


def sync(root, repo, revision, apply):
    lock = root / "abacus.lock"
    old = lock.read_text().strip()
    new = git(repo, "rev-parse", "--verify", "--end-of-options", revision + "^{commit}").decode().strip()
    names = (root / "tools/abacus-files.txt").read_text().splitlines()
    paths = {name: destination(root, name) for name in names}
    previous = snapshot(repo, old, names)
    current = snapshot(repo, new, names)
    print(f"ABACUS {old} -> {new}")
    updates = {}
    conflicts = []
    for name, path in paths.items():
        before = previous.get(name)
        after = current.get(name)
        if path.is_symlink() or (path.exists() and not path.is_file()):
            conflicts.append(name)
            continue
        if not path.exists():
            if before is None and after is not None:
                updates[path] = git(repo, "cat-file", "blob", after)
            else:
                conflicts.append(name)
            continue
        if before == after:
            continue  # Includes local-only native additions.
        if after is None:
            conflicts.append(name)  # Upstream deletion or rename needs a decision.
            continue
        base = git(repo, "cat-file", "blob", before) if before else None
        incoming = git(repo, "cat-file", "blob", after)
        local = path.read_bytes()
        merged = merge(local, base, incoming)
        if merged is None:
            conflicts.append(name)
        elif merged != local:
            updates[path] = merged

    for path in updates:
        print(f"Update {path.relative_to(root)}")
    if conflicts:
        raise SystemExit("Resolve manually before syncing. No files written.\n" + "\n".join(conflicts))
    if not apply:
        print(f"Preview only. {len(updates)} file updates plus the revision pin.")
        return
    for path, content in updates.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    if new != old:
        lock.write_text(new + "\n")
    print(f"Applied {len(updates)} file updates.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path, help="Local ABACUS Git repository containing both revisions")
    parser.add_argument("revision", help="ABACUS commit or ref to import")
    parser.add_argument("--apply", action="store_true", help="Write clean merges and advance abacus.lock")
    options = parser.parse_args()
    sync(ROOT, options.repo, options.revision, options.apply)
