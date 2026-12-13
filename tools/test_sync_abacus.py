"""Exercise the snapshot updater using only disposable local repositories."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from sync_abacus import ROOT, destination, sync


class ManifestTest(unittest.TestCase):
    def test_selected_snapshot(self):
        names = (ROOT / "tools/abacus-files.txt").read_text().splitlines()
        self.assertEqual(names, sorted(set(names)))
        for name in names:
            self.assertTrue(destination(ROOT, name).is_file(), name)


class SnapshotTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.repo = self.root / "upstream"
        self.repo.mkdir()
        self.upstream("init", "-q")
        (self.repo / "source").mkdir()
        self.names = ["source/a", "source/b", "source/local"]
        self.native = self.root / "vendor/abacus/source"
        self.native.mkdir(parents=True)
        (self.root / "tools").mkdir()
        (self.root / "tools/abacus-files.txt").write_text("\n".join(self.names) + "\n")
        self.lock = self.root / "abacus.lock"
        self.base = "first\n2\n3\n4\n5\n6\n7\n8\nlast\n"
        self.local = self.base.replace("first", "adapted")
        (self.native / "a").write_text(self.base)
        (self.native / "b").write_text(self.local)
        (self.native / "local").write_text("local addition\n")
        self.old = self.revision(self.base)
        self.lock.write_text(self.old + "\n")

    def upstream(self, *args):
        return subprocess.check_output(["git", "-C", str(self.repo), *args], text=True).strip()

    def revision(self, text):
        for name in self.names[:2]:
            (self.repo / name).write_text(text)
        self.upstream("add", "source")
        self.upstream("-c", "user.name=Test", "-c", "user.email=test@example.org",
                      "commit", "-qm", "snapshot")
        return self.upstream("rev-parse", "HEAD")

    def test_preview_apply_and_repeat(self):
        new = self.revision(self.base.replace("last", "updated"))
        sync(self.root, self.repo, new, False)
        self.assertEqual(self.lock.read_text().strip(), self.old)
        self.assertEqual((self.native / "a").read_text(), self.base)
        for _ in range(2):
            sync(self.root, self.repo, new, True)
            self.assertEqual(self.lock.read_text().strip(), new)
            self.assertEqual((self.native / "a").read_text(), self.base.replace("last", "updated"))
            self.assertEqual((self.native / "b").read_text(), self.local.replace("last", "updated"))
            self.assertEqual((self.native / "local").read_text(), "local addition\n")

    def test_conflict_leaves_all_paths_unchanged(self):
        new = self.revision(self.base.replace("first", "diverged"))
        with self.assertRaisesRegex(SystemExit, "source/b"):
            sync(self.root, self.repo, new, True)
        self.assertEqual((self.native / "a").read_text(), self.base)
        self.assertEqual((self.native / "b").read_text(), self.local)
        self.assertEqual(self.lock.read_text().strip(), self.old)
