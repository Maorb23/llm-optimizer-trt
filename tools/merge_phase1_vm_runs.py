"""Select changed VM results and import them into the Phase 1 archive."""
import errno
import fcntl
import hashlib
import json
import os
import re
import shutil
import sqlite3
import stat
import subprocess
import sys
import tarfile
import tempfile
from contextlib import closing
from pathlib import Path


DATABASE_SUFFIXES = {".sqlite3", ".sqlite", ".db"}
DATABASE_SIDECAR = re.compile(r"(?:\.sqlite3|\.sqlite|\.db)-(.+)$")
WANDB_DIRECTORY = re.compile(r"((?:offline-)?run-\d{8}_\d{6}-[A-Za-z0-9]+)(?:__.+)?")


def run_key(path):
    return path.name.split("__model-", 1)[0]


def is_campaign(path):
    return path.is_dir() and not path.is_symlink() and (
        (path / "config.json").is_file() or (path / "studies.sqlite3").is_file()
    )


def archive_campaigns(archive, bucket_name=None):
    campaigns = {}
    if archive.is_dir():
        # Phase 2 VMs may independently resume copies of the same campaign.
        # Keep their histories separate; retain the legacy global lookup by default.
        buckets = (
            [archive / bucket_name]
            if bucket_name and os.environ.get("VM_RUNS_BUCKET_ONLY") == "1"
            else sorted(archive.glob("phase1_*"))
        )
        for bucket in buckets:
            if bucket.is_dir():
                for path in sorted(bucket.iterdir()):
                    if is_campaign(path):
                        campaigns.setdefault(run_key(path), []).append(path)
    return campaigns


def tree_entries(path, relative="."):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return
    yield path, relative, info
    if stat.S_ISDIR(info.st_mode):
        for child in sorted(path.iterdir()):
            name = child.name
            if path.name == "wandb" and (match := WANDB_DIRECTORY.fullmatch(name)):
                name = match[1]
            child_relative = name if relative == "." else f"{relative}/{name}"
            yield from tree_entries(child, child_relative)


def original_path(path):
    parts = list(path.parts)
    for index in range(1, len(parts)):
        if parts[index - 1] == "wandb" and (match := WANDB_DIRECTORY.fullmatch(parts[index])):
            parts[index] = match[1]
    return Path(*parts)


def archived_path(path, aliases):
    for parent in (*path.parents, path):
        if parent in aliases:
            return parent.with_name(aliases[parent]) / path.relative_to(parent)
    return path


def mirror_tree(source, target, aliases=None):
    """Build a temporary tree backed by local files, with matching W&B directory names."""
    aliases = aliases or {}
    directories = []
    for entry, relative, info in tree_entries(source):
        output = target / archived_path(Path(relative), aliases)
        if stat.S_ISDIR(info.st_mode):
            output.mkdir(exist_ok=True)
            directories.append((entry, output))
        elif output.exists() or output.is_symlink():
            continue
        elif stat.S_ISLNK(info.st_mode):
            raw = os.readlink(entry)
            absolute = Path(os.path.abspath(entry.parent / raw))
            if absolute.is_relative_to(source):
                logical = original_path(absolute.relative_to(source))
                raw = os.path.relpath(target / archived_path(logical, aliases), output.parent)
            output.symlink_to(raw)
        elif stat.S_ISREG(info.st_mode):
            try:
                os.link(entry, output)
            except OSError as error:
                if error.errno != errno.EXDEV:
                    raise
                shutil.copy2(entry, output)
    for entry, output in reversed(directories):
        shutil.copystat(entry, output)


def sqlite_file(path):
    with path.open("rb") as stream:
        return stream.read(16) == b"SQLite format 3\x00"


def database_digest(path):
    if not sqlite_file(path):
        with path.open("rb") as stream:
            digest = hashlib.sha256()
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
            return digest.hexdigest()
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        return fingerprint(db.iterdump())


def fingerprint(records):
    digest = hashlib.sha256()
    for record in records:
        digest.update(json.dumps(record, ensure_ascii=True).encode())
        digest.update(b"\n")
    return digest.hexdigest()


def inventory_entry(path, compare_archive):
    version = []
    comparable = []
    for entry, relative, info in tree_entries(path):
        mode = info.st_mode
        sidecar = DATABASE_SIDECAR.search(entry.name)
        if sidecar and (sidecar[1] == "shm" or info.st_size == 0):
            continue
        if stat.S_ISDIR(mode):
            version.append((relative, mode))
        else:
            version.append((relative, mode, info.st_size, info.st_mtime_ns, info.st_ctime_ns))
        if not compare_archive or sidecar:
            continue
        if stat.S_ISLNK(mode):
            target = os.readlink(entry)
            if entry.parent.name == "wandb" and (match := WANDB_DIRECTORY.fullmatch(target)):
                target = match[1]
            comparable.append((relative, mode, target))
        elif stat.S_ISREG(mode) and entry.suffix in DATABASE_SUFFIXES:
            comparable.append((relative, stat.S_IFREG, database_digest(entry)))
        elif stat.S_ISREG(mode):
            # The existing archive may have been copied by rsync with second precision.
            comparable.append((relative, mode, info.st_size, info.st_mtime_ns // 1_000_000_000))
        else:
            comparable.append((relative, mode))
    return {
        "campaign": is_campaign(path),
        "database": path.suffix in DATABASE_SUFFIXES and path.is_file() and not path.is_symlink(),
        "has_database": (path / "studies.sqlite3").is_file(),
        "has_config": (path / "config.json").is_file(),
        "version": fingerprint(sorted(version)),
        "comparable": fingerprint(sorted(comparable)) if compare_archive else None,
    }


def remote_inventory(root, compare_archive):
    return {
        path.name: inventory_entry(path, compare_archive)
        for path in sorted(root.iterdir())
        if not DATABASE_SIDECAR.search(path.name)
    }


def archive_candidates(name, campaign, campaigns, artifacts):
    if campaign:
        return campaigns.get(run_key(Path(name)), [])
    target = artifacts / name
    return [target] if target.exists() or target.is_symlink() else []


def select_entries(inventory, receipt, archive, bucket, label, basis):
    campaigns = archive_campaigns(archive, bucket)
    artifacts = archive / bucket / "_vm_artifacts" / label
    selected = []
    basis.mkdir()
    for name, remote in inventory.items():
        candidates = archive_candidates(name, remote["campaign"], campaigns, artifacts)
        complete = any(
            (not remote["has_database"] or (path / "studies.sqlite3").is_file())
            and (not remote["has_config"] or (path / "config.json").is_file())
            for path in candidates
        )
        if complete and receipt.get(name) == remote["version"]:
            continue
        # Existing archives predate the receipts. Seed them from matching file metadata
        # and logical SQLite contents, including transactions present in the remote WAL.
        if len(candidates) == 1 and remote["comparable"] is not None:
            try:
                if inventory_entry(candidates[0], True)["comparable"] == remote["comparable"]:
                    continue
            except (OSError, sqlite3.DatabaseError):
                pass
        selected.append(name)
        if candidates and not remote["database"]:
            mirror_tree(candidates[0], basis / name)
    return selected


def selected_names():
    return [os.fsdecode(name) for name in sys.stdin.buffer.read().split(b"\0") if name]


def snapshot_databases(root, names):
    with tarfile.open(fileobj=sys.stdout.buffer, mode="w|") as archive:
        for name in names:
            for path, _, info in tree_entries(root / name):
                if not stat.S_ISREG(info.st_mode) or path.suffix not in DATABASE_SUFFIXES:
                    continue
                print(f"Database: {path.relative_to(root)}", file=sys.stderr, flush=True)
                with tempfile.TemporaryDirectory() as temp:
                    snapshot = Path(temp) / "snapshot.db"
                    if sqlite_file(path):
                        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
                            with closing(sqlite3.connect(snapshot)) as destination:
                                db.backup(destination)
                        shutil.copymode(path, snapshot)
                    else:
                        shutil.copy2(path, snapshot)
                    archive.add(snapshot, arcname=str(path.relative_to(root)))


def database_history(path):
    if not path.is_file():
        return {}
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        return {
            (study, number): (started, state, finished)
            for study, number, started, state, finished in db.execute(
                """SELECT study_name, number, datetime_start, state, datetime_complete
                   FROM trials JOIN studies USING (study_id)"""
            )
        }


def includes_history(new, old):
    for key, (started, state, finished) in old.items():
        if key not in new:
            return False
        new_started, new_state, new_finished = new[key]
        if started is not None and new_started != started:
            return False
        if finished is not None and (state, finished) != (new_state, new_finished):
            return False
    return True


def equivalent_archive_copies(candidates):
    first = candidates[0]
    config = first / "config.json"
    if not config.is_file():
        return False
    expected_config = json.loads(config.read_text())
    expected_history = database_history(first / "studies.sqlite3")
    has_database = (first / "studies.sqlite3").is_file()
    return all(
        (candidate / "config.json").is_file()
        and json.loads((candidate / "config.json").read_text()) == expected_config
        and (candidate / "studies.sqlite3").is_file() == has_database
        and database_history(candidate / "studies.sqlite3") == expected_history
        for candidate in candidates[1:]
    )


def import_run(source, target):
    old_config = target / "config.json"
    new_config = source / "config.json"
    if old_config.is_file() and new_config.is_file():
        if json.loads(old_config.read_text()) != json.loads(new_config.read_text()):
            raise ValueError("campaign configurations differ")
    old = database_history(target / "studies.sqlite3")
    new = database_history(source / "studies.sqlite3")
    options = []
    if not includes_history(new, old):
        if not includes_history(old, new):
            raise ValueError("SQLite trial histories diverge")
        options = ["--ignore-existing"]
    print(f"  {source.name} -> {target.parent.name}/{target.name}", flush=True)
    aliases = {
        Path(relative): path.name
        for path, relative, info in tree_entries(target)
        if stat.S_ISDIR(info.st_mode) and path.parent.name == "wandb"
        and path.name != Path(relative).name
    }
    command = ["rsync", "-a", "--checksum", *options]
    if aliases:
        # Keep staging in VM layout so interrupted transfers can resume there.
        with tempfile.TemporaryDirectory(dir=source.parent) as temp:
            view = Path(temp) / source.name
            mirror_tree(source, view, aliases)
            subprocess.run([*command, f"{view}/", f"{target}/"], check=True)
    else:
        subprocess.run([*command, f"{source}/", f"{target}/"], check=True)


def merge_entries(source, archive, bucket_name, label, inventory, names):
    bucket = archive / bucket_name
    bucket.mkdir(parents=True, exist_ok=True)
    root_files = bucket / "_vm_artifacts" / label
    campaigns = archive_campaigns(archive, bucket_name)
    artifacts = []
    failed = False
    for name in names:
        if not inventory[name]["campaign"]:
            artifacts.append(name)
            continue
        run = source / name
        key = run_key(run)
        candidates = campaigns.get(key, [])
        try:
            if not is_campaign(run):
                raise ValueError("missing staged campaign configuration and database")
            if len(candidates) > 1 and not equivalent_archive_copies(candidates):
                raise ValueError("multiple existing archive folders match this run")
            target = candidates[0] if candidates else bucket / name
            import_run(run, target)
            campaigns.setdefault(key, [target])
        except (OSError, ValueError, sqlite3.DatabaseError, subprocess.CalledProcessError) as error:
            print(f"Could not merge {run}: {error}. Fetched files remain in staging.", file=sys.stderr)
            failed = True

    if artifacts:
        root_files.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["rsync", "-ar", "--checksum", "--from0", "--files-from=-", f"{source}/", f"{root_files}/"],
            input=encode_names(artifacts),
            check=True,
        )
    if not failed:
        for name in names:
            staged = source / name
            if staged.is_dir() and not staged.is_symlink():
                shutil.rmtree(staged)
            else:
                staged.unlink(missing_ok=True)
        if not any(source.iterdir()):
            source.rmdir()
    return int(failed)


def encode_names(names):
    return b"".join(os.fsencode(name) + b"\0" for name in names)


def main():
    command, *args = sys.argv[1:]
    if command == "lock":
        try:
            fcntl.flock(int(args[0]), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit("Another Phase 1 fetch is already running.")
    elif command == "inventory":
        json.dump(remote_inventory(Path(args[0]), args[1] == "1"), sys.stdout)
    elif command == "snapshot":
        snapshot_databases(Path(args[0]), selected_names())
    elif command == "select":
        archive, inventory_path, receipt_path, next_receipt, rsync_selection, basis = map(Path, args[:6])
        bucket, label = args[6:]
        inventory = json.loads(inventory_path.read_text())
        receipt = json.loads(receipt_path.read_text()) if receipt_path.is_file() else {}
        names = select_entries(inventory, receipt, archive, bucket, label, basis)
        next_receipt.write_text(json.dumps({
            name: entry["version"] for name, entry in inventory.items()
        }))
        rsync_selection.write_bytes(encode_names(
            name for name in names if not inventory[name]["database"]
        ))
        sys.stdout.buffer.write(encode_names(names))
    elif command == "merge":
        source, archive, inventory_path = map(Path, args[:3])
        bucket, label = args[3:]
        inventory = json.loads(inventory_path.read_text())
        return merge_entries(source, archive, bucket, label, inventory, selected_names())
    else:
        sys.exit(f"Unknown command: {command}")


if __name__ == "__main__":
    sys.exit(main())
