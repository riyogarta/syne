"""Backup and restore commands."""

import os
import re
import subprocess
import sys
from datetime import datetime
import click

from . import cli
from .shared import console, _read_env_value, _get_syne_dir


# New backups are bzip2 -9: on a Syne dump (mostly embedding vectors written
# as text) it saves ~68% against ~58% for gzip -6, for little extra time.
# Older .sql.gz and plain .sql backups stay listable and restorable.
BACKUP_EXT = ".sql.bz2"
_BACKUP_EXTS = (".sql.bz2", ".sql.gz", ".sql")
_COMPRESS_CMD = ["bzip2", "-9"]


def _compression(filepath):
    """'bzip2', 'gzip' or None (plain SQL), read from the file's magic bytes:
    the extension can lie (a bzip2 dump saved as -o name.sql.gz)."""
    try:
        with open(filepath, "rb") as f:
            head = f.read(3)
    except OSError:
        head = b""
    if head.startswith(b"BZh"):
        return "bzip2"
    if head.startswith(b"\x1f\x8b"):
        return "gzip"
    if filepath.endswith(".bz2"):
        return "bzip2"
    if filepath.endswith(".gz"):
        return "gzip"
    return None


def _decompress_cmd(filepath):
    """Command that writes the decompressed dump to stdout, or None for plain SQL."""
    kind = _compression(filepath)
    if kind == "bzip2":
        return ["bunzip2", "-c", filepath]
    if kind == "gzip":
        return ["gunzip", "-c", filepath]
    return None


_DUMP_MARK = b"PostgreSQL database dump"
_ROLE_MISSING = re.compile(r'ERROR:\s+role "[^"]+" does not exist')


def _dump_head(filepath, size=65536):
    """First bytes of the (decompressed) dump."""
    cmd = _decompress_cmd(filepath)
    if cmd is None:
        with open(filepath, "rb") as f:
            return f.read(size)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    try:
        return proc.stdout.read(size)
    finally:
        proc.stdout.close()
        proc.kill()
        proc.wait()


def _check_backup_file(filepath):
    """Test the file before the database is dropped. Returns an error or ''."""
    if os.path.getsize(filepath) == 0:
        return "backup file is empty"
    kind = _compression(filepath)
    if kind is not None:
        test = subprocess.run([kind, "-t", filepath], capture_output=True, text=True)
        if test.returncode != 0:
            return f"backup file is damaged ({kind} -t: {(test.stderr or '').strip()[:200]})"
    # v1.23.92: only a pg_dump file is restored; any other SQL file (or a
    # valid archive of something else) used to replace the database.
    if _DUMP_MARK not in _dump_head(filepath):
        return "not a pg_dump backup (no 'PostgreSQL database dump' header)"
    return ""


def _restored_ok(db_user, db_name):
    """'' when the restored database has the config table with rows (checked
    before the schema migration, which would create an empty one)."""
    r = subprocess.run(
        ["docker", "exec", "syne-db", "psql", "-U", db_user, "-d", db_name, "-tAc",
         "SELECT count(*) FROM config"],
        capture_output=True, text=True,
    )
    if r.returncode != 0:
        return (r.stderr or "config table missing").strip()[:200]
    try:
        return "" if int((r.stdout or "0").strip() or 0) > 0 else "config table is empty"
    except ValueError:
        return f"unexpected answer: {r.stdout.strip()[:100]}"


def private_backup_dir(path):
    """Create the backup folder readable only by Syne's user (0700). A
    backup holds every token, API key and the WhatsApp session (v1.24.07)."""
    os.makedirs(path, exist_ok=True)
    os.chmod(path, 0o700)
    return path


def _dump_to(output, db_user, db_name):
    """pg_dump | bzip2 -9 > output. Returns (ok, error message)."""
    dump_proc = subprocess.Popen(
        # v1.24.07: no owner/privilege statements. Each install has its own
        # random DB user, so a backup restored on another server named a
        # role that does not exist there (one error per object).
        ["docker", "exec", "syne-db", "pg_dump", "--no-owner", "--no-privileges",
         "-U", db_user, "-d", db_name],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    # 0600 from the first byte (not left to the umask), also when the file
    # already existed.
    fd = os.open(output, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    os.fchmod(fd, 0o600)
    with os.fdopen(fd, "wb") as f:
        comp_proc = subprocess.Popen(
            _COMPRESS_CMD, stdin=dump_proc.stdout, stdout=f, stderr=subprocess.PIPE,
        )
        dump_proc.stdout.close()
        comp_proc.wait()
        dump_proc.wait()
    # Compressor first: when it dies (e.g. disk full) pg_dump only sees a
    # broken pipe, and its empty stderr would hide the real cause.
    if comp_proc.returncode != 0:
        stderr = comp_proc.stderr.read().decode() if comp_proc.stderr else ""
        return False, f"{_COMPRESS_CMD[0]} failed: {stderr.strip()[:300]}"
    if dump_proc.returncode != 0:
        stderr = dump_proc.stderr.read().decode() if dump_proc.stderr else ""
        return False, f"pg_dump failed: {stderr.strip()[:300]}"
    return True, ""


def _get_backup_dir():
    """Return the backup directory path."""
    return os.path.join(_get_syne_dir(), "backup")


def _list_backups():
    """List backup files sorted newest-first. Returns list of (path, size, mtime)."""
    backup_dir = _get_backup_dir()
    if not os.path.isdir(backup_dir):
        return []
    files = []
    for f in os.listdir(backup_dir):
        if f.endswith(_BACKUP_EXTS):
            path = os.path.join(backup_dir, f)
            stat = os.stat(path)
            files.append((path, stat.st_size, stat.st_mtime))
    files.sort(key=lambda x: x[2], reverse=True)
    return files


def _format_size(size):
    """Format byte size to human-readable string."""
    if size > 1024 * 1024:
        return f"{size / (1024 * 1024):.1f} MB"
    elif size > 1024:
        return f"{size / 1024:.1f} KB"
    return f"{size} bytes"


def run_backup(output=None):
    """Core backup logic. Returns (success, message, filename).

    Used by both CLI `syne backup` and Telegram `/backup`.
    """
    syne_dir = _get_syne_dir()
    db_user = _read_env_value("SYNE_DB_USER", syne_dir)
    db_name = _read_env_value("SYNE_DB_NAME", syne_dir)

    if not db_user or not db_name:
        return False, "Cannot read DB credentials from .env.", None

    # Default output path
    if output is None:
        backup_dir = private_backup_dir(os.path.join(syne_dir, "backup"))
        timestamp = datetime.now().strftime("%Y-%m-%d-%H%M%S")
        output = os.path.join(backup_dir, f"syne-backup-{timestamp}{BACKUP_EXT}")
    output = os.path.expanduser(output)
    # The dump is always bzip2: name it so (an old "-o x.sql.gz" habit would
    # otherwise store bzip2 data under a .gz name).
    if output.endswith(".gz"):
        output = output[:-3] + ".bz2"
    elif not output.endswith(".bz2"):
        output += ".bz2"

    # Check container
    check = subprocess.run(
        ["docker", "inspect", "--format", "{{.State.Status}}", "syne-db"],
        capture_output=True, text=True,
    )
    if check.returncode != 0 or check.stdout.strip() != "running":
        return False, "syne-db container is not running.", None

    try:
        ok, err = _dump_to(output, db_user, db_name)
        if not ok:
            if os.path.exists(output):
                os.remove(output)
            return False, err, None

        size_str = _format_size(os.path.getsize(output))

        # Keep max 10 backups — delete oldest
        for path, _, _ in _list_backups()[10:]:
            try:
                os.remove(path)
            except OSError:
                pass

        return True, f"{os.path.basename(output)} ({size_str})", output

    except FileNotFoundError as e:
        _remove_quietly(output)
        return False, f"Command not found: {e}", None
    except Exception as e:
        _remove_quietly(output)
        return False, f"Backup failed: {e}", None


def _remove_quietly(path):
    """Drop a half-written backup so it is not listed as the latest one."""
    try:
        if path and os.path.exists(path):
            os.remove(path)
    except OSError:
        pass


def run_restore(filepath):
    """Core restore logic. Returns (success, message).

    Used by both CLI `syne restore` and Telegram `/restore`.
    Caller is responsible for confirmation prompt.

    Safety: auto-backup current DB before restore. If restore fails,
    the pre-restore backup can be used to recover.
    """
    from .helpers import _run_schema_migration

    syne_dir = _get_syne_dir()
    db_user = _read_env_value("SYNE_DB_USER", syne_dir)
    db_name = _read_env_value("SYNE_DB_NAME", syne_dir)

    if not db_user or not db_name:
        return False, "Cannot read DB credentials from .env."

    if not os.path.exists(filepath):
        return False, f"File not found: {filepath}"

    # Check container
    check = subprocess.run(
        ["docker", "inspect", "--format", "{{.State.Status}}", "syne-db"],
        capture_output=True, text=True,
    )
    if check.returncode != 0 or check.stdout.strip() != "running":
        return False, "syne-db container is not running."

    # The file is tested before anything is dropped: a truncated or damaged
    # backup used to leave an empty database reported as restored.
    try:
        bad = _check_backup_file(filepath)
    except FileNotFoundError as e:
        return False, f"Command not found: {e} — nothing was changed."
    if bad:
        return False, f"Restore refused: {bad}. Nothing was changed."

    # Safety: auto-backup current DB before restore
    backup_dir = os.path.join(syne_dir, "backup")
    private_backup_dir(backup_dir)
    timestamp = datetime.now().strftime("%Y-%m-%d-%H%M%S")
    safety_path = os.path.join(backup_dir, f"pre-restore-{timestamp}{BACKUP_EXT}")

    try:
        ok, _ = _dump_to(safety_path, db_user, db_name)
        if not ok or os.path.getsize(safety_path) == 0:
            # Safety backup failed — abort restore
            if os.path.exists(safety_path):
                os.remove(safety_path)
            return False, "Safety backup failed — restore aborted to protect current data."
    except Exception as e:
        if os.path.exists(safety_path):
            os.remove(safety_path)
        return False, f"Safety backup failed: {e} — restore aborted."

    # Drop and recreate database
    subprocess.run(
        ["docker", "exec", "syne-db", "psql", "-U", db_user, "-d", "postgres",
         "-c", f"DROP DATABASE IF EXISTS {db_name} WITH (FORCE);"],
        capture_output=True,
    )
    subprocess.run(
        ["docker", "exec", "syne-db", "psql", "-U", db_user, "-d", "postgres",
         "-c", f"CREATE DATABASE {db_name} OWNER {db_user};"],
        capture_output=True,
    )

    try:
        decompress = _decompress_cmd(filepath)

        if decompress:
            unzip_proc = subprocess.Popen(
                decompress, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            )
            psql_proc = subprocess.Popen(
                ["docker", "exec", "-i", "syne-db", "psql", "-U", db_user, "-d", db_name, "-q"],
                stdin=unzip_proc.stdout, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            )
            unzip_proc.stdout.close()
            psql_proc.wait()
            unzip_proc.wait()
            returncode = psql_proc.returncode
            stderr = psql_proc.stderr.read().decode() if psql_proc.stderr else ""
            if unzip_proc.returncode != 0:
                uerr = unzip_proc.stderr.read().decode() if unzip_proc.stderr else ""
                return False, (
                    f"Restore failed: {decompress[0]} stopped ({uerr.strip()[:200]}); "
                    f"the database may be incomplete. Safety backup available: "
                    f"{os.path.basename(safety_path)}"
                )
        else:
            with open(filepath, "rb") as f:
                result = subprocess.run(
                    ["docker", "exec", "-i", "syne-db", "psql", "-U", db_user, "-d", db_name, "-q"],
                    stdin=f, capture_output=True,
                )
                returncode = result.returncode
                stderr = result.stderr.decode() if result.stderr else ""

        safety_name = os.path.basename(safety_path)
        # v1.23.92: psql exits 0 even when statements fail, so the result
        # is judged from the restored data and the ERROR lines.
        missing = _restored_ok(db_user, db_name)
        # Backups from before v1.24.07 name the old server's DB user in
        # OWNER/GRANT statements; on another server those fail harmlessly
        # (the restoring user owns everything), so they are not counted.
        errors = [ln.strip() for ln in (stderr or "").splitlines()
                  if "ERROR:" in ln and not _ROLE_MISSING.search(ln)]
        if missing:
            return False, (
                f"Restore failed: {missing}"
                + (f" (first error: {errors[0][:200]})" if errors else "")
                + f". Safety backup available: {safety_name}"
            )

        # Schema migration
        _run_schema_migration(syne_dir)

        if errors:
            return True, (
                f"Restored with {len(errors)} error(s), first: {errors[0][:200]}. "
                f"Safety backup: {safety_name}"
            )
        if returncode != 0:
            return True, f"Restored (with warnings). Safety backup: {safety_name}"
        return True, f"Database restored successfully. Safety backup: {safety_name}"

    except FileNotFoundError as e:
        return False, f"Command not found: {e} — safety backup available: {os.path.basename(safety_path)}"
    except Exception as e:
        return False, f"Restore failed: {e} — safety backup available: {os.path.basename(safety_path)}"


@cli.command()
@click.option("--output", "-o", default=None, help="Output file path (default: ~/syne/backup/syne-backup-TIMESTAMP.sql.bz2)")
def backup(output):
    """Backup Syne database to a bzip2-compressed SQL file."""
    console.print("[bold]Backing up database...[/bold]")
    success, message, path = run_backup(output)
    if success:
        console.print(f"[green]Backup saved: {message}[/green]")
    else:
        console.print(f"[red]{message}[/red]")


@cli.command()
@click.argument("file", required=False, default=None)
@click.option("--list", "-l", "list_backups", is_flag=True, help="List available backups")
@click.option("--yes", "-y", is_flag=True, help="Skip confirmation prompt")
def restore(file, list_backups, yes):
    """Restore Syne database from a backup file.

    FILE is required — specify a filename or full path.
    Use --list to see available backups.
    """
    # No args and no --list: show available backups
    if file is None and not list_backups:
        list_backups = True

    # --list: show available backups and exit
    if list_backups:
        backups = _list_backups()
        if not backups:
            console.print("[yellow]No backups found in ~/syne/backup/[/yellow]")
            console.print("[dim]Create one with: syne backup[/dim]")
            return
        console.print(f"[bold]Available backups ({len(backups)}):[/bold]")
        for i, (path, size, mtime) in enumerate(backups, 1):
            ts = datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M:%S")
            label = " [green](latest)[/green]" if i == 1 else ""
            console.print(f"  {i}. {os.path.basename(path)}  {_format_size(size)}  {ts}{label}")
        console.print(f"\n[dim]Restore with: syne restore <filename>[/dim]")
        return

    # Resolve file: explicit path or filename in backup dir
    if not os.path.isabs(file) and not os.path.exists(file):
        candidate = os.path.join(_get_backup_dir(), file)
        if os.path.exists(candidate):
            file = candidate
    file = os.path.expanduser(file)

    if not os.path.exists(file):
        console.print(f"[red]File not found: {file}[/red]")
        console.print("[dim]Use 'syne restore --list' to see available backups.[/dim]")
        return

    # Confirmation
    if not yes:
        if not click.confirm("This will REPLACE all current data. Continue?"):
            return

    console.print(f"[bold]Restoring database from {os.path.basename(file)}...[/bold]")
    success, message = run_restore(file)
    if success:
        console.print(f"[green]{message}[/green]")
    else:
        console.print(f"[red]{message}[/red]")
