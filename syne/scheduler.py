"""Scheduler — Background task scheduler with DB persistence.

Runs as an asyncio background task alongside the Telegram bot.
Checks for due tasks every 30 seconds and executes them.

Task types:
- 'once': Execute once at specified time, then disable
- 'interval': Execute every N seconds
- 'cron': Execute based on cron expression (requires croniter)
"""

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from typing import Callable, Optional, Awaitable

try:
    from zoneinfo import ZoneInfo
except Exception:  # pragma: no cover
    ZoneInfo = None

logger = logging.getLogger("syne.scheduler")

# Check interval in seconds
_CHECK_INTERVAL = 30


def _get_tz(tz_name: str):
    """Resolve IANA timezone name to a tzinfo, fallback to UTC."""
    if ZoneInfo:
        try:
            return ZoneInfo(tz_name)
        except Exception:
            logger.warning(f"Invalid timezone '{tz_name}', falling back to UTC")
            return ZoneInfo("UTC")
    return timezone.utc


def _parse_cron_next(cron_expr: str, from_time: datetime, tz=None) -> Optional[datetime]:
    """Parse cron expression and calculate next run time.

    Args:
        cron_expr: Cron expression (e.g., "0 9 * * *" for 9 AM daily)
        from_time: Calculate next run from this time (UTC)
        tz: Optional timezone — cron is interpreted in this timezone,
            result is converted back to UTC.

    Returns:
        Next run datetime (UTC) or None if parsing fails
    """
    try:
        from croniter import croniter
        if tz and tz != timezone.utc:
            # Convert from_time to local timezone for cron interpretation
            local_time = from_time.astimezone(tz)
            cron = croniter(cron_expr, local_time)
            next_local = cron.get_next(datetime)
            # Convert back to UTC for storage
            return next_local.astimezone(timezone.utc)
        else:
            cron = croniter(cron_expr, from_time)
            return cron.get_next(datetime)
    except ImportError:
        logger.error("croniter not installed. Run: pip install croniter")
        return None
    except Exception as e:
        logger.error(f"Invalid cron expression '{cron_expr}': {e}")
        return None


def _calculate_next_run(
    schedule_type: str,
    schedule_value: str,
    from_time: Optional[datetime] = None,
    tz=None,
) -> Optional[datetime]:
    """Calculate next run time based on schedule type.

    Args:
        schedule_type: 'once', 'interval', or 'cron'
        schedule_value: Value depends on type:
            - once: ISO timestamp
            - interval: seconds as string
            - cron: cron expression
        from_time: Calculate from this time (default: now)
        tz: Optional timezone for cron interpretation

    Returns:
        Next run datetime (timezone-aware UTC) or None
    """
    now = from_time or datetime.now(timezone.utc)

    if schedule_type == "once":
        # Parse ISO timestamp
        try:
            dt = datetime.fromisoformat(schedule_value.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt
        except Exception as e:
            logger.error(f"Invalid ISO timestamp '{schedule_value}': {e}")
            return None

    elif schedule_type == "interval":
        # Interval in seconds
        try:
            seconds = int(schedule_value)
            return now + timedelta(seconds=seconds)
        except ValueError:
            logger.error(f"Invalid interval value '{schedule_value}'")
            return None

    elif schedule_type == "cron":
        return _parse_cron_next(schedule_value, now, tz=tz)

    else:
        logger.error(f"Unknown schedule type: {schedule_type}")
        return None


async def _get_system_tz():
    """Read system.timezone from config and resolve to tzinfo."""
    from .db.models import get_config
    tz_name = await get_config("system.timezone", "UTC")
    if isinstance(tz_name, str):
        tz_name = tz_name.strip()
    else:
        tz_name = "UTC"
    return _get_tz(tz_name)


class Scheduler:
    """Background task scheduler.
    
    Usage:
        scheduler = Scheduler(on_task_execute=my_callback)
        await scheduler.start()
        # ... later ...
        await scheduler.stop()
    """
    
    def __init__(
        self,
        on_task_execute: Callable[..., Awaitable[None]],
    ):
        """Initialize scheduler.

        Args:
            on_task_execute: Async callback when task executes.
                Args: (task_id, payload, created_by, target_chat_id, target_chat_type)
                The callback should inject payload as user message.
        """
        self._on_execute = on_task_execute
        self._running = False
        # task_id -> (task row, time it ran): ran while /restore began, so
        # not written yet (v1.23.27); recorded once the gate lifts.
        self._unrecorded: dict = {}
        self._task: Optional[asyncio.Task] = None
    
    async def start(self):
        """Start the scheduler background task."""
        if self._running:
            logger.warning("Scheduler already running")
            return
        
        self._running = True
        self._task = asyncio.create_task(self._run_loop())
        logger.info("Scheduler started")
    
    async def stop(self):
        """Stop the scheduler."""
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        logger.info("Scheduler stopped")
    
    async def _run_loop(self):
        """Main scheduler loop."""
        # Start near the threshold so the first cleanup pass runs shortly
        # after startup (files may already be long overdue), then daily.
        cleanup_counter = 2878
        while self._running:
            from . import maintenance as _maint
            if _maint.active():
                # /restore is replacing the database: run nothing, try later.
                await asyncio.sleep(_CHECK_INTERVAL)
                continue
            try:
                await self._check_and_execute()
            except Exception as e:
                logger.error(f"Scheduler error: {e}", exc_info=True)

            # Periodic cleanup: delete disabled tasks older than 30 days.
            # Runs roughly once per day (every ~2880 checks at 30s interval).
            cleanup_counter += 1
            if cleanup_counter >= 2880:
                cleanup_counter = 0
                try:
                    await self._cleanup_expired()
                except Exception as e:
                    logger.error(f"Scheduler cleanup error: {e}")
                try:
                    await self._cleanup_workspace()
                except Exception as e:
                    logger.error(f"Workspace cleanup error: {e}")
                try:
                    from .members_cleanup import revoke_idle_members
                    await revoke_idle_members()
                except Exception as e:
                    logger.error(f"Idle member cleanup error: {e}")

            await asyncio.sleep(_CHECK_INTERVAL)

    async def _cleanup_expired(self):
        """Delete disabled tasks older than 30 days."""
        from .db.connection import get_connection

        async with get_connection() as conn:
            result = await conn.execute("""
                DELETE FROM scheduled_tasks
                WHERE enabled = false
                  AND last_run IS NOT NULL
                  AND last_run < NOW() - INTERVAL '30 days'
            """)
        # result = "DELETE N"
        count = result.split()[-1] if result else "0"
        if count != "0":
            logger.info(f"Cleanup: deleted {count} expired disabled tasks (>30 days old)")

    async def _cleanup_workspace(self):
        """Delete files older than workspace.retention_days from workspace dirs.

        Applies to workspace/uploads, workspace/temp, workspace/outputs.
        Config: workspace.retention_days (default 30, 0 disables cleanup).
        File scan runs in a thread to avoid blocking the event loop.
        """
        from .db.models import get_config

        try:
            days = int(await get_config("workspace.retention_days", 30) or 0)
        except (TypeError, ValueError):
            days = 30
        if days <= 0:
            return

        def _scan_and_delete() -> tuple[int, int]:
            import time
            from pathlib import Path

            root = Path(__file__).resolve().parent.parent / "workspace"
            cutoff = time.time() - days * 86400
            removed = 0
            freed = 0
            for sub in ("uploads", "temp", "outputs"):
                d = root / sub
                if not d.is_dir():
                    continue
                dirs = []
                for f in d.rglob("*"):
                    try:
                        if f.is_dir():
                            dirs.append(f)
                        elif f.is_file() and f.stat().st_mtime < cutoff:
                            size = f.stat().st_size
                            f.unlink()
                            removed += 1
                            freed += size
                    except OSError:
                        continue
                # prune now-empty subdirectories (deepest first)
                for sd in sorted(dirs, reverse=True):
                    try:
                        sd.rmdir()
                    except OSError:
                        pass
            return removed, freed

        removed, freed = await asyncio.to_thread(_scan_and_delete)
        if removed:
            logger.info(
                f"Workspace cleanup: removed {removed} files older than "
                f"{days} days, freed {freed / 1_000_000:.1f} MB"
            )
    
    async def _execute_isolated(self, *args) -> bool:
        """Run the callback in its own task. False = it was cancelled
        (maintenance.begin cancels tracked turns); its exception is raised
        here; cancelling this loop cancels the callback too."""
        # v1.23.17: tracked from creation, with no await after the gate
        # check. Before, begin() could run between create_task and the
        # turn's own track(); the turn then saw the gate, returned NOTICE as
        # a normal result, and a one-shot task was marked done.
        from . import maintenance as _maint
        if _maint.active():
            return False
        run = asyncio.create_task(self._on_execute(*args))
        _maint.track(run)
        try:
            await asyncio.wait({run})
        except asyncio.CancelledError:
            run.cancel()
            raise
        finally:
            _maint.untrack(run)
        if run.cancelled():
            return False
        exc = run.exception()
        if exc is not None:
            raise exc
        return True

    async def _record_run(self, conn, task, now, base, sys_tz) -> None:
        """Write a finished run: disable a 'once' task, or move next_run of a
        recurring one (computed from `base`). last_run = `now`."""
        task_id = task["id"]
        task_name = task["name"]
        schedule_type = task["schedule_type"]
        schedule_value = task["schedule_value"]
        end_date = task["end_date"]
        # Update task based on type
        if schedule_type == "once":
            # Disable one-time tasks after execution (keep for audit trail)
            await conn.execute(
                """
                UPDATE scheduled_tasks
                SET enabled = false,
                    last_run = $1,
                    run_count = run_count + 1
                WHERE id = $2
                """,
                now, task_id,
            )
        else:
            # Calculate next run for interval/cron
            cron_tz = sys_tz if schedule_type == "cron" else None
            next_run = _calculate_next_run(schedule_type, schedule_value, base, tz=cron_tz)

            if next_run:
                # Check end_date: if next_run exceeds end_date, disable task
                if end_date and next_run > end_date:
                    logger.info(
                        f"Task {task_id} ({task_name}) reached end_date "
                        f"{end_date.isoformat()}, disabling"
                    )
                    await conn.execute(
                        """
                        UPDATE scheduled_tasks
                        SET enabled = false,
                            last_run = $1,
                            run_count = run_count + 1
                        WHERE id = $2
                        """,
                        now, task_id,
                    )
                else:
                    await conn.execute(
                        """
                        UPDATE scheduled_tasks
                        SET last_run = $1,
                            next_run = $2,
                            run_count = run_count + 1
                        WHERE id = $3
                        """,
                        now, next_run, task_id,
                    )
            else:
                # Failed to calculate next run — disable
                logger.error(f"Failed to calculate next run for task {task_id}, disabling")
                await conn.execute(
                    """
                    UPDATE scheduled_tasks
                    SET enabled = false,
                        last_run = $1,
                        run_count = run_count + 1
                    WHERE id = $2
                    """,
                    now, task_id,
                )


    async def _check_and_execute(self):
        """Check for due tasks and execute them."""
        from .db.connection import get_connection
        from . import maintenance as _maint

        now = datetime.now(timezone.utc)

        async with get_connection() as conn:
            if self._unrecorded:
                # Ran just before a /restore that then failed: record the
                # run now instead of running the task a second time.
                tz = await _get_system_tz()
                for tid, (row, ran_at) in list(self._unrecorded.items()):
                    if _maint.active():
                        return
                    await self._record_run(conn, row, ran_at, now, tz)
                    self._unrecorded.pop(tid, None)
                    logger.info(f"Scheduled task {tid} ({row['name']}) ran before the restore "
                                "began; run recorded, not repeated")

            # Get all due tasks
            due_tasks = await conn.fetch(
                """
                SELECT id, name, schedule_type, schedule_value, payload, created_by, end_date, next_run,
                       target_chat_id, target_chat_type, platform
                FROM scheduled_tasks
                WHERE enabled = true
                  AND next_run <= $1
                ORDER BY next_run ASC
                """,
                now,
            )
            
            # Load misfire grace window and system timezone
            from .db.models import get_config
            grace = await get_config("scheduler.misfire_grace_seconds", 300)
            sys_tz = await _get_system_tz()

            for task in due_tasks:
                if _maint.active():
                    break  # /restore started meanwhile: the rest waits
                task_id = task["id"]
                task_name = task["name"]
                schedule_type = task["schedule_type"]
                schedule_value = task["schedule_value"]
                payload = task["payload"]
                created_by = task["created_by"]
                end_date = task["end_date"]
                task_next_run = task["next_run"]

                # Misfire check: skip recurring tasks that are too far overdue
                if schedule_type != "once" and task_next_run:
                    overdue = (now - task_next_run).total_seconds()
                    if overdue > grace:
                        logger.warning(
                            f"Skipping overdue task {task_id} ({task_name}): "
                            f"{overdue:.0f}s late (grace={grace}s)"
                        )
                        # Advance next_run without executing
                        cron_tz = sys_tz if schedule_type == "cron" else None
                        next_run = _calculate_next_run(schedule_type, schedule_value, now, tz=cron_tz)
                        if next_run:
                            await conn.execute(
                                """
                                UPDATE scheduled_tasks
                                SET next_run = $1
                                WHERE id = $2
                                """,
                                next_run, task_id,
                            )
                        else:
                            logger.error(f"Failed to calculate next run for skipped task {task_id}, disabling")
                            await conn.execute(
                                "UPDATE scheduled_tasks SET enabled = false WHERE id = $1",
                                task_id,
                            )
                        continue

                target_chat_id = task["target_chat_id"]
                target_chat_type = task["target_chat_type"]

                logger.info(f"Executing scheduled task: {task_name} (id={task_id}) target={target_chat_id}")

                try:
                    # Own task (v1.23.13): handle_message tracks the task it
                    # runs in for /restore. Inline that was this loop, and
                    # maintenance.begin() cancelled the whole scheduler.
                    if not await self._execute_isolated(
                            task_id, payload, created_by, target_chat_id, target_chat_type,
                            task.get("platform") or "telegram"):
                        logger.warning(f"Scheduled task {task_id} ({task_name}) cancelled; "
                                       "run again on a later tick")
                        continue
                    if _maint.active():
                        # Ran, but /restore started meanwhile: no write to a
                        # database being replaced (v1.23.17). Remembered, so
                        # a failed restore does not run it twice (v1.23.27).
                        self._unrecorded[task_id] = (task, now)
                        break
                    
                    await self._record_run(conn, task, now, now, sys_tz)

                except Exception as e:
                    logger.error(f"Error executing task {task_id}: {e}", exc_info=True)
                    # Don't disable on error — will retry next interval


# ═══════════════════════════════════════════════════════════════
# DATABASE OPERATIONS
# ═══════════════════════════════════════════════════════════════

async def create_task(
    name: str,
    schedule_type: str,
    schedule_value: str,
    payload: str,
    created_by: Optional[int] = None,
    end_date: Optional[datetime] = None,
    target_chat_id: Optional[str] = None,
    target_chat_type: Optional[str] = None,
    platform: str = "telegram",
) -> dict:
    """Create a new scheduled task.

    Args:
        name: Task name (for identification)
        schedule_type: 'once', 'interval', or 'cron'
        schedule_value: Value for schedule type
        payload: Message to inject when task runs
        created_by: Telegram user ID of creator
        end_date: Optional end date — recurring tasks auto-disable after this
        target_chat_id: Optional target chat ID where task output should be sent
            (e.g. group ID). NULL = deliver to creator's DM.
        target_chat_type: 'direct' or 'group' — context hint for the LLM.

    Returns:
        Created task dict or error dict
    """
    from .db.connection import get_connection

    # Validate schedule type
    if schedule_type not in ("once", "interval", "cron"):
        return {"success": False, "error": f"Invalid schedule_type: {schedule_type}"}

    # Calculate initial next_run (use configured timezone for cron)
    cron_tz = await _get_system_tz() if schedule_type == "cron" else None
    next_run = _calculate_next_run(schedule_type, schedule_value, tz=cron_tz)
    if not next_run:
        return {"success": False, "error": f"Invalid schedule_value for {schedule_type}: {schedule_value}"}

    # Validate end_date: must be after next_run for recurring tasks
    if end_date and schedule_type != "once" and end_date < next_run:
        return {"success": False, "error": f"end_date ({end_date.isoformat()}) must be after first run ({next_run.isoformat()})"}

    async with get_connection() as conn:
        row = await conn.fetchrow(
            """
            INSERT INTO scheduled_tasks
                (name, schedule_type, schedule_value, payload, created_by, next_run, end_date,
                 target_chat_id, target_chat_type, platform)
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)
            RETURNING id, name, schedule_type, schedule_value, payload, enabled, next_run, end_date,
                      target_chat_id, target_chat_type, created_at
            """,
            name, schedule_type, schedule_value, payload, created_by, next_run, end_date,
            target_chat_id, target_chat_type, platform or "telegram",
        )

    return {
        "success": True,
        "task": dict(row),
    }


async def list_tasks(enabled_only: bool = False) -> list[dict]:
    """List all scheduled tasks.
    
    Args:
        enabled_only: If True, only return enabled tasks
        
    Returns:
        List of task dicts
    """
    from .db.connection import get_connection
    
    async with get_connection() as conn:
        if enabled_only:
            rows = await conn.fetch(
                """
                SELECT id, name, schedule_type, schedule_value, payload, enabled,
                       last_run, next_run, end_date, run_count, created_by, created_at
                FROM scheduled_tasks
                WHERE enabled = true
                ORDER BY next_run ASC
                """
            )
        else:
            rows = await conn.fetch(
                """
                SELECT id, name, schedule_type, schedule_value, payload, enabled,
                       last_run, next_run, end_date, run_count, created_by, created_at
                FROM scheduled_tasks
                ORDER BY created_at DESC
                """
            )
    
    return [dict(row) for row in rows]


async def get_task(task_id: int) -> Optional[dict]:
    """Get a task by ID.
    
    Args:
        task_id: Task ID
        
    Returns:
        Task dict or None
    """
    from .db.connection import get_connection
    
    async with get_connection() as conn:
        row = await conn.fetchrow(
            """
            SELECT id, name, schedule_type, schedule_value, payload, enabled,
                   last_run, next_run, end_date, run_count, created_by, created_at
            FROM scheduled_tasks
            WHERE id = $1
            """,
            task_id,
        )
    
    return dict(row) if row else None


async def delete_task(task_id: int) -> bool:
    """Delete a task by ID.
    
    Args:
        task_id: Task ID
        
    Returns:
        True if deleted, False if not found
    """
    from .db.connection import get_connection
    
    async with get_connection() as conn:
        result = await conn.execute(
            "DELETE FROM scheduled_tasks WHERE id = $1",
            task_id,
        )
    
    return "DELETE 1" in result


async def enable_task(task_id: int) -> bool:
    """Enable a task.
    
    Args:
        task_id: Task ID
        
    Returns:
        True if updated, False if not found
    """
    from .db.connection import get_connection
    
    async with get_connection() as conn:
        result = await conn.execute(
            "UPDATE scheduled_tasks SET enabled = true WHERE id = $1",
            task_id,
        )
    
    return "UPDATE 1" in result


async def disable_task(task_id: int) -> bool:
    """Disable a task.
    
    Args:
        task_id: Task ID
        
    Returns:
        True if updated, False if not found
    """
    from .db.connection import get_connection
    
    async with get_connection() as conn:
        result = await conn.execute(
            "UPDATE scheduled_tasks SET enabled = false WHERE id = $1",
            task_id,
        )
    
    return "UPDATE 1" in result


async def delete_task_by_name(name: str) -> bool:
    """Delete a task by name.
    
    Args:
        name: Task name
        
    Returns:
        True if deleted, False if not found
    """
    from .db.connection import get_connection
    
    async with get_connection() as conn:
        result = await conn.execute(
            "DELETE FROM scheduled_tasks WHERE name = $1",
            name,
        )
    
    return "DELETE" in result and "DELETE 0" not in result
