"""Syne — Main entry point."""

import asyncio
import logging
import os
from typing import Optional

from .config import load_settings
from .agent import SyneAgent
from .communication.telegram import TelegramChannel
from .scheduler import Scheduler

_log_format = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
_log_dir = os.path.expanduser("~/.log-syne")
os.makedirs(_log_dir, exist_ok=True)
_log_file = os.path.join(_log_dir, "syne.log")

from .log_rotation import build_file_handler

logging.basicConfig(
    level=logging.INFO,
    format=_log_format,
    handlers=[
        logging.StreamHandler(),                          # stderr (console)
        build_file_handler(_log_file),                   # ~/.log-syne/syne.log: 50 MB, backups syne.log.1.gz .. .5.gz
    ],
)
# httpx logs every request at INFO with the full URL, which carries the
# Telegram bot token (/bot<TOKEN>/...) and ?key= API keys. Keep only its
# warnings (python-telegram-bot's own docs recommend this).
for _noisy in ("httpx", "httpcore"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)
# Second layer: scrub secrets from every record (message + traceback) that
# reaches the console (journal) and syne.log, whichever logger emitted it.
from .log_redact import install as _install_log_redact

_install_log_redact(logging.getLogger().handlers)
logger = logging.getLogger("syne")

# Global reference for scheduler callback
_telegram_channel: Optional[TelegramChannel] = None


async def _get_telegram_bot_token(settings) -> str | None:
    """Get Telegram bot token from DB (primary) or .env (fallback + migrate).
    
    Priority:
    1. Database (credential.telegram_bot_token)
    2. Environment/settings (.env SYNE_TELEGRAM_BOT_TOKEN) — auto-migrate to DB
    """
    from .db.credentials import get_telegram_bot_token, set_telegram_bot_token, has_credential, CRED_TELEGRAM_BOT_TOKEN
    
    # 1. Try database first
    db_token = await get_telegram_bot_token()
    if db_token:
        logger.debug("Using Telegram bot token from database.")
        return db_token
    
    # 2. Fall back to .env and migrate
    env_token = settings.telegram_bot_token
    if env_token:
        # Auto-migrate to DB
        await set_telegram_bot_token(env_token)
        logger.warning(
            "Bot token migrated from .env to DB. "
            "You can now remove SYNE_TELEGRAM_BOT_TOKEN from .env"
        )
        return env_token
    
    # No token found
    return None


async def _scheduler_callback(
    task_id: int,
    payload: str,
    created_by: int,
    target_chat_id: str | None = None,
    target_chat_type: str | None = None,
    platform: str = "telegram",
):
    """Callback for scheduler — injects payload as message via Telegram.

    Special payloads:
        __syne_update_check__: Check for Syne updates and notify owner.

    Args:
        task_id: Scheduled task ID
        payload: Message payload to inject
        created_by: Telegram user ID of task creator
        target_chat_id: Optional chat ID where task should deliver output
            (e.g. group ID for group reminders). NULL = creator's DM.
        target_chat_type: 'direct' or 'group' — context hint for LLM.
    """
    global _telegram_channel
    
    # ── System tasks ──
    if payload == "__syne_update_check__":
        try:
            from .update_checker import check_and_notify
            message = await check_and_notify()
            if message and _telegram_channel and created_by:
                await _telegram_channel._bot.send_message(
                    chat_id=created_by, text=message, parse_mode="Markdown",
                )
                logger.info(f"Update notification sent to {created_by}")
        except Exception as e:
            logger.error(f"Update check failed: {e}")
        return
    
    if not _telegram_channel:
        logger.warning(f"Scheduler: No Telegram channel for task {task_id}")
        return
    
    # Get the user's DM chat ID (same as user ID for DMs)
    # Fall back to owner if created_by is NULL (e.g., system-generated tasks)
    chat_id = created_by
    deliver_platform = platform or "telegram"   # where the target chat lives
    if not chat_id:
        platform = "telegram"   # the fallback runs as the Telegram owner
        from .db.connection import get_connection
        async with get_connection() as conn:
            owner_row = await conn.fetchrow(
                "SELECT platform_id FROM users WHERE access_level = 'owner' AND platform = 'telegram' ORDER BY id LIMIT 1"
            )
        if owner_row and owner_row["platform_id"]:
            chat_id = int(owner_row["platform_id"])
            logger.info(f"Scheduler: No created_by for task {task_id}, falling back to owner {chat_id}")
        else:
            logger.warning(f"Scheduler: No created_by for task {task_id} and no owner found")
            return
    
    logger.info(f"Scheduler: Executing task {task_id} for user {chat_id}")

    # v1.24.17: a task without a target chat is a reminder for its creator.
    # scheduler.echo_response_to_creator is false by default, so its reply
    # used to be generated and then dropped: task 522 (13 Dec 2026) never
    # reached Riyo. Route it through send_message to the creator's DM, the
    # same path that already delivers every task with a direct target.
    if not target_chat_id:
        target_chat_id = str(chat_id)
        target_chat_type = "direct"
    
    # Process the payload as if the user sent it
    try:
        # Scheduled tasks may be side-effect only (e.g., send_message to groups).
        # By default we do NOT echo the final LLM response back to the creator DM.
        from .db.models import get_config
        echo = await get_config('scheduler.echo_response_to_creator', False)
        # If task has a target chat (e.g. group), wrap payload with delivery instruction
        # so the LLM knows where to send via send_message tool.
        effective_payload = payload
        plat_arg = "" if deliver_platform == "telegram" else f'platform="{deliver_platform}", '
        if target_chat_id:
            type_hint = f" ({target_chat_type})" if target_chat_type else ""
            effective_payload = (
                f"Deliver the following message by calling send_message(chat_id=\"{target_chat_id}\", "
                f"{plat_arg}message=...).\n"
                f"Target chat: {target_chat_id}{type_hint}.\n"
                f"Do NOT reply with text — use the send_message tool.\n"
                f"To include a file or image, pass it in send_message's attachments "
                f"parameter (e.g. attachments=[\"memory:<id>\"] or a workspace/ path); "
                f"send_file and memory_get_file do NOT reach the target chat from a "
                f"scheduled task.\n\n"
                f"--- PAYLOAD ---\n{payload}"
            )
        await _telegram_channel.process_scheduled_message(
            chat_id, effective_payload, task_id=task_id, echo_response=bool(echo),
            platform=platform,
        )
    except Exception as e:
        logger.error(f"Scheduler: Error executing task {task_id}: {e}", exc_info=True)


async def run():
    """Main run loop."""
    global _telegram_channel
    
    settings = load_settings()
    agent = SyneAgent(settings)
    channels = []
    scheduler = None
    update_check_task = None

    try:
        await agent.start()

        # Get Telegram bot token (DB first, then .env with auto-migrate)
        bot_token = await _get_telegram_bot_token(settings)
        
        # Start Telegram if configured
        if bot_token:
            telegram = TelegramChannel(agent, bot_token)
            await telegram.start()
            channels.append(telegram)
            _telegram_channel = telegram  # Store for scheduler callback
            logger.info("Telegram channel active.")
        else:
            logger.warning(
                "No Telegram bot token configured. "
                "Set via DB (credential.telegram_bot_token) or .env (SYNE_TELEGRAM_BOT_TOKEN)."
            )

        # Start WhatsApp if explicitly enabled.
        #
        # This replaces the old wacli-subprocess bridge (abilities/whatsapp.py).
        # That bridge had to stop its own listener around every single send,
        # because `wacli sync --follow` holds an EXCLUSIVE lock on the WhatsApp
        # store; communication/whatsapp.py keeps ONE neonize connection that
        # carries both directions, so sending no longer blinds receiving.
        #
        # Opt-in by design, exactly like Discord below: whatsapp.enabled has no
        # default row, so bool-of-missing is False and nothing starts until the
        # owner flips it. An install that upgrades into this code therefore gets
        # no WhatsApp until it is asked for.
        #
        # The import is deliberately lazy. communication/whatsapp.py imports
        # neonize at module scope, so importing WhatsAppChannel at the top of
        # this file would turn a missing wheel into a boot-time ImportError and
        # take Telegram down with it. Here the worst case is a logged warning.
        try:
            from .db.models import get_config as _get_wa_cfg

            _raw_wa_enabled = await _get_wa_cfg("whatsapp.enabled", False)
            # bool("false") is True, so a string-typed config value would fail
            # OPEN under a naive bool(). Only a real True or the exact text
            # "true" counts; a typo or null leaves the channel off.
            whatsapp_enabled = (
                _raw_wa_enabled is True
                or str(_raw_wa_enabled).strip().lower() == "true"
            )

            if not whatsapp_enabled:
                logger.debug(
                    "WhatsApp channel disabled (whatsapp.enabled is not true)."
                )
            else:
                from .communication.wa_hub import WhatsAppHub

                # One client per number in wa_numbers (v1.24.79).
                whatsapp_ch = WhatsAppHub(agent)
                await whatsapp_ch.start()
                # Appended so the existing `finally` drain calls .stop().
                channels.append(whatsapp_ch)
                logger.info("WhatsApp channel active.")
        except ImportError as e:
            logger.warning(
                f"WhatsApp is enabled but its dependency is missing: {e}. "
                "Run `syne update` to install neonize."
            )
        except Exception as e:
            logger.error(
                f"WhatsApp channel failed to start: {type(e).__name__}: {e}",
                exc_info=True,
            )

        # Start Discord if explicitly enabled AND a bot token is stored.
        #
        # Opt-in by design: adding the discord.py dependency must not change
        # the behaviour of an existing install, so discord.enabled defaults to
        # false (schema.sql / migration 28) and nothing starts until the owner
        # stores a token and flips it.
        #
        # The import is deliberately lazy. communication/discord.py does
        # `import discord`, so importing DiscordChannel at module scope would
        # turn a missing dependency into a boot-time ImportError and take
        # Telegram down with it. Here the worst case is a logged warning.
        try:
            from .db.models import get_config as _get_cfg

            _raw_enabled = await _get_cfg("discord.enabled", False)
            # bool("false") is True, so a string-typed config value would fail
            # OPEN under a naive bool(). Only a real True or the exact text
            # "true" counts; a typo or null leaves the channel off.
            discord_enabled = (
                _raw_enabled is True
                or str(_raw_enabled).strip().lower() == "true"
            )

            if not discord_enabled:
                logger.debug("Discord channel disabled (discord.enabled is not true).")
            else:
                from .db.credentials import get_discord_bot_token

                discord_token = await get_discord_bot_token()
                if not discord_token:
                    logger.warning(
                        "discord.enabled is true but no bot token is stored "
                        "(credential.discord_bot_token). Discord not started."
                    )
                else:
                    from .communication.discord import DiscordChannel

                    discord_ch = DiscordChannel(agent, discord_token)
                    await discord_ch.start()
                    # Appended so the existing `finally` drain calls .stop().
                    channels.append(discord_ch)
                    logger.info("Discord channel active.")
        except ImportError as e:
            logger.warning(
                f"Discord is enabled but its dependency is missing: {e}. "
                "Run `syne update` to install discord.py."
            )
        except Exception as e:
            logger.error(
                f"Discord channel failed to start: {type(e).__name__}: {e}",
                exc_info=True,
            )

        # Start Gateway (WebSocket server for remote nodes) — always on
        gateway = None
        try:
            from .gateway.server import Gateway, DEFAULT_PORT
            from .db.models import get_config
            gw_port = await get_config("gateway.port", DEFAULT_PORT)
            # v1.24.25: 127.0.0.1 behind a Cloudflare Tunnel / reverse proxy.
            gw_host = str(await get_config("gateway.host", "0.0.0.0") or "0.0.0.0").strip() or "0.0.0.0"
            gateway = Gateway(agent, host=gw_host, port=int(gw_port))
            await gateway.start()
            agent.gateway = gateway
            logger.info(f"Gateway active on {gw_host}:{gw_port}.")
        except ImportError:
            logger.debug("Gateway module not available.")
        except Exception as e:
            logger.warning(f"Gateway failed to start: {e}")

        # Start scheduler
        scheduler = Scheduler(on_task_execute=_scheduler_callback)
        await scheduler.start()
        logger.info("Scheduler active.")

        # Start the self-contained daily update-check loop (independent of the
        # scheduler table). Needs Telegram to DM the owner, so only if active.
        update_check_task = None
        if _telegram_channel is not None:
            try:
                from .update_checker import update_check_loop

                async def _send_update_dm(chat_id: int, text: str):
                    await _telegram_channel._bot.send_message(
                        chat_id=chat_id, text=text, parse_mode="Markdown",
                    )

                update_check_task = asyncio.create_task(
                    update_check_loop(_send_update_dm)
                )
                logger.info("Update-check loop active.")
            except Exception as e:
                logger.warning(f"Update-check loop failed to start: {e}")

        # Keep alive
        logger.info("Syne is running. Press Ctrl+C to stop.")
        while agent._running:
            await asyncio.sleep(1)

    except KeyboardInterrupt:
        pass
    except Exception as e:
        logger.critical(f"Fatal error: {type(e).__name__}: {e}", exc_info=True)
    finally:
        # Stop gateway
        if gateway:
            await gateway.stop()
        # Stop the update-check loop
        if update_check_task:
            update_check_task.cancel()
            try:
                await update_check_task
            except (asyncio.CancelledError, Exception):
                pass
        # Stop scheduler
        if scheduler:
            await scheduler.stop()
        # Stop channels
        for ch in channels:
            await ch.stop()
        await agent.stop()


def main():
    """Entry point."""
    asyncio.run(run())


if __name__ == "__main__":
    main()
