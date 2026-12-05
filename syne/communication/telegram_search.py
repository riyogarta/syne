"""Telegram /search — manage web search providers (owner only).

Modeled on /embedding: list (✅ = default), add (driver, Exa mode, API key),
detail (Set Default, Test, Edit Label, Delete). Mixed into TelegramChannel.
Callback prefix: ``wsearch:``. Text-input states: ``wsearch_key`` and
``wsearch_edit_label`` in ``self._auth_state``.
"""

import html
import logging

from telegram import InlineKeyboardButton, InlineKeyboardMarkup

from ..db.models import get_user
from ..tools import web_search_providers as wsp

logger = logging.getLogger("syne.communication.telegram_search")


async def _safe_answer(query, text: str = None, alert: bool = False):
    try:
        await query.answer(text, show_alert=alert)
    except Exception:
        pass


class WebSearchMenuMixin:
    """/search command, ``wsearch:`` callbacks and text input."""

    async def _cmd_search(self, update, context):
        user = update.effective_user
        existing_user = await get_user("telegram", str(user.id))
        access_level = existing_user.get("access_level", "public") if existing_user else "public"
        if access_level != "owner":
            await update.message.reply_text("⚠️ Only the owner can manage web search providers.")
            return
        await self._wsearch_menu_main(update)

    async def _wsearch_menu_main(self, update_or_query, note: str = ""):
        providers, active = await wsp.load_providers()
        buttons = []
        for p in providers:
            prefix = "✅ " if p.get("key") == active else ""
            buttons.append([InlineKeyboardButton(
                f"{prefix}{p.get('label', p.get('key'))}",
                callback_data=f"wsearch:detail:{p.get('key')}",
            )])
        buttons.append([InlineKeyboardButton("➕ Add Provider", callback_data="wsearch:add_menu")])

        text = f"🔎 <b>Web Search</b> — {len(providers)} registered\n\n"
        if providers:
            text += ("✅ = default. When it fails, the other providers are tried "
                     "in list order.")
        else:
            text += "No provider yet. Web search is off until one is added."
        if note:
            text = f"{note}\n\n{text}"
        markup = InlineKeyboardMarkup(buttons)
        if hasattr(update_or_query, "message") and getattr(update_or_query, "message", None) \
                and not hasattr(update_or_query, "data"):
            await update_or_query.message.reply_text(text, parse_mode="HTML", reply_markup=markup)
        else:
            await update_or_query.edit_message_text(text, parse_mode="HTML", reply_markup=markup)

    async def _wsearch_menu_detail(self, query, key: str):
        providers, active = await wsp.load_providers()
        entry = wsp.get_entry(providers, key)
        if not entry:
            await query.edit_message_text("❌ Provider not found.")
            return
        driver = entry.get("driver", "?")
        text = (
            f"🔎 <b>{html.escape(entry.get('label', key))}</b>\n\n"
            f"Driver: <code>{html.escape(wsp.DRIVERS.get(driver, driver))}</code>"
        )
        mode = (entry.get("params") or {}).get("type")
        if driver == "exa" and mode:
            text += f" | Mode: <code>{html.escape(mode)}</code>"
        pos = [p.get("key") for p in providers].index(key) + 1
        text += f"\nPosition: {pos} of {len(providers)}"
        if key == active:
            text += "\n✅ <b>Default</b>"

        buttons = []
        if key != active:
            buttons.append([InlineKeyboardButton("✅ Set Default", callback_data=f"wsearch:set_active:{key}")])
        buttons.append([InlineKeyboardButton("🧪 Test", callback_data=f"wsearch:test:{key}")])
        buttons.append([InlineKeyboardButton("✏️ Edit Label", callback_data=f"wsearch:edit_label:{key}")])
        buttons.append([InlineKeyboardButton("🗑 Delete", callback_data=f"wsearch:delete_confirm:{key}")])
        buttons.append([InlineKeyboardButton("⬅️ Back", callback_data="wsearch:main")])
        await query.edit_message_text(text, parse_mode="HTML", reply_markup=InlineKeyboardMarkup(buttons))

    async def _wsearch_ask_key(self, query, user_id: int, driver: str, mode: str = None):
        self._auth_state[user_id] = {
            "type": "wsearch_key",
            "driver": driver,
            "mode": mode,
            "chat_id": query.message.chat_id,
        }
        name = wsp.default_label(driver, mode)
        await query.edit_message_text(
            f"🔎 <b>Add {html.escape(name)}</b>\n\n"
            f"Paste the API key.\nSend /cancel to abort.",
            parse_mode="HTML",
        )

    async def _handle_wsearch_callback(self, query, data: str):
        user = query.from_user

        if data == "wsearch:main":
            await self._wsearch_menu_main(query)

        elif data.startswith("wsearch:detail:"):
            await self._wsearch_menu_detail(query, data.split(":", 2)[2])

        elif data.startswith("wsearch:set_active:"):
            key = data.split(":", 2)[2]
            if await wsp.set_active(key):
                await _safe_answer(query, "Default updated")
            else:
                await _safe_answer(query, "Provider not found", alert=True)
            await self._wsearch_menu_main(query)

        elif data.startswith("wsearch:test:"):
            key = data.split(":", 2)[2]
            providers, _ = await wsp.load_providers()
            entry = wsp.get_entry(providers, key)
            if not entry:
                await _safe_answer(query, "Provider not found", alert=True)
                return
            label = html.escape(entry.get("label", key))
            try:
                results = await wsp.search_with_entry(entry, "test", 3)
                note = f"🧪 <b>{label}</b>: OK, {len(results)} result(s)."
            except wsp.SearchProviderError as e:
                note = f"🧪 <b>{label}</b>: failed, {html.escape(e.short)}."
            except Exception as e:
                note = f"🧪 <b>{label}</b>: failed, {html.escape(wsp.sanitize_error(str(e)) or type(e).__name__)}."
            await query.message.reply_text(note, parse_mode="HTML")

        elif data.startswith("wsearch:edit_label:"):
            key = data.split(":", 2)[2]
            providers, _ = await wsp.load_providers()
            entry = wsp.get_entry(providers, key)
            if not entry:
                await _safe_answer(query, "Provider not found", alert=True)
                return
            self._auth_state[user.id] = {
                "type": "wsearch_edit_label",
                "key": key,
                "chat_id": query.message.chat_id,
            }
            await query.edit_message_text(
                f"✏️ <b>Edit Label — {html.escape(entry.get('label', key))}</b>\n\n"
                f"Send the new display label.\nSend /cancel to abort.",
                parse_mode="HTML",
            )

        elif data.startswith("wsearch:delete_confirm:"):
            key = data.split(":", 2)[2]
            providers, active = await wsp.load_providers()
            entry = wsp.get_entry(providers, key)
            if not entry:
                await _safe_answer(query, "Provider not found", alert=True)
                return
            if key == active and len(providers) > 1:
                await _safe_answer(query, "Active provider — set another as default first", alert=True)
                return
            warn = ""
            if len(providers) == 1:
                warn = "\n\nThis is the only provider. Web search will be off until a new one is added."
            await query.edit_message_text(
                f"🗑 <b>Delete {html.escape(entry.get('label', key))}?</b>{warn}",
                parse_mode="HTML",
                reply_markup=InlineKeyboardMarkup([[
                    InlineKeyboardButton("🗑 Yes, Delete", callback_data=f"wsearch:delete:{key}"),
                    InlineKeyboardButton("❌ Cancel", callback_data=f"wsearch:detail:{key}"),
                ]]),
            )

        elif data.startswith("wsearch:delete:"):
            key = data.split(":", 2)[2]
            providers, active = await wsp.load_providers()
            if key == active and len(providers) > 1:
                await _safe_answer(query, "Active provider — set another as default first", alert=True)
                await self._wsearch_menu_main(query)
                return
            await wsp.delete_provider(key)
            await _safe_answer(query, "Provider deleted")
            await self._wsearch_menu_main(query)

        elif data == "wsearch:add_menu":
            buttons = [[InlineKeyboardButton(label, callback_data=f"wsearch:add:{drv}")]
                       for drv, label in wsp.DRIVERS.items()]
            buttons.append([InlineKeyboardButton("⬅️ Back", callback_data="wsearch:main")])
            await query.edit_message_text(
                "➕ <b>Add Provider</b>\n\nChoose a driver:",
                parse_mode="HTML",
                reply_markup=InlineKeyboardMarkup(buttons),
            )

        elif data.startswith("wsearch:add:"):
            driver = data.split(":", 2)[2]
            if driver not in wsp.DRIVERS:
                await _safe_answer(query, "Unknown driver", alert=True)
                return
            if driver == "exa":
                buttons = []
                for m in wsp.EXA_MODES:
                    label = f"{m} (default)" if m == wsp.EXA_DEFAULT_MODE else m
                    buttons.append([InlineKeyboardButton(label, callback_data=f"wsearch:exa_mode:{m}")])
                buttons.append([InlineKeyboardButton("⬅️ Back", callback_data="wsearch:add_menu")])
                await query.edit_message_text(
                    "🔎 <b>Add Exa AI</b>\n\nChoose the search mode:\n"
                    "• <b>auto</b>: balanced quality and speed\n"
                    "• <b>lite</b>: cheapest and fastest, index only\n"
                    "• <b>deep-lite</b>: light research with synthesis\n"
                    "• <b>deep</b>: multi-step research with synthesis",
                    parse_mode="HTML",
                    reply_markup=InlineKeyboardMarkup(buttons),
                )
                return
            await self._wsearch_ask_key(query, user.id, driver)

        elif data.startswith("wsearch:exa_mode:"):
            mode = data.split(":", 2)[2]
            if mode not in wsp.EXA_MODES:
                mode = wsp.EXA_DEFAULT_MODE
            await self._wsearch_ask_key(query, user.id, "exa", mode)

    async def _process_wsearch_input(self, user_id: int, chat_id: int, text: str, state: dict, context) -> bool:
        bot = context.bot if context else self.app.bot
        text = (text or "").strip()
        kind = state.get("type")

        if kind == "wsearch_edit_label":
            if not text:
                await bot.send_message(chat_id=chat_id, text="⚠️ Label cannot be empty. Resend it, or /cancel.")
                return True
            ok = await wsp.rename_provider(state.get("key", ""), text)
            self._auth_state.pop(user_id, None)
            await bot.send_message(
                chat_id=chat_id, parse_mode="HTML",
                text=(f"✅ Label updated to <b>{html.escape(text)}</b>" if ok
                      else "❌ Provider not found."),
            )
            return True

        # wsearch_key
        if len(text) < 10 or " " in text or "\n" in text:
            await bot.send_message(
                chat_id=chat_id,
                text="⚠️ That does not look like an API key. Paste the full key, or send /cancel to abort.",
            )
            return True
        try:
            entry = await wsp.add_provider(state.get("driver", ""), text, mode=state.get("mode"))
        except Exception as e:
            logger.error(f"Add web search provider failed: {e}")
            self._auth_state.pop(user_id, None)
            await bot.send_message(chat_id=chat_id, text=f"❌ Failed to add provider: {str(e)[:200]}")
            return True
        self._auth_state.pop(user_id, None)
        _, active = await wsp.load_providers()
        tail = " It is now the default." if active == entry["key"] else ""
        await bot.send_message(
            chat_id=chat_id, parse_mode="HTML",
            text=(f"✅ <b>{html.escape(entry['label'])}</b> added.{tail}\n"
                  f"Open /search and use 🧪 Test to check the key."),
        )
        logger.info(f"Web search provider added: {entry['key']} ({entry['driver']}) by user {user_id}")
        return True
