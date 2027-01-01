"""Configuration Guide — operational manual for the bot.

Provides a comprehensive reference of all user-facing configuration keys,
organized by use case. Injected into the system prompt so the bot can
advise the owner on config changes with full awareness of impacts.

NOTE: Credential keys (credential.*) and internal counters (update_check.*)
are excluded — they are not user-facing operational configs.
"""

CONFIG_GUIDE = """\
# Configuration Guide

Use `update_config(action='list')` to see current values.
Use `update_config(action='set', key='...', value='...')` to change.
Always inform the owner of **both positive and negative impacts** before changing a config.

## Memory System

### Recall & Importance
| Key | Default | Type |
|-----|---------|------|
| `memory.recall_limit` | `5` | integer |
| `memory.max_importance` | `1.0` | float |
| `memory.similarity_threshold` | `0.85` | float |
| `memory.conflict_threshold` | `0.70` | float |

- `recall_limit` — max memories injected into context per message.
- `max_importance` — ceiling for importance scores (0.0–1.0).
- `similarity_threshold` — cosine similarity >= this = duplicate, skip storage. Lower = more aggressive dedup.
- `conflict_threshold` — cosine similarity between two memories >= this = same topic. At recall, same-category memories this close but with different content are flagged AUTHORITATIVE / CONFLICTED (nothing is overwritten). Lower = wider conflict detection.
- **Increase recall_limit when**: Bot lacks context, forgets things mentioned recently.
- **Decrease when**: Context window is tight, or too many irrelevant memories appear.
- **Tune similarity thresholds when**: Too many duplicates stored (lower similarity_threshold) or valid updates being skipped (raise conflict_threshold).
- **Warning**: Each recalled memory uses tokens. Setting too high wastes context window.

### Memory Guard
| Key | Default | Type |
|-----|---------|------|
| `memory.guard_enabled` | `true` | boolean |
| `memory.guard_model` | `""` | string (key from /models) |
| `memory.guard_categories` | `["decision", "preference", "lesson", "fact"]` | JSON array |
| `memory.guard_limit` | `5` | integer |
| `memory.guard_min_similarity` | `0.5` | float |
| `memory.guard_timeout` | `30` | integer |

Every final draft is embedded and checked against the closest memories in `guard_categories` that were not already recalled this turn. The default model judges whether the draft conflicts with them (states the opposite, re-opens a settled decision, proposes a rejected action); a conflict triggers a rewrite from the shared `security.rewrite_budget` (see Rule Checker). Fail-open on any error.
- `guard_model` — who judges. Empty = the default model (`provider.active_model`), never a per-chat override. Any key from `/models`; an Ollama entry is called directly on its `base_url`. A key that is missing or cannot be built skips the check (no substitute model).
- Owner switches on/off and picks the judge via `/guard` on Telegram.

### Category Routing
| Key | Default | Type |
|-----|---------|------|
| `memory.category_routes` | `{}` | JSON object |

Maps trigger keywords to target categories. Empty object = disabled (original behaviour).

```json
{
  "pajak, faktur, spt": ["tax", "invoices"],
  "rumah, listrik, pln": ["home"]
}
```

- Keys are comma-separated trigger keywords, matched case-insensitively on word
  boundaries against the user message.
- A route fires: recall searches ONLY that route's categories (union if several fire).
- No route fires: every routed category is excluded, recall searches the rest.
- Categories belonging to no route are the "default" set and are always reachable.
- **Use when**: a large corpus (scripture, case law, docs) crowds out personal
  memories on unrelated topics. Routing keeps the corpus out of context until a
  trigger word appears, and makes recall topically correct.
- **Caveat**: a topical question phrased without any trigger keyword misses its
  corpus. Keep keyword lists generous. The memory_search tool bypasses routing.

## Corpus (Reference Library)

Syne ships with **no corpus**. A corpus is the owner's own reference library (laws, standards, manuals, scripture, books) stored as memory chunks, plus rules in config that tell Syne how its parts refer to each other. All corpus rules live in the database; nothing about a corpus is in the code.

| Key | Default | Type |
|-----|---------|------|
| `kg.ref_sources` | `{}` | JSON object (per memory category) |
| `memory.append_only_categories` | `[]` | JSON array of categories |
| `kg.protected_entity_types` | `[]` | JSON array of entity types |
| `kg.link_predicate_order` | `[]` | JSON array of predicates |
| `kg.part_pattern` | `(bagian i/n)` regex | string (groups i, n) |
| `kg.max_mention_range` | `50` | integer |
| `kg.chunk_link_limit` | `10` | integer (0 = off) |

**How a corpus is built**
1. Put the new category (e.g. `uu`) in `memory.append_only_categories` FIRST, so while the chunks are stored a new chunk that looks similar never overwrites an earlier one (edits go through memory_update).
2. Store the source text as memories, one chunk per memory, in that category. The first line of a chunk is its title; a long section split in parts ends its title with "(bagian i/n)" (see `kg.part_pattern`).
3. Describe the corpus in `kg.ref_sources` (below). Before changing an existing `kg.ref_sources`, copy its value to a backup key (e.g. `kg.ref_sources.bak_<date>`): one wrong pattern makes the next build drop every link of that category.
4. Run `syne memory kg-build` (add `--dry-run` first to see links and rejects). Check first with `shell(command='syne memory kg-build --dry-run', dry_run=true)`. If it is allowed, run it yourself. If it is blocked (unknown binary 'syne'), do not stop silently: tell the owner the build is waiting and give both choices: (a) send `/allowlist add syne memory kg-build` in Telegram, after which you run the build yourself (now and on every later change); this opens only that sub-command, while `/allowlist add syne` alone would open every syne command (restart, stop, update, uninstall, db reset) to the agent, so do not suggest it; or (b) run `syne memory kg-build` on the server themselves (the full command, nothing else needed). Until one is done, the new config has no effect on links. Re-run it after every change to `kg.ref_sources` or new chunks. Index changes reach the chat within an hour, or at once after a restart.

**`kg.ref_sources` entries** (key = memory category):
- **Link target** — a collection of numbered items (unit:item, e.g. law:article, chapter:verse). `target` object:
  - `node_type` — entity type of one item (e.g. `pasal`).
  - `node_format` — item entity name, with `{unit}` and `{item}`.
  - `node_regex` — matches that name in full, group 1 = unit, group 2 = item.
  - `head` — regex on the start of each chunk of this category: groups `unit`, `a1`, optional `a2` (last item), optional `name` (unit name).
  - `mention` — regex that finds references in text: `a1`, optional `a2`, and the unit by number (`snum` / `snum2` / `unit`) or by name (`name`, resolved through the unit names from `head` and `aliases`).
  - `aliases` — `{other name: unit number}`; `normalize` — `articles`, `folds`, `squeeze`, `drop_final_h` for spelling variants of names; `whole_prefix` / `whole_strip` — prefix put back / stripped when a whole entity name is read as one item.
  - `complete: true` — every item exists in the collection, so the citation check rewrites a reply that cites a missing one. Without it a bad reference is only logged.
- **Commentary** — chunks whose title names an item: `title` (regex: `unit`, `a1`, `a2`, `name`), `title_predicate` (relation name, e.g. `explains`), `title_target` (the target category).
- **Citing text** — `mentions: true`: references in the chunk body are linked with `cites`.

Example: a law (category `uu`, chunks starting "UU 27/2022 - Pelindungan Data Pribadi" + newline + "Pasal 1-20"), commentaries titled "Komentar UU 27 Pasal 20", and articles that cite it ("UU No. 27/2022 Pasal 5-7", "UU PDP Pasal 21"):

```json
{
  "uu": {
    "target": {
      "node_type": "pasal",
      "node_format": "UU {unit} Pasal {item}",
      "node_regex": "UU (\\\\d+) Pasal (\\\\d+)",
      "head": "^UU (?P<unit>\\\\d+)/\\\\d{4} - (?P<name>[^\\\\n]+)\\\\n\\\\s*Pasal (?P<a1>\\\\d+)(?:-(?P<a2>\\\\d+))?",
      "mention": "\\\\bUU\\\\s*(?:No\\\\.?\\\\s*)?(?:(?P<snum>\\\\d+)(?:/\\\\d{4})?|(?P<name>[A-Z]{2,6}))\\\\s+Pasal\\\\s*(?P<a1>\\\\d+)(?:\\\\s*-\\\\s*(?P<a2>\\\\d+))?(?!\\\\d)",
      "aliases": {"PDP": 27},
      "complete": true
    }
  },
  "uu_komentar": {
    "title": "^Komentar UU (?P<unit>\\\\d+) Pasal (?P<a1>\\\\d+)(?:-(?P<a2>\\\\d+))?$",
    "title_predicate": "explains",
    "title_target": "uu",
    "mentions": true
  },
  "artikel_hukum": {"mentions": true}
}
```

Then `memory.append_only_categories` = `["uu", "uu_komentar", "artikel_hukum"]`.

**Other keys**
- `kg.protected_entity_types` — extra entity types never pruned when a memory is deleted (chunk and every `node_type` above are always kept).
- `kg.link_predicate_order` — order of `title_predicate`s when recall shows other chunks linked to the same item: after `contains`, before `cites`; unlisted ones last.
- `memory.category_routes` — keyword routing so the corpus is searched only when the question is about it (see Category Routing).
- `kg.part_pattern` — regex (groups `i`, `n`) that finds "(bagian i/n)" / "(part i/n)" in a chunk title. Parts with the same title are linked part i -> part i+1 (`next_part`), and recall shows one document once instead of every part. Change it only when your corpus marks parts another way.
- `kg.max_mention_range` — a cited range longer than this (e.g. "Pasal 1-200") is not linked and the citation check does not check it item by item. Raise it only if long ranges are normal in your corpus.
- `kg.chunk_link_limit` — how many KG lines recall adds per turn from the links of the recalled chunks (chunk -> item -> other chunks). Lower it to save context, 0 turns it off.
- Rejects in `syne memory kg-build --dry-run` show which pattern or alias needs fixing: `no_match` (a target chunk's start does not match `head`, or a chunk title does not match the entry's `title` pattern), `bad_target` (the `target` object is incomplete or a regex is invalid), `unknown_target` (a `title` with several targets and no `title_target`), `no_unit` (no unit number or name), `pattern_no_unit_group` (the `title` pattern has neither a `unit` nor a `name` group: rename the group to `unit`), `unknown_unit` (unit not found, add an alias), `unit_conflict` (name and number point to different units), `item_out_of_range`, `bad_range`, `range_too_long`.

## Session

### History Window
| Key | Default | Type |
|-----|---------|------|
| `session.history_limit` | `50` | integer (messages) |

- `history_limit` — max messages loaded into context per turn. Only the last N messages
  are loaded from DB. If they exceed context, oldest are dropped 4 at a time.
  Nothing is summarized or deleted — older turns stay in the DB and are reachable via
  `history_search` / `history_expand`.
- **Increase when**: the bot loses recent context too often and token budget allows.
- **Decrease when**: requests are slow or too expensive.

### Memory Budget (per turn)
| Key | Default | Type |
|-----|---------|------|
| `memory_budget.mode` | `"log"` | `"log"` or `"enforce"` |
| `memory_budget.x_tokens` | `0` | integer (estimated tokens, 0 = no limit) |
| `memory_budget.r_tokens` | `0` | integer (estimated tokens, 0 = no limit) |
| `memory_budget.m_tokens` | `0` | integer (estimated tokens, 0 = no limit) |

Every turn stores `metadata.turn_stats` on the final assistant row and logs one
`TURN-STATS` line: estimated S/X/R/M/W sizes, provider usage per model call
(input, cache read/write, output), tool rounds, latency, and budget violations.
Judge calls of the rule checker and memory guard are recorded apart (turn_stats v2):
`judge_calls` (phase rule_check / memory_guard_judge, attempt, tokens, latency),
`judge_usage` totals and `latency.judge`. `usage` stays the main model only.
- **X** = session window, **R** = memories + cross-session history + knowledge graph,
  **M** = `history_search` / `history_expand` results of the turn. S (system) and W
  (other working messages) are measured but not budgeted.
- Budgets are checked on EVERY model call, tool rounds included.
- `log` — record violations only. `enforce` — X drops the oldest messages in one chunk
  down to 70% of its budget; R drops its weakest items (graph, then history, then
  memories); M skips a history result whole with a notice. Nothing is ever cut mid-text.
- **Set budgets when**: enough `turn_stats` data exists to see real X/R/M sizes. Then
  switch to `enforce`.

### Thinking Budget
| Key | Default | Type |
|-----|---------|------|
| `session.thinking_budget` | `null` | integer or null |

Global fallback for extended thinking/reasoning. Per-model `thinking_budget` in `provider.models`
takes priority — this only applies when the per-model value is null.
- `null` — use model's default behavior.
- `0` — disable thinking entirely (fastest, cheapest).
- `1024`-`24576` — thinking token budget (low to max).
- **Increase when**: Complex reasoning tasks, math, code, multi-step analysis.
- **Decrease when**: Simple conversations, cost reduction, faster responses.
- **Warning**: Higher budgets significantly increase token usage and response time.
  Not all models support thinking budgets — ignored by models without this feature.

## Time & Date Formatting

| Key | Default | Type |
|-----|---------|------|
| `time.locale` | `"id"` | string |
| `time.format.full` | `"{day_name}, {date} {time}"` | string |

Controls how the runtime time context is formatted when injected into conversations.
- `time.locale` affects day/month names (currently `id` and `en`).
- `time.format.full` is the one template actually injected. It uses Python `str.format`
  with fields: `{day_name}`, `{date}`, `{time}`, `{year}`, `{month}`, `{day}`, `{hour}`, `{minute}`, `{second}`.
- **Warning**: Invalid templates fall back to ISO/full string.

## System Timezone

| Key | Default | Type |
|-----|---------|------|
| `system.timezone` | `"UTC"` | string (IANA timezone) |

Controls what timezone the agent uses for:
- Time context injected into conversations (ground truth for LLM)
- Cron schedule interpretation ("0 9 * * *" = 9 AM in this timezone)

Examples: `"Asia/Jakarta"`, `"America/New_York"`, `"Europe/London"`, `"UTC"`
- **Change when**: Bot operator is not in UTC and wants local time awareness.
- **Warning**: Changing timezone does NOT retroactively adjust existing scheduled tasks'
  `next_run` values. Existing cron tasks will pick up the new timezone on their next
  recalculation (after the current `next_run` fires).

## Rate Limiting

| Key | Default | Type |
|-----|---------|------|
| `ratelimit.max_requests` | `4` | integer |
| `ratelimit.window_seconds` | `60` | integer |
| `ratelimit.owner_exempt` | `true` | boolean |

Prevents users from flooding the bot.
- **Increase max_requests when**: Users complain about being rate-limited in normal use.
- **Decrease when**: Bot is being abused or API costs are too high.
- **owner_exempt** — when `true`, owner is never rate-limited. Disable only if owner
  wants to test rate limiting behavior on themselves.
- **Warning**: Setting too high removes abuse protection. Setting too low frustrates users.

## Telegram Channel

### DM Policy
| Key | Default | Type |
|-----|---------|------|
| `telegram.dm_policy` | `"approval"` | string |
| `members.idle_revoke_days` | `60` | int — daily auto-Delete of members with no DM for N days (Telegram, Discord, WhatsApp DM allowlist); owner/family/groups never; history kept; 0 disables |

Controls who can DM the bot.
- `"approval"` — new users must be approved by owner before they can chat.
- `"open"` — anyone can DM the bot immediately.
- **Use "approval" when**: Bot is private/personal, owner wants to vet users.
- **Use "open" when**: Bot is a public service, open to all.
- **Warning**: "open" combined with permissive tool permissions could allow strangers
  to use expensive abilities. Review ability permissions before switching to open.

### Group Policy
| Key | Default | Type |
|-----|---------|------|
| `telegram.group_policy` | `"allowlist"` | string |

Controls which groups the bot responds in.
- `"allowlist"` — only responds in registered groups.
- `"open"` — responds in any group it's added to.
- **Warning**: "open" means anyone who adds the bot to a group gets access.
  Combined with public tool permissions, this could be a security risk.

### Mention & Trigger
| Key | Default | Type |
|-----|---------|------|
| `telegram.require_mention` | `true` | boolean |
| `telegram.bot_trigger_name` | `null` | string or null |

- `require_mention` — whether bot requires @mention or reply to respond in groups.
  `true` recommended for busy groups; `false` makes bot respond to every message.
- `bot_trigger_name` — custom name that triggers the bot (e.g., "Syne", "hey bot").
  `null` = auto-reads from `identity.name`. Set this if the bot should respond to a
  different name than its identity name.
- **Warning**: Disabling require_mention in active groups will cause the bot to respond
  to every message, which is expensive and potentially annoying.

## Family Directory

| Key | Default | Type |
|-----|---------|------|
| `family.directory` | not set | JSON list, one entry per person |

Who the owner and their family are, across platforms. Used for:
- **Relays** — owner/family sessions see the names -> chat_id list, so
  "kirim ke Bunli" becomes one `send_message` call.
- **Knowledge graph** — one shared person entity per entry, anchored to its
  account ids (`kg_entity_accounts`). Every name of the entry finds it; a
  message from any of its accounts is known to come from that person.

Entry fields:
- `names` — list of names and nicknames; the first is the name the graph uses.
- `chat_id` — the main account id; `platform` — its platform (default `telegram`).
- `access` — `"owner"` or `"family"` (optional; the owner entry is also found
  from the owner's accounts).
- `accounts` — more accounts of the same person: `[{"platform": "whatsapp",
  "chat_id": "628..."}]`. WhatsApp: the number, with or without
  `@s.whatsapp.net`. Discord: the user id.

Example:
```json
[{"names": ["Riyo", "Riyogarta", "Yahyo"], "access": "owner",
  "chat_id": "111111111", "platform": "telegram",
  "accounts": [{"platform": "whatsapp", "chat_id": "6281200000001"}]},
 {"names": ["Yuli", "Bunli"], "access": "family", "chat_id": "222222222",
  "accounts": [{"platform": "whatsapp", "chat_id": "6281200000002"}]}]
```

When it is needed:
- **Not needed**: the owner's accounts on every platform are one person on
  their own; a family member with one account is one person on their own.
- **Needed**: a family member on more than one platform (without an entry
  each account is a separate person), and nicknames that are on no profile.
- Syne tells the owner on Telegram, once, when a family account is in no
  entry and shares a name with another person.
- A name in two entries belongs to neither: give each entry names of its own.

How to change: `update_config(action='get', key='family.directory')`, edit
the list, then `update_config(action='set', key='family.directory', value=<whole list>)`.
`set` replaces the whole list, so always write it back complete.

## Execution & Tools

### Exec Limits
| Key | Default | Type |
|-----|---------|------|
| `exec.timeout_max` | `300` | integer (seconds) |
| `exec.output_max_chars` | `4000` | integer |

Safety limits for the `exec` tool (shell command execution).
- **Increase timeout when**: Running long tasks (compilation, large file processing).
- **Decrease timeout when**: Want faster failure for stuck commands.
- **Increase output_max_chars when**: Commands produce large output that gets truncated.
- **Warning**: Very high timeouts could let a runaway process block the bot for minutes.
  The exec tool is owner-only (permission 700) so this is a self-imposed risk.

### Web Tools
| Key | Default | Type |
|-----|---------|------|
| `web_search.providers` | `[]` | list (managed via /search) |
| `web_search.active` | `""` | string (key of the default provider) |
| `fetch_url.timeout` | `15` | integer (seconds) |

- `web_search.providers` — Web search providers, managed by the owner via the Telegram
  /search command (add, set default, test, rename, delete). Drivers: Tavily, Brave,
  SerpApi (Google Search engine), Exa AI (mode auto/lite/deep-lite/deep).
  Each API key lives in its own `credential.web_search_<key>` row.
  List order = creation order = fallback order: the default provider is tried first,
  then the others in list order. Empty list = web search disabled.
- `web_search.active` — key of the default provider.
- `web_search.api_key` / `web_search.driver` — legacy single-key settings. A non-empty
  legacy key is carried over once as the first provider, then cleared.
- `fetch_url.timeout` — HTTP request timeout for the `fetch_url` tool.
- **Increase timeout when**: Fetching from slow servers or large pages.
- **Warning**: High timeouts delay bot responses while waiting for external servers.

### File Operations
| Key | Default | Type |
|-----|---------|------|
| `file_ops.max_read_size` | `102400` | integer (bytes) |

Maximum file size the bot can read via the `read_file` tool (default 100KB).
- **Increase when**: Owner needs the bot to read larger files (logs, data files).
- **Decrease when**: Want to limit memory usage from large file reads.
- **Warning**: Very large values may cause context window overflow or slow responses.

### Voice / Speech-to-Text
| Key | Default | Type |
|-----|---------|------|
| `voice.stt_provider` | `"groq"` | string |
| `voice.stt_model` | `"whisper-large-v3"` | string |

Controls how voice messages are transcribed.
- `"groq"` — fast, free-tier available via Groq Cloud. Requires `credential.groq_api_key`.
- `stt_model` — Whisper model variant to use.
- **Change when**: Current provider is down, or want to use a different transcription service.
- **Warning**: Requires a valid API key for the chosen provider.

## Security & Consent

### Consent Gate (op=x actions)
| Key | Default | Type |
|-----|---------|------|
| `security.consent_enabled` | `true` | boolean |
| `security.consent_ttl_seconds` | `600` | integer (seconds) |
| `security.consent_mode` | `"sliding"` | string |

Replaces the old session-taint exec lock. When ON, high-risk (op=x) tool calls
(exec, send_*, spawn_subagent, whatsapp, image_gen) ask for one-time confirmation,
bound to the specific action (op+target+content) and reusable within the TTL.
- `consent_enabled` — master switch. `false` = no confirmation prompts (behavior
  as if gate absent). Set false temporarily to test wiring side-by-side.
- `consent_ttl_seconds` — grant lifetime. Identical repeats within this window skip re-prompt.
- `consent_mode` — `"sliding"` (reuse refreshes clock) or `"fixed"` (expires from grant time).
- **Warning**: grants are same-actor + in-memory; a restart clears all (fail-safe).

### Rule Checker
| Key | Default | Type |
|-----|---------|------|
| `security.rule_checker_enabled` | `true` | boolean |
| `security.rule_checker_driver` | `"provider"` | string (always `provider`) |
| `security.rule_checker_model` | `""` | string (key from /models) |
| `security.rule_checker_timeout` | `120` | integer (seconds, 5-120) |
| `security.rewrite_budget` | `10` | integer (0-20) |
| `security.keep_rejected_drafts` | `false` | boolean |
| `security.source_reuse_minutes` | `720` | integer (minutes, 0-10080) |
| `security.judge_context_chars` | `20000` | integer (characters, 0-100000) |

Every final reply is judged against the hard rules before it is sent; a violation triggers a rewrite.
- `rewrite_budget` — rewrites per reply, shared by the rule checker and the memory guard. Every rewrite goes back to the rule checker, then the guard. When it runs out the last draft is sent with a warning tag. The loop also stops early when a rewrite fails again on a rule, memory or citation that failed the round before (outcome `repeated`): a violation in an action already taken cannot be rewritten away. Usage per reply: `messages.metadata->'turn_stats'->'rewrites'` (budget, used, triggers, outcome).
- `keep_rejected_drafts` — when true, every rejected draft is kept in `messages.metadata->'turn_stats'->'rewrites'->'rejected'` of the sent reply (round, phase, what, note = the correction, draft), to judge later whether the writer broke a rule or the judge was too strict. Off by default; the owner switches it with `/drafts`.
- `judge_context_chars` — the earlier conversation of the chat (user and assistant messages, newest first) that the rule checker and the memory guard get, so a short reply ("yes", "the second one") or a reference to what was said before can be judged. A message that no longer fits whole keeps its head and tail. A fact that appears only in an earlier assistant message is not evidence; the guard treats the owner's own words there as newer than the stored memories. 0 = off. The draft and the last user message are judged up to 30000 characters each.
- `source_reuse_minutes` — tool calls from earlier turns of the same chat within this many minutes are shown to the rule checker (name, URL host or query, status, time; never the result text). A fact or date from such a source counts as verified without opening it again; a value of any kind (price, rate, score, count, percentage, statistic) still needs a call in the current turn. 0 = off. Default 720 (12 hours).
- Chess (`/chess`, owner): `chess.opponent` = `"off"` (default), `"model"` (the chat model picks from the legal moves the ability lists) `"stockfish"` (the binary on the server, not installed by Syne: `sudo apt install stockfish`) or `"maia"` (Maia-3, a human-like engine that plays the moves Lichess players of a rating play; installed from /chess by `syne/abilities/chess_install_maia.sh` into `~/.syne-maia`, about 1.1 GB, no sudo; picking Maia in /chess offers the install when it is missing); `chess.maia_elo` = Maia's default Elo (default 1500, 800-2400; Lichess ratings, not comparable with Stockfish's Elo); `chess.level` = Stockfish level 1-20 (default 5): level 1-19 = Elo 1350-3150, +100 per level (UCI_LimitStrength + UCI_Elo, Stockfish's engine calibration, not a human site rating), 20 = full strength; one second per move. `chess.analysis` = analysis and comment after every move (default false; it needs Stockfish, so /chess turns it on only when Stockfish is installed). An Elo asked without naming an opponent follows the default: Stockfish plays any Elo, Maia up to 2400 (above it the user is offered Stockfish), the chat model has no Elo (the owner is told to change the default). `chess.undo` = the user may take back moves on request (default false). `chess.advice` = before the user moves, the engine's best move for them, a blue arrow on the board (default false; needs Stockfish, so /chess turns it on only when Stockfish is installed). Analysis judges moves already played; advice is apart from it. It is the default for new games: a player may ask for advice (or none) in one game, kept in chess_games.advice. Engine resources (not in the /chess menu): `chess.judge_depth` = depth for judging the user's move and for analyse, the same at every level (default 18, 8-30); `chess.threads` = 0 auto (half the cores, at most 4) or 1-64; `chess.hash_mb` = 128 (16-4096); `chess.max_time` = seconds per move at level 20 (default 3, 0.5-30), levels 1-19 use 1 s. Model, Stockfish or Maia enables the `chess` ability, off disables it.
- `rule_checker_driver` — always `"provider"`: a model from `/models` (below). The Ollama evaluator option was removed in 1.24.93.
- `rule_checker_model` — used with `"provider"`. Empty = the default model (`provider.active_model`), never a per-chat override. Any key from `/models`; an Ollama entry is called directly on its `base_url`. A key that is missing or cannot be built is not replaced: the check fails open and the reply carries the "Rule checker unavailable" warning.
- Owner picks Off / Default / any `/models` entry via `/checker`; `/checker timeout <sec>` sets the timeout.

### Citation Check
Runs before the rule checker in every round, no LLM. On by default; the owner switches it with `/citation` (`citation.enabled`, for evaluation runs only). References in the draft that match a link target's mention pattern in `kg.ref_sources` are checked against the KG: the unit exists, the item or range is in bounds, the item's node exists. A target is complete with `"complete": true` in its `target` object (nothing is complete by default); a bad reference there triggers a rewrite from `security.rewrite_budget`, and when the budget is spent it is tagged `[unverified]` in the reply. In other targets it is only logged as unknown. References inside backticks are ignored. The verdict is in `turn_stats.rewrites.citation`. Not checked: quoted text, validity in time, interpretation.

## Sub-Agents

| Key | Default | Type |
|-----|---------|------|
| `subagents.enabled` | `true` | boolean |
| `subagents.max_concurrent` | `2` | integer |
| `subagents.timeout_seconds` | `172800` | integer (48 hours) |

Controls background task delegation.
- **Disable when**: Not using sub-agents, want to save resources.
- **Increase max_concurrent when**: Multiple background tasks needed simultaneously.
- **Decrease timeout when**: Sub-agents should fail faster if stuck.
- **Warning**: Each sub-agent uses its own LLM calls. More concurrent = more API cost.

## Scheduler

| Key | Default | Type |
|-----|---------|------|
| `scheduler.misfire_grace_seconds` | `300` | integer |

Grace period for scheduled tasks that run late (e.g., bot was offline).
- **Increase when**: Bot may be offline for extended periods but tasks should still run.
- **Decrease when**: Time-sensitive tasks should be skipped if late.
- **Warning**: A large grace period means old tasks execute when the bot comes back online,
  which might surprise the user if the context has changed.

## Provider & Model

**All `provider.*` keys (and `credential.*`) are read-only for `update_config`** — a `set`
is rejected. Model switching and registry edits are done by the owner via `/models`
(Telegram) or `syne config set` on the server. Explain the change; don't attempt it.

### Active Models
| Key | Default | Type |
|-----|---------|------|
| `provider.active_model` | *(set during init)* | string |
| `provider.active_embedding` | `"together-bge"` | string |

Active chat and embedding models. These reference keys in `provider.models` and
`provider.embedding_models` registries.
- **Change chat model when**: Owner wants different quality/cost tradeoff, or current model
  has issues (rate limits, downtime).
- **Change embedding model when**: Switching embedding providers. **CRITICAL**: existing
  rows are NOT re-embedded (owner decision): old vectors stay, and a successful switch
  records its date in `embedding.era_start`; a re-embed, if ever wanted, only takes
  rows created before that date. Same dimension: switched as is. Different dimension: refused while memory vectors of the old
  dimension exist (empty columns are switched) — memories are never deleted, and
  vectors of different dimensions cannot be mixed. When only chat history holds
  them, /embedding offers "Clear history vectors and switch": messages are kept,
  old ones stay findable by keyword only, new ones are embedded with the new model.
- **Warning**: Changing models mid-conversation does not affect existing sessions —
  only new sessions use the new model.

### Model Registries
| Key | Type |
|-----|------|
| `provider.models` | JSON array |
| `provider.embedding_models` | JSON array |

Full model registries. Each entry contains: key, label, driver, model_id, auth, context_window,
params (temperature, max_tokens, thinking_budget, top_p, top_k, frequency_penalty, presence_penalty,
effort), and reasoning_visible, plus an optional `capabilities` object.
- `params.effort` (Anthropic adaptive models only): low | medium | high | xhigh | max, or absent = the model's own default (medium on Opus 5.5). How much the model thinks; thinking counts against `max_tokens`, so a long task at high effort can use the whole output limit. Set via /models → model → 🎚 Effort. Sub-agents use the settings of the chat that spawned them.
- `capabilities` overrides what the driver would otherwise guess from the model name: `thinking_mode` (adaptive | budget | level | effort | none), `api_mode` (responses | chat, OpenAI only), `reserved_output_tokens` (positive int), `vision` (bool). Missing/null = auto-detect. Edit via /models → model → 🧩 Capabilities. Lets a new model (GPT-7, Claude 6, Gemini 5, ...) work without a code change when name detection guesses wrong.
- Managed via `/model` and `/embedding` commands — avoid editing raw JSON directly.
- An Ollama embedding entry may carry `keep_alive` (default `-1` = keep the model loaded; or seconds, or a duration like `24h`). Syne sends it with every embed request, so no Ollama server setting is needed. A shorter value frees RAM but the model then reloads on the next request, which can take a minute after a reload from disk while the recall embed waits only `embedding.recall_timeout` seconds. Set it with /embedding → model → Keep Alive.
- Each model has its own `thinking_budget` and `reasoning_visible` per-model settings.
- **Warning**: Invalid JSON in these registries will break model selection.

### Legacy Provider Keys
| Key | Default | Type |
|-----|---------|------|
| `provider.primary` | *(written by `syne init`)* | JSON object |
| `provider.chat_model` | *(mirrors the active model_id)* | string |
| `provider.embedding_model` | `"text-embedding-004"` | string |
| `provider.embedding_dimensions` | `768` | integer |

Legacy keys from before the model registry system. Still read as fallback by some components.
- `provider.primary` — provider chosen at `syne init`. Written once and NOT updated by `/model`, so it can differ from the active model. The active model is `provider.active_model` → entry in `provider.models`. Gemini OAuth is no longer available (Google closed all OAuth access).
- `provider.chat_model` / `provider.embedding_model` — model identifiers (superseded by registries).
- `provider.embedding_dimensions` — vector dimensions for embeddings.
- **Do not change directly** — use `/model` and `/embedding` commands instead.

### Claude OAuth Client ID
| Key | Default | Type |
|-----|---------|------|
| `claude.oauth_client_id` | *(built-in)* | string (UUID) |

Overrides the OAuth client_id used for Claude/Anthropic OAuth flows.
- Default uses the built-in client_id — no need to set this unless customizing.
- **Change when**: Owner wants to use a different OAuth client registration.
- **After changing**: must re-authenticate Claude OAuth via `/models` (existing tokens are tied to the old client_id).
- **Warning**: Using Claude OAuth in third-party applications may violate Anthropic's Terms of Service.

### Auth Refresh (Advanced)
| Key | Default | Type |
|-----|---------|------|
| `auth.refresh_buffer_seconds` | `600` | integer (10 min) |
| `auth.refresh_interval_seconds` | `1800` | integer (30 min) |

Controls OAuth token refresh timing.
- `refresh_buffer_seconds` — how early before expiry to refresh tokens (safety margin).
- `refresh_interval_seconds` — how often the background refresh loop runs.
- **Increase buffer when**: Token refresh is failing intermittently (gives more retry time).
- **Decrease interval when**: Tokens expire quickly and need more frequent refresh.
- **Warning**: Setting buffer too low risks token expiry mid-conversation.
  Setting interval too high may miss refresh windows.

## WhatsApp Channel

| Key | Default | Type |
|-----|---------|------|
| `whatsapp.enabled` | `false` | boolean |
| `whatsapp.trigger_name` | `null` | string or null |
| `whatsapp.allowed_chat_jids` | `[]` | JSON array |

WhatsApp is a core channel (`syne/communication/whatsapp.py`), not an ability.
It embeds whatsmeow via neonize in-process — there is no external binary and
no `wacli` any more. Pairing is a one-time QR scan; the QR is written to
`~/.syne/whatsapp_qr.png` and its path logged at WARNING.
- `enabled` — master switch. false = never started, even if a session is
  already paired. Read once at boot, so a change needs a restart.
- `trigger_name` — the name the bot answers to. null falls back to
  `telegram.bot_trigger_name`, then `identity.name`.
- `allowed_chat_jids` — per-entry settings managed by `/wamembers` on
  Telegram: `{"jid", "name", "model", "blocked"}`. `model` null = use the
  globally active model. Unknown senders auto-register here on their first
  triggered message; access level is NOT stored here (a DM takes it from
  `users.access_level`, a group member from `groups.settings['members']`,
  absent meaning "public").
- Reply marker (not a config key): `identity.emoji` three times on its own line, then a
  blank line, at the top of every WhatsApp message Syne sends (replies,
  errors, sub-agent results, send_message), because Syne runs on the owner's
  own number and its replies would otherwise look like the owner typing.
  Change the identity emoji to change it; nothing if that is empty.
- **The trigger word is mandatory**, in groups AND DMs, including from the
  owner. There is deliberately no switch to disable it: a WhatsApp reply comes
  back to us as `from_me`, so an untriggered bot would answer itself.
  Exceptions: a reply (quote) to one of Syne's messages, and the self-chat
  (a paired number's chat with itself, for the owner or any family member
  with their own number), where text and media need no trigger because only
  that person and Syne are there. Syne's own messages in the self-chat are
  dropped by sent id and by the reply marker.
- **Warning**: enabling this means the bot reads and replies in those chats.

There is no config key for the session store, by design. whatsmeow keeps the
device state and the Signal keys in Syne's own PostgreSQL — the DSN is taken
straight from `SYNE_DATABASE_URL`, so one `pg_dump` captures the WhatsApp
pairing along with everything else and there is no second credential to keep
in sync. neonize selects the driver from the string itself (`postgres` prefix
= Postgres, anything else = a SQLite filename), so no extra flag is involved.
Its tables are all prefixed `whatsmeow_*`, cannot collide with Syne's schema,
and are deliberately absent from `schema.sql` and `syne db migrate` because
whatsmeow owns and migrates them itself.
- The password is never logged: the DSN is redacted before it reaches the log,
  and a fixed client id (`uuid="syne"`) is passed so the credential does not
  end up as the client identifier either.
- If the DSN cannot be read, the channel falls back to
  `~/.syne/whatsapp.sqlite3`. It pairs and works identically, it just sits
  outside the main backup.
- **A pairing cannot be migrated between stores.** whatsmeow has no such path,
  so moving from a file to the database (or back) means scanning the QR once
  more.
- **Trade-off**: sharing the database makes PostgreSQL a dependency of
  WhatsApp. With a local file store, a database restart left the WhatsApp
  connection untouched; now it does not. This buys the single-backup property
  and is the accepted cost, not an oversight. Performance is not the reason —
  an in-process SQLite call is cheaper per query than a TCP roundtrip.

## Impact Summary Table

For quick reference when deciding permission level:

| Change | Risk | Reversible |
|--------|------|------------|
| Change chat model | Medium — different response quality | Yes — switch back anytime |
| Change embedding model | High — requires full re-embedding | Yes but slow |
| Change timezone | Low — affects new cron calculations | Yes — switch back anytime |
| Set DM policy to "open" | High — anyone can message the bot | Yes — switch back to "approval" |
| Set group policy to "open" | High — bot responds in any group | Yes — switch back to "allowlist" |
| Disable require_mention | Medium — bot responds to everything in groups | Yes |
| Increase exec timeout | Low — owner-only tool | Yes |
| Disable subagents | Low — just disables feature | Yes |
| Change auth refresh timing | Medium — may cause token expiry | Yes — restore defaults |
"""
