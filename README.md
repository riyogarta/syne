# Syne 🧠

**The self-hosted AI agent that remembers everything, summarizes nothing, and is administered entirely from chat.**

Syne runs on your own server and talks to you on Telegram, WhatsApp, Discord, or the terminal (`syne cli`), all sharing one memory. Everything is stored in your own PostgreSQL. Memory embedding runs locally on Ollama; the chat model uses your own API key or a ChatGPT, Claude or Grok sign-in.

*"I remember, therefore I am"*: named after [Mnemosyne](https://en.wikipedia.org/wiki/Mnemosyne), Greek goddess of memory.

---

## Why Syne

- **Long memory without compaction.** Most agents summarize old conversation once the context window fills up, and whatever the summarizer drops is gone from the model's view. Syne never summarizes. It keeps a lean window of recent messages and retrieves anything older on demand: hybrid search (pgvector cosine + BM25, fused by reciprocal rank) over the full chat archive, then it reads the surrounding turns with an adaptive radius that stops at a topic shift or a long time gap. See [History & Recall](#history--recall--lean-window--semantic-search-over-full-archive-no-compaction).
- **Administered from chat, not SSH.** Database and config backup/restore, chat and embedding models, members per channel, shell allow/deny lists, consent gate, memory guard, KG extraction, rule checker, citation check, updates and restarts are all Telegram commands. See [Telegram Commands](#telegram-commands).
- **Answers grounded in your own sources.** Load reference corpora into memory (scripture, regulations, product documentation). A rule checker scores replies against hard rules and triggers a rewrite on a violation, and a citation check verifies references against the corpus.
- **Safe by default.** Owner / family / public permissions with Linux-style octal per tool, a consent gate for destructive actions, a deterministic shell guard, and self-modification (the agent writing its own abilities) off until the owner turns it on.

## What Syne actually is

A self-hosted agent you chat with on Telegram, WhatsApp, Discord or the CLI, with the same memory on every channel and Telegram as the control panel. It remembers what you tell it to remember, across days, weeks, restarts. Built around:

- **Persistent long-term memory**: hybrid search (pgvector + BM25) plus a knowledge graph for entity-relation queries and links between reference chunks. Nothing is overwritten on store; when two memories disagree, recall marks the one with higher source priority (then the newer one) as authoritative.
- **Memory written only on request**: nothing is captured automatically. A fact enters memory only when you ask Syne to remember it, and similarity dedup skips a near-duplicate of the same category, so memory never fills with copies; everything else is inserted, never overwritten. This governs what enters memory; it is not a guard against the chat model hallucinating at read time.
- **Multi-tier permissions** — owner / family / public with Linux-style 3-digit octal per tool. Public users by default get nothing from memory unless you explicitly open specific categories (Rule 765).
- **Runtime configuration in PostgreSQL** — no `SOUL.md` or `CONFIG.yaml`. Identity, behavior, rules, and config all live in tables, changeable through conversation.
- **Runs local where it can** — Ollama embeddings run on your own server. Chat goes through Anthropic / Google Gemini / Vertex AI / OpenAI / xAI / Together / Groq / any OpenAI-compatible endpoint — with your own API key, or a ChatGPT, Claude or Grok sign-in.

## Advanced capabilities (opt-in)

Beyond the core assistant, Syne ships with optional extensions, most of them abilities in `syne/abilities/`, which can be enabled or disabled per install:

- **Document I/O** — read & create PDF, Word, Excel, PowerPoint
- **Image generation & vision OCR** — any model from `/models` (Vertex, OpenAI, Together, xAI/Grok, ChatGPT sign-in, Gemini, any OpenAI-compatible endpoint; Ollama for vision), picked with `/imagegen` and `/vision`
- **Memory file attachments** — store images, PDFs, voice notes alongside their description; retrieve or re-analyze on demand (up to 50 MB per blob)
- **Voice in & out** — Groq Whisper STT for inbound voice notes, Edge TTS for outbound voice messages
- **WhatsApp & Discord channels** — off by default; the same agent and memory, with Telegram as the control panel (see [Channels](#channels--telegram-whatsapp-discord))
- **Remote nodes** — extend Syne across multiple machines via WebSocket gateway; `syne cli` on a node chats with the server's Syne and runs abilities in your local folder
- **Sub-agents** — spawn background workers for parallel tasks
- **Self-modification** — the LLM can write new abilities (off by default, see [SECURITY.md](SECURITY.md))
- **Maps, screenshots, documents, and more**

These are deliberately separate from the core. The headline use case is chat + memory; everything else is plumbing you can ignore until you need it.

---

## Minimum Requirements

| Requirement | Details |
|-------------|---------|
| **CPU** | 2 vCPU minimum (the installer refuses fewer) |
| **OS** | Linux (Ubuntu 24.04+, Debian 12+ — Python 3.11+ required) — also runs on Windows through WSL2 |
| **Python** | 3.11+ |
| **RAM** | 2 GB minimum (the default embedding model qwen3-embedding:0.6b uses ~700 MB). 4 GB recommended for smooth operation |
| **Storage** | 1 GB base + 0.7–4.7 GB for the embedding model, depending on the tier |
| **Docker** | Required — PostgreSQL 16 + pgvector runs in Docker |
| **Network** | Outbound HTTPS to: LLM provider (Google/OpenAI/Anthropic), Telegram API, WhatsApp / Discord (only if enabled), web search: Tavily, Brave, SerpApi or Exa (optional). Ollama runs locally — no network needed for embedding |

---

## 🚀 Quick Start — One Command

```bash
curl -fsSL https://syne.codes/install.sh | bash
```

Or clone first if you'd rather read the installer before running it:

```bash
git clone https://github.com/riyogarta/syne.git
cd syne
bash install.sh
```

**That's it.** `install.sh` installs what is missing (Python 3.11+, Docker, Ollama) and runs the setup wizard:

1. Choose the chat provider (ChatGPT/Claude/Grok sign-in or an API key)
2. Local embedding model (Ollama), recommended from your CPU and RAM
3. Telegram bot token (checked with Telegram), optional web search
4. Vision and image generation: the chat model handles them itself when it can
5. Database (PostgreSQL + pgvector in Docker) and agent name
6. Systemd service started

> When install finishes, Syne is running. **Message your bot on Telegram right away: the first person to DM it becomes its owner.** Step-by-step details: [INSTALL.md](INSTALL.md).

### Server Tiers

During `syne init`, the installer detects your server's CPU and RAM to recommend the best embedding model (always local, via Ollama). Higher-tier models produce better memory recall quality. Servers below 2 CPU cores or 2 GB RAM are refused.

| Server | CPU | RAM | Embedding |
|--------|-----|-----|-----------|
| Minimal | 2+ core | 2-4 GB | qwen3-embedding:0.6b (1024d) |
| Moderate | 2+ core | 4-8 GB | qwen3-embedding:0.6b (1024d) |
| Strong | 4+ core | 8-16 GB | qwen3-embedding:4b (2560d) |
| Beast | 4+ core | 16+ GB | qwen3-embedding:8b (4096d) |

pgvector builds no HNSW index above 2000 dimensions: with the 4b and 8b models search still works, but scans the whole table.

> **Switching embedding models later** — to a model with the **same vector dimension**, memories are kept: run `syne memory reembed-memory --force` to re-embed every memory row (resumable, HNSW index refreshed automatically) and `syne memory reembed-history` for the messages table. Switching to a **different dimension** is refused while memories hold vectors of the old dimension: Syne never deletes memories to switch models. If only chat history blocks the switch, `/embedding` offers to clear the history vectors after a confirmation (messages are kept and stay findable by keyword). Choose the embedding model with your server's long-term capacity in mind.

### Verify Installation

```bash
syne repair     # Diagnose: DB, chat provider, Telegram, abilities
syne status     # Quick status check
```

---

## No Runtime Config Files — Just Talk

Most agent frameworks require editing `SOUL.md`, `AGENTS.md`, or `CONFIG.yaml` to change behavior. Syne has none of that — all runtime behavior lives in PostgreSQL, and you change it through conversation:

| Traditional File | Syne Equivalent | Just say... |
|------------------|-----------------|-------------|
| `SOUL.md` | `soul` table | *"Be more casual and witty"* |
| `AGENTS.md` | `rules` table | *"Add a rule: never share my location"* |
| `IDENTITY.md` | `identity` table | *"Change your name to Atlas"* |
| `CONFIG.yaml` | `config` table | *"Raise the history window to 80 messages"* |

Fresh install comes with sensible defaults. Override anything through conversation — no SQL, no files.

---

## Memory System

Syne's memory has one guarantee and one design consequence, stated up front so nothing surprises you later:

- **Explicit facts never fade.** Anything you tell Syne to *remember* becomes a memory and stays forever — no cap, no eviction.
- **Everything else stays in chat history.** What you mention in passing is not copied into memory; Syne finds it again with `history_search` / `history_expand`, reading your own words instead of a paraphrase.

**Embedding + knowledge graph** make memories retrievable through both semantic search and entity-relation traversal.

### Memory Flow

```
Chat ──→ "Ingat/Remember"?
          │
          ├─ Yes → memory_store tool → Embed + KG
          │
          └─ No  → nothing copied to memory; the message stays in chat history
                   (searchable via history_search / history_expand)
```

Only explicit commands ("ingat ini", "remember this", "catat", "jangan lupa") store a memory. Memory auto-capture — a small model paraphrasing every message into memory — was removed in v1.22.59: the paraphrases were lossy, added noise to every recall, and duplicated words that were already in the history. The rows it created were archived in v1.22.59 and dropped in v1.22.80.

#### Memory Recall

When the user sends a message (2+ words), Syne retrieves relevant memories:

```
User message (2+ words)
    │
    ├─ Hybrid search — cosine similarity (pgvector) + BM25 keyword score, fused by reciprocal rank
    │
    └─ Knowledge Graph — entities named in the message and in the recalled memories
                         → 1–2 hop relation traversal (kg.graph_hops, default 2)
```

Both results are injected into the conversation context — the LLM sees everything and decides the best answer. Single-word messages ("ok", "ya", "thanks") skip recall entirely.

### Retrieval: Embedding & Knowledge Graph — "How do I find this later?"

Two retrieval systems work together to find relevant memories:

**Hybrid search (embedding + BM25)** — Every memory is converted to a high-dimensional vector and indexed for keywords (BM25). When the user asks a question, the cosine ranking (pgvector) and the keyword ranking are fused by reciprocal rank, so a match by meaning and an exact name or number both count. Keyword category routing (`memory.category_routes`) keeps large reference corpora out of everyday recall unless the message asks for them.

**Knowledge Graph** — A background worker extracts entities (people, places, organizations) and their relationships with an LLM from new memories and chat messages (on by default; model and on/off via `/kgextract`). Every relation keeps its source chunk. When a question mentions a known entity, Syne traverses 1–2 hops of relations to find connected facts.

| Source | How it works | Best for |
|--------|-------------|----------|
| **Hybrid search** | Cosine similarity + BM25, fused by rank | Fuzzy recall ("what do you know about my work?") and exact names or numbers |
| **Knowledge Graph** | Entity lookup → relation traversal | Structured facts ("who is Agha's mother?") |

```
User:  Remember: Alex is married to Sarah. Emma is their daughter.
Syne:  Stored.
       → Graph (added by the KG worker in the background):
                Alex --married_to--> Sarah
                Emma --child_of--> Alex
                Emma --child_of--> Sarah
```

| Embedding Provider | Model | Dimensions | Cost | Requirements |
|--------------------|-------|------------|------|-------------|
| **Ollama** (recommended) | qwen3-embedding:0.6b | 1024 | **$0** | 2+ CPU, 2 GB+ RAM |
| **Ollama** | qwen3-embedding:4b | 2560 | **$0** | 4+ CPU, 8 GB+ RAM |
| **Ollama** | qwen3-embedding:8b | 4096 | **$0** | 4+ CPU, 16 GB+ RAM |
| Google | text-embedding-004 | 768 | ~$0.006/1M tokens | API key |
| Together AI | bge-base-en-v1.5 | 768 | ~$0.008/1M tokens | API key |
| OpenAI | text-embedding-3-small | 1536 | ~$0.02/1M tokens | API key |

**Ollama** is auto-installed during `syne init` — binary, server, and model are all set up automatically. The installer recommends the best model for your hardware (see [Server Tiers](#server-tiers)).

> **Switching embedding providers.** Use `/embedding` in Telegram. Rows embedded before a switch keep the old model's vectors; the switch date is recorded in `embedding.era_start`. With the **same vector dimension** you can re-embed them if you want: `syne memory reembed-memory --force` (every memory row, resumable) and `syne memory reembed-history --all` (the messages table). A **different dimension** is refused while memories hold vectors of the old dimension; see [Server Tiers](#server-tiers).

Besides the LLM extraction, links between reference chunks are built from written references (verse numbers, hadith numbers, chunk order) without a model; every source of a link is kept.

### Draft checks

Before a reply is sent, up to three checks can run on the draft. A failure triggers a rewrite, from a shared budget (`security.rewrite_budget`):

- **Citation check** (`/citation`) — references in the draft (verse or hadith numbers) are checked against the reference links in the knowledge graph (`kg.ref_sources`), without an LLM.
- **Rule checker** (`/checker`) — the draft is scored against the hard rules. `/checker` picks who judges: the default model (fresh-install default) or any `/models` entry, an Ollama entry included.
- **Memory guard** (`/guard`) — the draft is checked against stored decisions, preferences, lessons and facts, so Syne does not contradict what you told it before.

### Memory Types

| Type | Kept | KG | Created by | Example |
|------|------|-----|------------|---------|
| **Memory** | Forever | Yes | Explicit "remember this" command | "Remember: I'm allergic to shellfish" |
| **Conversation history** | Forever — full log retained | No | Every message automatically | Full chat logs in `messages` table, reachable via `history_search` |

### Memory File Attachments

A memory can have a **binary file attached** — image, PDF, document, anything up to 50 MB. The file is stored as a BYTEA blob in the `memory_blobs` table, foreign-keyed to the memory row with `ON DELETE CASCADE`. The text description is embedded for semantic search; the file is preserved as-is for later retrieval.

**Two use cases:**
- **Image memories** — images that cannot be reduced to text. Syne describes the image (via `image_analysis` ability), embeds the description, and stores the original image alongside.
- **Source reference** — when reading a PDF or document, keep the extracted text and the original file; the user can ask for the original back at any time.

**Behavior:**
- **Storage is explicit** — same as `memory_store`. Syne won't auto-attach files. User has to ask: *"simpan beserta filenya"* / *"save with the file"*.
- **Retrieval is explicit** — `memory_search` results show a 📎 marker when attachment exists, but the file is NOT auto-sent. LLM tells the user "this memory has an attachment, want me to show it?". User confirms → Syne fetches the blob and sends.
- **CASCADE on delete** — when a memory is deleted, its attached blob is deleted at the same time via `ON DELETE CASCADE`.

**Tools:**

| Tool | Permission | Purpose |
|---|---|---|
| `memory_store_file` | 0o660 | Store memory + attached file in one call |
| `memory_get_file` | 0o444 | Retrieve attached file, deliver as document to user |
| `memory_analyze_file` | 0o444 | Re-extract content for LLM analysis (PDF → text + vision OCR, Office → text, image → vision). User-triggered only. |
| `memory_search` | 0o444 | Now indicates `📎` + filename/size per result |

**Re-analysis vs Retrieve:**
- `memory_get_file` — sends the file to user as a document. User-facing.
- `memory_analyze_file` — re-reads the file and pipes the extracted content back to the LLM context. LLM-facing. Use when the original description isn't enough (e.g., *"cek tanggal di kontrak yang dulu kusimpan"* → LLM needs to re-read the PDF). Triggered only when the user explicitly asks for re-analysis, not on every recall.

**Limits:** 50 MB per attachment (Telegram Bot API cap). Larger files get a friendly error suggesting `memory_store` (description only) instead.

**Example flow:**

```
You:  [upload kontrak.pdf] simpan beserta filenya, ini kontrak sewa rumah 2026
Syne: Stored (memory #42 with attachment kontrak.pdf, 1.2 MB).

           [3 months later]

You:  Cariin dokumen kontrak rumah
Syne: Ada satu memori dengan lampiran:
      - [fact] Kontrak sewa rumah 2026 📎 kontrak.pdf (1.2 MB)
      Mau saya kirim filenya?

You:  Iya
Syne: [sends kontrak.pdf as document]

           [later that day]

You:  Tanggal mulai sewanya kapan ya? Cek kontraknya
Syne: [calls memory_analyze_file(42)]
      Berdasarkan kontrak (PDF, 5 halaman): tanggal mulai sewa
      adalah 1 Januari 2026, berakhir 31 Desember 2026.
```

### Memory Access Control

Two security rules govern who can access memories:

**Rule 760 — Family Privacy**: All memories are private by default. Only `owner` and `family` access levels can read memories.

**Rule 765 — Public Category Exception**: Specific memory categories can be opened for public access via the `memory.public_categories` config (JSON array).

```
# Example: allow public to search Al-Quran and Hadith memories
Set config memory.public_categories to ["alquran","bukhari","muslim","fiqih"]
```

| Requester | Allowed categories | Rule |
|-----------|-------------------|------|
| **Owner** | All | 760 |
| **Family** | All | 760 |
| **Public** | Only categories in `memory.public_categories` | 765 |

When a public user searches memories, results outside the allowed categories are silently filtered — they appear as if they don't exist.

### History & Recall — Lean Window + Semantic Search Over Full Archive (No Compaction)

Syne loads a **lean window** of recent messages each turn (default: 50 via `session.history_limit`) and reaches beyond it via `history_search` for recall over the entire chat log. There is no compaction — nothing is ever summarized. When the window passes the limit, the oldest messages are dropped in one chunk down to 70% of it (35 of 50), so the cached prompt prefix stays stable.

The 50-message default was chosen after measuring real production sessions: a 1000-message window cost ~316k tokens per request once a session got long (950 messages → 1.21M chars per call). At 50, the same session costs ~17k tokens per request — a ~95% cut with **no data loss**, since the full log stays in the DB and `history_search` can reach any turn on demand.

**Why no compaction — architectural note:**

Compaction is a workaround for a constraint Syne doesn't have. Other assistants use it because they can't reach messages outside their context window — so they must compress old history into a summary and hope the summarizer picks the right details to keep. Syne removes the constraint at its root: every message stays in the DB and `history_search` retrieves specific past turns on demand. That means the raw window doesn't have to be big; a lean window plus reactive semantic retrieval is cheaper AND more faithful than a large window with periodic summarization. Three tradeoffs of the compaction approach that Syne no longer wants:

- **Lossy by design.** A narrative summary can't preserve every detail. The summarizer decides what matters — sometimes it's wrong.
- **Bias injection.** Summaries are LLM-generated text. If the summarizer hallucinates a claim ("we agreed to X"), that claim becomes "background context" for every subsequent turn — the model treats it as fact, not as one model's interpretation of a past exchange.
- **Compounding drift.** Summaries of summaries progressively lose fidelity. Old decisions get restated in the summarizer's preferred framing rather than the owner's own words.

Syne's tradeoff is different: it retains **every message** (content is never summarized; only `/new` in a CLI folder clears that CLI conversation) and provides `history_search` to reach anything outside the lean window. The tools loop is:

```
history_search(query, level=1)    → user messages (ground truth), each hit already
                                    expanded with the surrounding turns (user + assistant,
                                    no tool results), stopping at a topic shift or time gap
    ↓ (not found)
history_search(query, level=2)    → the assistant's own earlier replies (a claim, not a fact)
    ↓ (a block is too short)
history_expand(anchor_ids, ...)   → widen the context around one anchor
    ↓
Syne answers grounded in what actually happened
```

The retrieval is (a) unlimited in reach — the full chat archive is searchable (hybrid: meaning plus keywords), (b) grounded in the owner's literal words (level 1 searches user messages; level 2 searches assistant replies and marks them as the assistant's own claim), (c) scoped by who asks (public: that chat only; owner/family: that chat plus their own DMs), and (d) reactive — search runs only when a specific turn needs it.

**Layers that still apply:**

- `trim_context` — per-turn safety net: if the loaded window still exceeds the context budget, the oldest history messages are dropped until it fits, and the model is told how many were dropped. Non-destructive; nothing leaves the DB.
- `session.history_limit` — the load window itself. 50 default is conservative; raise it (`syne config set session.history_limit 200`) if you want more raw context in the model's window and your token budget allows.

**How this shows up in behavior:**

- Syne can recall specific past turns by paraphrase, not just exact keyword. "What did we decide about the shell guard tier?" reaches the actual decision message, not a summarizer's interpretation of it.
- Old sessions get less confidently-wrong narrative claims. Syne is more likely to say "let me search" (and actually search) than to synthesize from a lossy summary.
- Session token cost scales linearly with `history_limit`, not exponentially with session length. Provider prompt caching (Anthropic, OpenAI, Codex, xAI) absorbs most of the extra tokens.

### Conflict Resolution

Storing never overwrites:

| Similarity to an existing memory (same category) | Action | Example |
|------------|--------|---------|
| ≥ 0.85 (`memory.similarity_threshold`) | **Skip** duplicate | "I live in Jakarta" (already stored) |
| anything else | **Insert** new memory | "I moved to Bandung" is stored next to "lives in Jakarta" |

Contradictions are resolved at recall: when two recalled memories of the same category are ≥ 0.70 similar (`memory.conflict_threshold`), the one with higher source priority, then the newer one, is marked authoritative and the other conflicted; both rows stay. Source priority: `user_confirmed` > `observed` > `system`. Categories in `memory.append_only_categories` (reference corpora) are never changed. Only `memory_update` edits a row in place, and it always asks Yes/No first.

### Managing Memories

```
You:  Remember: I'm allergic to shellfish.
Syne: Stored.

              [3 days later]

You:  Suggest dinner for tonight.
Syne: How about rendang or soto ayam? Avoiding shellfish as noted.

You:  What do you remember about my family?
Syne: You have a partner and a child. You're allergic to shellfish.
      Anything else you'd like me to note?

You:  Forget that I like sushi.
Syne: Delete memory #123 "likes sushi"?  [Yes] [No]
You:  [Yes]
Syne: Removed from memory.
```

Memory recall respects the permission system — only the owner and family-level users can access memories. Public users cannot:

```
Stranger: What do you know about your owner's family?
Syne:     I can't share that. That's private information.
```

Via CLI: `syne memory stats | search | add | delete | prune | reembed-history | reembed-memory | kg-build`

---

## Channels — Telegram, WhatsApp, Discord

Telegram is the primary channel and the control panel: every owner command, approval prompt and menu lives there. WhatsApp and Discord are additional chat surfaces on the **same agent and the same memory** (the CLI on a remote node is a fourth, see [Remote Node](#remote-node)). Both are core channels in `syne/communication/`, both are **off by default**, and neither can grant owner status — ownership is established on Telegram only.

### WhatsApp

Runs in-process through [neonize](https://github.com/krypton-byte/neonize) (the whatsmeow engine, shipped as a prebuilt wheel — no Go toolchain, no external binary). Each paired number runs its own connection (one client per number, managed by the WhatsApp hub); each carries both directions and reconnects on its own.

```bash
syne config set whatsapp.enabled true
syne restart
# First start: the pairing QR is sent to the owner on Telegram (and saved to ~/.syne/whatsapp_qr.png).
# Scan it from WhatsApp → Linked devices → Link a device. That number becomes the owner's primary.
# More numbers (the owner's or a family member's): /wapair on Telegram.
```

- **Session storage** — whatsmeow keeps its device state in Syne's own PostgreSQL (`whatsmeow_*` tables), so `syne backup` covers the pairing too. Paired numbers are listed in `wa_numbers` (one primary per user).
- **Trigger word is mandatory** — in groups *and* DMs, including from the owner. Set it with `whatsapp.trigger_name` (falls back to `telegram.bot_trigger_name`, then the identity name). The one exception: **replying to one of Syne's messages** needs no trigger — the reply itself addresses the bot, and the quoted message is passed along as context. Syne's messages are recognised by id, and after a restart by the reply marker. Also without a trigger: anything you write in your own self-chat (the chat with your own number; for every paired number, so family members with their own number too), and DMs handled by a WA proxy task.
- **Reply marker** — every message Syne sends on WhatsApp starts with a line of the bot's own emoji three times (`identity.emoji`), so its replies are told apart from your own messages. Change the identity emoji to change it.
- **Running on your own numbers** — on every paired number (the owner's or a family member's) the number's user can call the bot too, in groups and in private chats with other people (trigger anywhere in the text). In a private chat the conversation stays the other person's, but the message is attributed to the number's user, with their own access level. Syne recognises its own replies by message id and content, and a brake ignores more than 3 of your triggers per chat per minute.
- **Several Syne numbers** — exactly one number answers a message. In a group: the Syne number whose message was replied to, else the one that wrote there last. A friend who talks to two Syne numbers has two separate conversations.
- **More numbers — `/wapair`** — owner and family pair their own WhatsApp numbers from a Telegram DM, by QR or by an 8-letter pairing code (Syne asks for the number in chat). The menu lists your numbers, sets the primary one and unpairs. A QR or code not used within 3 minutes is cancelled.
- **WA proxy (`wa_proxy` tool)** — owner and family can ask Syne to chat with a WhatsApp number to find something out (start, resume, stop, status, list). Syne writes from the caller's own number, as the caller, without trigger word or reply marker, with a human-like reply delay. Reports go to the caller's Telegram DM; personal details are never given out from stored data: Syne pauses and asks the caller. A task without a reply for 7 days is closed. Family members see only their own tasks.
- **Members** — anyone who addresses the bot by name is registered as `public` on first contact. Manage them with `/wamembers` on Telegram: block, per-entry model override, per-member access level in groups, leave a group. **Revoke access** removes the entry from the allowlist, so it no longer appears in the list.
- **Re-pairing** — WhatsApp logs linked devices out if the primary phone is unused for about 14 days, or when the device is removed from *Linked devices*. Syne tells the number's user on Telegram and marks the number inactive; pair it again with `/wapair`.
- **Outbound limits** — through `send_message`, family members can only reach WhatsApp chats that have already talked to Syne; only the owner can message a new number. Group sends (WhatsApp groups, Discord server channels) are allowed only from scheduled tasks.

### Discord

Runs through [discord.py](https://github.com/Rapptz/discord.py) with a bot account. It requests **no privileged intents**, so Discord only delivers message text when the bot is **mentioned, replied to, or DMed** — Syne structurally cannot read server chatter it was not addressed in, and no Discord app review is needed.

```bash
# 1. Create a bot in the Discord developer portal (Bot → Token) and invite it to your server.
syne config set credential.discord_bot_token <token>
syne config set discord.enabled true
syne restart
```

- **DM approval** — `discord.dm_policy` (default `approval`): the first DM from an unknown user is held and the owner gets **Approve / Reject** buttons on Telegram. Rejected users are stored as blocked.
- **Server approval** — `discord.guild_policy` (default `allowlist`): Syne stays silent in a new server until the owner approves it on Telegram; rejecting makes the bot leave.
- **Members** — `/dcmembers` on Telegram: per-DM and per-server model override, block, and per-member access level inside a server. The list shows active entries only; DM users waiting for approval are hidden until approved. **Revoke access** on a DM user — see [Member lists and Revoke access](#member-lists-and-revoke-access).
- **Mentions are pinned** — replies can never ping `@everyone` or a role.

---

## Remote Node

Syne can run on multiple machines. A **remote node** connects to a Syne server via WebSocket and lets Syne work on your laptop or other machines: shell commands, file read/write, and in a node CLI session every ability (PDF, office, images, writing, ...) runs in your folder there. Abilities that need the server's models or API keys get them through the server (relay); keys never leave the server.

### Setup

On the server: nothing to install. The gateway starts with Syne on port 8765 (`gateway.port`). No domain is required: on a private network or VPN the node uses `ws://<server-ip>:8765` (not encrypted). For an encrypted `wss://` connection over the internet, use a Cloudflare Tunnel to `http://localhost:8765` with `gateway.host` set to `127.0.0.1` (recommended), or a proxied domain with an Origin Certificate and `gateway.port` 8443 — see [INSTALL.md](INSTALL.md#remote-node).

On the remote machine:
```bash
curl -fsSL https://syne.codes/install.sh | bash   # choose 3. Remote node
```

Get the node token from `/nodes` in Telegram (or `syne gateway token <name>` on the server) and enter it with the gateway address. The token works like an API key: it can be shown again and one token can be used on several machines. After setup, the node daemon starts automatically and reconnects on reboot. A new node starts as **public**; set it to owner or family in `/nodes`. Details: [INSTALL.md](INSTALL.md#remote-node).

### How It Works

```
+------------------+        WebSocket        +------------------+
|  Remote Node     | ◄--------------------► |  Syne Server     |
|  (your laptop)   |   persistent conn      |  (cloud VPS)     |
|                  |   auto-reconnect       |                  |
|  syne-node.service|                       |  gateway (built-in)|
|  shell, files,   |                       |  DB, Telegram, LLM|
|  abilities, CLI  |                       |                  |
+------------------+                        +------------------+
```

| Feature | Detail |
|---------|--------|
| **Auto-reconnect** | Exponential backoff (5s → 60s max), survives network changes |
| **Auto-start** | systemd user service with linger, starts on boot |
| **Coexistence** | A machine can be both server and node simultaneously |

### Node CLI Commands

```bash
syne node init           # Connect with a node token
syne node token          # Replace the token and/or gateway address (after New token in /nodes), no reinstall
syne node start          # Start node daemon
syne node stop           # Stop node daemon
syne node restart        # Restart node daemon
syne node status         # Show connection status
syne node unpair         # Remove this machine's setup, stop the node service
syne update              # Update the node (restarts the node service)
syne cli                 # Chat with Syne from this folder (remote mode on a node; --local forces local)

# On the server:
syne gateway token <name>   # New node and its token
syne gateway list | show <id> | revoke <id> | activate <id> | delete <id>
```

### Node CLI

`syne cli` on a node chats with the server's Syne. Each folder has its own conversation, resumed with its history when you open the CLI there. `@file` attaches a file, image, PDF/Office file or folder (suggestions as you type), `!command` runs a command locally and Syne sees its output with your next message, and Up/Down browse your earlier messages. Commands: `/new` (fresh conversation in this folder), `/cd <dir>` (move to another folder and its conversation), `/copy [n]`, `/update` (update Syne on this machine and restart the CLI), `/token`, `/cost`, `/help`, `/exit`. The CLI tells you when a newer Syne is available.

Files Syne makes in a node session are written in the CLI folder; a file of the same name is overwritten (ask Syne for a backup copy first if you need one).

### Telegram remote mode

`/nodes` → a node → **Remote**: your Telegram messages are handled on that machine (shell and files run there) until `/quit`. `/nodes` also sets each node's model, name and level (public/family/owner), shows or renews its token, and revokes, activates or deletes it.

---

## Permission System

Syne uses Linux-style 3-digit octal permissions. Every tool and ability declares its own permission: one digit each for **owner**, **family** and **public**, read exactly like `chmod`. The bits describe what a call may do to memory and database data.

### Access Levels

| Level | Who | Description |
|-------|-----|-------------|
| **owner** | System administrator | Gets the first digit of every permission |
| **family** | Trusted users (household, close friends) | Gets the second digit |
| **public** | Anyone else who messages the bot | Gets the third digit; memory reads are further limited to categories you open (Rule 765) |
| **blocked** | Denied users | Not a digit: refused before any permission is checked |

The first user to DM Syne on Telegram automatically becomes `owner`.

### Member lists and Revoke access

`/telemembers` and `/dcmembers` list **active members only**. Blocked users sit in their own submenu, and users waiting for approval (new, or deleted) are not listed at all; they appear once the owner approves them.

**Revoke access** on a user in `/telemembers` or `/dcmembers` takes access away without erasing anything:

- The user is set back to `public` and marked as pending approval, and disappears from the list.
- Their next DM is held and the owner gets **Approve / Reject** buttons again (unless the DM policy is `open`, in which case they are let back in).
- Chat history and memories are kept. Approving reconnects them, because the user record itself was never removed.
- The owner's access cannot be revoked.

On `/wamembers`, Revoke access only removes the entry from the allowlist.

**Idle members lose access automatically.** Once a day, any Telegram, Discord or WhatsApp DM member who has not messaged Syne for `members.idle_revoke_days` days (default `60`, `0` disables) gets the same Revoke access as above, and the owner receives a summary on Telegram. Owner and family users, blocked entries and groups are never touched. Activity counts DMs and group messages (each group records when a member last wrote), so someone active only in groups is not idle. On WhatsApp this only drops their DM allowlist entry; it does not affect replies in groups.

### Permission Format: `0oOFP`

Each digit is the sum of its bits:

| Bit | Value | Meaning |
|-----|-------|---------|
| `r` | 4 | May use the tool; reads memory / database data |
| `w` | 2 | Writes, changes or deletes memory / database data |
| `x` | 1 | Executes: shell commands, Python, a process the model drives. Only an action that needs `x` goes through the consent gate |
| | 0 | No access at all |

A tool that touches neither memory nor execution (web search, sending a message, making a PDF) needs only `r`: digit 4 means "may use it". Each call needs one bit, declared per action (`TOOL_ACTION_BITS` in `syne/security.py`, `action_bits` on abilities); anything not listed needs `r`.

Not governed by the octal: files on disk (Linux file permissions plus the `file_ops` sandbox decide), and who may *see* certain data (that is a rule, not a bit).

| Permission | Meaning | Example tools |
|------------|---------|---------------|
| `0o444` | Everyone may use / read | web_search, fetch_url, memory_search, history_search |
| `0o440` | Owner + family may use | send_message, send_file, subagent_status |
| `0o400` | Owner only, read | db_query, read_source, file_read |
| `0o660` | Owner + family read and write | memory_store, manage_schedule, wa_proxy |
| `0o600` | Owner only, read and write | memory_delete, update_config, update_soul, manage_user |
| `0o700` | Owner only, read, write and execute (consent gate) | shell, spawn_subagent |

Manage users via conversation: *"Make @alice family"*, *"Remove @bob's access"*

---

## Consent Gate & Shell Guard

Beyond the permission tier (who can invoke), Syne has a **per-action confirmation layer** for destructive tools and a **deterministic parser** for every shell command. Together they make prompt-injection attacks operationally hard: an attacker cannot press a Telegram button, and a hard-denied command never runs even if the model was convinced to try.

### Consent Gate — Per-Action Yes/No

The gate covers three groups of calls:

- tools with the `x` bit (`shell`, `spawn_subagent`, abilities with an `x` action): ask on a tainted turn;
- `file_write`, `send_message`, `update_config`, `update_soul` and `manage_group`: no `x` bit, but also ask on a tainted turn;
- `memory_update`, `memory_delete` and deleting a user: always ask, even on a clean turn and with consent off, because they cannot be undone.

When a call needs consent, the gate:

1. Suspends the call
2. Shows it (the command, the file, or the old and new memory) with inline **Yes** / **No** buttons
3. Runs it only after the person whose conversation it is presses Yes (owner or family; a plain "ya"/"yes" reply also counts)

The gate is skipped on a **clean turn** from a trusted caller (owner or family) — a conscious, direct command doesn't need friction. Exceptions: a shell command the guard marks `CONSENT` and the always-ask tools still ask on a clean turn; sending into the current chat, or from a scheduled task, never asks. A turn is considered *tainted* and re-arms the gate when:

- The message carries an attachment (image / document / uploaded file) or a URL
- A tool that fetches external content ran mid-turn (`web_search`, `fetch_url`, `website_screenshot`, `image_analysis`, `file_read`, `pdf`, `office`)

The Yes button becomes proof of conscious approval that content injected from a web page, an uploaded file, or an image cannot forge — it cannot press a Telegram button. Enforced by code + platform, not by the model's discipline.

**Anti-double-execution**: an approval is single-use. If the model re-sends the exact call it just ran (within 3 minutes), it gets the earlier result back instead of a new run or a new prompt. While one call waits for Yes/No, any other gated call is blocked, so a small edit ("try again with the flag") can't sneak an unapproved second action past.

Toggle globally via `/consent on|off` (owner-only). Off means destructive tools run immediately without asking (except `memory_update`, `memory_delete` and deleting a user, which still ask; `HARD_DENY` still blocks) — meant for headless / trusted-terminal contexts.

### Shell Guard — Deterministic Command Parser

Every shell command from the LLM or a sub-agent, including one that will run on a remote node (the node checks it again), routes through `run_shell()`, which calls `shell_guard.analyze()` for a verdict before any subprocess is spawned. Fixed command lines written into abilities run without the guard.

| Verdict | Meaning |
|---------|---------|
| `ALLOW` | Every segment's binary is on the allowlist and no danger signal → runs directly |
| `CONSENT` | Allowlisted binary but a danger signal (write flag, redirect, pager exec, etc.) → gate fires |
| `HARD_DENY` | A haram pattern (`rm -rf /`, `mkfs`, `curl | sh`, fork bomb), an unknown binary, or a parse failure → never runs, not even the owner can approve |

Non-negotiable properties:

- **Fail-closed** — any parse error / exception / tokenize failure = `HARD_DENY`, never `ALLOW`
- **Default-deny** — unknown binaries never run; the allowlist is the only thing that opens the gate
- **Denylist first** — haram patterns are checked before the allowlist, so a bad entry in the runtime allowlist can't launder a forbidden command
- **Whole-command** — a compound (`cmd1 && cmd2`) is only as safe as its weakest segment (aggregate = strictest)

**Read-only tiering** — routine inspection doesn't gate:

| Binary | ALLOW form | Escalates to CONSENT when |
|---|---|---|
| `git` | `log`, `show`, `status`, `diff`, `branch`/`tag` (listing only), `remote` (show/get-url), `rev-parse/list`, `describe`, `ls-files/tree`, `blame`, `shortlog`, `reflog`, `stash` (list/show), `grep`, `cat-file`, `version` — with no write flags | write flag (`-d/-D/-M/-c/-C/--force`), creating a branch or tag, unknown sub-command, config-injection (`-c ...`), `--output`, `--ext-diff`, output redirect |
| `sed` | no `-i`/`-f`, the script only prints (`p`, `d`, `s///` without `e`/`w` flags, ...) | in-place edit, script file, or a script command that runs or writes (`e`, `w`, `r`, `a`/`i`/`c`, ...) |
| `awk` | no `-i` (inline edit), no `-f` (script file) | inline edit, script file, or a program with `system()`, `getline`, a pipe or an output redirect |
| `pip` | `list`, `show`, `freeze`, `check`, `help`, `config get`, `--version` | `install`, `uninstall`, `download`, `wheel`, `config set/unset` |
| `cat`, `grep`, `head`, `tail`, `wc`, `diff`, `df`, `du`, etc. | Any use | Danger signal (redirect, pager escape) |

**Runtime allowlist/denylist** — owner can promote binaries or add pattern denies via Telegram:

```
/allowlist                            → show current allowlist + candidates
/allowlist add npm                    → promote npm to ALLOW (every sub-command)
/allowlist add syne memory kg-build   → allow only commands starting with these tokens
/allowlist remove foo                 → revoke (give the entry exactly as listed)
/allowlist reject foo                 → drop a candidate (stop proposing it)
/denylist                             → show denies
/denylist add nmap                    → hard-deny a binary
/denylist addpat gnome-keyring        → hard-deny any command containing this text
/denylist rm <entry>                  → remove a deny entry
```

Runtime lists layer over the hardcoded floor — floor is authoritative for security; runtime is the operator's carve-outs.

Prefer the narrowest entry. `/allowlist add syne` lets the agent run every `syne` command, including `restart`, `stop`, `update` and `uninstall`; `/allowlist add syne memory kg-build` lets it run only that one (with any extra arguments, e.g. `--dry-run`), and every other `syne` command stays hard-denied. An entry cannot reopen interpreters or consent-tier binaries or change the built-in rules of git, sed, awk, rg and pip (`/allowlist add` refuses such entries and says why), and danger signals still apply. A binary called with a path outside the system bin directories and Syne's venv (`./syne`, `/tmp/rg`, `~/.local/bin/ls`) is hard-denied unless it is a symlink to a program of the same name there (the `~/.local/bin/syne` symlink is fine); such a symlink is resolved when the command is checked and the command runs that file, so changing the link afterwards has no effect. Otherwise call the program by name.

Shell guard is standalone: no imports from Syne internals, no DB, no network in `analyze()`; its only disk access is resolving the path of a command word. Pure so it can be unit-tested exhaustively. The DB-backed runtime allowlist/denylist is injected as arguments — a DB hiccup fails closed to the floor, never widens the gate.

---

## Core Tools (30 visible to the LLM)

What the LLM sees depends on who is asking: tools whose digit for that level is 0 are left out of the schema, so the owner sees 30, family 18 and public 9. Three more are callable but hidden from the schema: `exec` (deprecated alias of `shell`), `manage_group` and `manage_user`. In groups, owner-only tools are removed for everyone, the owner included. In a remote-node session the node's own tools (`shell`, `file_read`, `file_write`, `read_source`) are offered at every access level that is not blocked, because they run on that machine.

| Tool | Permission | Description |
|------|-----------|-------------|
| `web_search` | 444 | Search the web (Tavily, Brave, SerpApi or Exa; providers and fallback order set via `/search`) |
| `fetch_url` | 444 | Fetch and extract content from URLs (SSRF-hardened, in `_UNTRUSTED_TOOLS` for provenance taint). Replaces the retired `web_fetch` |
| `shell` | 700 | Execute shell commands (routed through shell_guard for parse + consent). Alias: `exec` |
| `db_query` | 400 | Read-only SQL queries (SELECT only, credentials redacted) |
| `file_read` | 400 | Read files in workspace (max 100KB) |
| `file_write` | 400 | Write files (restricted to safe directories) |
| `read_source` | 400 | Read Syne's own source code (for self-healing) |
| `send_message` | 440 | Send messages to any chat |
| `send_file` | 440 | Send files/media to chat |
| `send_voice` | 440 | Text-to-speech voice messages |
| `wa_proxy` | 660 | WhatsApp investigation proxy: chats from the caller's own paired WhatsApp number (owner and family) |
| `send_reaction` | 444 | Emoji reactions on messages |
| `manage_schedule` | 660 | Create/list/delete scheduled tasks |
| `spawn_subagent` | 700 | Spawn background sub-agents |
| `subagent_status` | 440 | Check sub-agent status |
| `node_status` | 400 | List connected remote nodes and their WebSocket status |
| `memory_search` | 444 | Semantic search over memories (Rule 760/765 filters by category) |
| `history_search` | 444 | Search the chat log: level 1 = user messages (default), level 2 = the assistant's earlier replies. Every hit comes back already expanded into a conversation block. Scope follows who is asking |
| `history_expand` | 444 | Widen the context around anchor IDs from `history_search` (user + assistant text, no tool results); only needed when a returned block is too short |
| `history_judge` | 666 | Record whether a `history_search` found what was needed; writes a verdict on the asker's own search log only |
| `memory_store` | 660 | Store new text memory |
| `memory_store_file` | 660 | Store memory + binary file attachment (image, PDF, etc.) |
| `memory_get_file` | 444 | Retrieve a memory's attached file and deliver it as document |
| `memory_analyze_file` | 444 | Re-analyze a memory's attached file (PDF/Office text extract or image vision) — returns content to LLM, not media |
| `memory_update` | 660 | Overwrite an existing memory in place (with old→new diff + 'ya' confirmation) and re-embed. Unlike `memory_store` which appends |
| `memory_delete` | 600 | Delete memories (owner only) |
| `update_config` | 600 | Change runtime configuration |
| `update_ability` | 600 | Enable/disable/create abilities |
| `update_soul` | 600 | Modify personality and behavioral rules |
| `check_auth` | 400 | Check OAuth token status |

`manage_group` and `manage_user` are owner-only tools registered in the engine but **not exposed to the LLM** — group and member changes are more reliable via the `/telemembers`, `/wamembers` and `/dcmembers` Telegram menus. The tools exist for future automation but the model doesn't see them today. Similarly, `exec` is registered as a hidden deprecated alias of `shell` so old habits keep working.

Since v1.18.18, the LLM sees the **full toolset every turn** (subject to the access-level filter). Prior versions filtered tools by regex-matching the user's message, which caused false-negative "I don't have that tool" reports for meta-tools like `update_soul` when users phrased around the trigger keywords. Full-toolset delivery also holds the Anthropic prompt-cache breakpoint on system+tools, so the extra schema tokens are absorbed by the cache after the first turn.

---

## Bundled Abilities

| Ability | Permission | Description | Requires |
|---------|-----------|-------------|----------|
| `image_gen` | 440 | Generate images with a model from `/models` picked via `/imagegen` (Vertex, OpenAI, Together, xAI, ChatGPT sign-in, Gemini API, any OpenAI-compatible endpoint; chat-only models answer with an SVG rendered to PNG) | Credential of the chosen model |
| `image_analysis` | 444 | Analyze and describe images with a model from `/models` picked via `/vision` (any driver that reads images; the chat model itself when it can) | Credential of the chosen model |
| `maps` | 444 | Places, directions, geocoding | Google Maps API key |
| `pdf` | 440 | **Read** PDFs (text + vision OCR for scanned/CAD pages) and **create** PDFs from text or URL | PyMuPDF, reportlab, beautifulsoup4 (auto-installed) |
| `office` | 440 | **Create and read** Microsoft Office documents — Word (.docx), Excel (.xlsx), PowerPoint (.pptx) | python-docx, openpyxl, python-pptx (auto-installed) |
| `website_screenshot` | 440 | Capture website screenshots | Playwright + Chromium (auto-installed) |
| `writing` | 640 | Write or edit text (news, novel, thesis, ...) by a stored writing guide. Owner manages guides (upload a .md in chat), family may use them; result goes out as a file (.md, .docx or .pdf). Pick the model with `/writing` | A model from `/models` |

Each ability manages its own dependencies via `ensure_dependencies()` — external binaries and packages are auto-installed when you enable the ability.

### Document Workflows

The `pdf` and `office` abilities together cover most document workflows. Both **auto-extract content** when a user uploads a file via Telegram — the LLM sees the document content as plain text without needing any tool call.

| Format | Read | Create | Notes |
|---|---|---|---|
| PDF | ✓ | ✓ | Hybrid mode: text + vision OCR for scanned/drawing pages (uses `/vision` provider) |
| DOCX (Word) | ✓ | ✓ | Markdown-style content for create; auto-extracts paragraphs + tables on read |
| XLSX (Excel) | ✓ | ✓ | JSON sheets array for create; renders as markdown table on read |
| PPTX (PowerPoint) | ✓ | ✓ | JSON slides array for create; extracts per-slide text on read |

Examples (LLM-callable):
```
office(action='create_docx', title='Laporan', content='# Ringkasan\n\nIsi paragraf.')
office(action='create_xlsx', sheets='[{"name":"Q1","headers":["Item","Total"],"rows":[["Gaji",10000]]}]')
office(action='create_pptx', title='Proposal', slides='[{"title":"Slide 1","bullets":["A","B"]}]')
pdf(action='make_from_text', title='Doc', text='...')
pdf(action='read_from_url', url='https://example.com/file.pdf')
```

---

## Self-Modification

Syne can create new abilities at runtime — no restart required. Off by default: the owner turns it on with `/createability on` (config `abilities.self_modification_enabled`).

### Flow

```
User: "I wish you could check Bitcoin prices"
    │
    ├─ Syne writes syne/abilities/custom/crypto_price.py
    ├─ Validates syntax, structure, and schema
    ├─ Registers via update_ability (source='self_created')
    ├─ Ability is immediately available
    │
    └─ "Created 'crypto_price' ability. Try: what's BTC now?"
```

### Safety Rules

| Rule | Description |
|------|-------------|
| CAN | Create/edit files in `syne/abilities/custom/` |
| CANNOT | Modify core code (engine, tools, channels, db, llm, security) |
| CANNOT | Modify `syne/db/schema.sql` |
| REPORTS | Core bugs → formats GitHub issue for owner to post |

### Ability Interface

```python
class Ability:
    name: str
    description: str
    version: str
    permission: int = 0o700  # 3-digit octal (owner/family/public)

    async def execute(self, params: dict, context: dict) -> dict: ...
    def get_schema(self) -> dict: ...
    def get_guide(self, enabled: bool, config: dict) -> str: ...
    async def ensure_dependencies(self) -> tuple[bool, str]: ...
```

### Shell Security

The `shell` tool (formerly `exec`) gives Syne shell access on the host system. Every command — from the LLM, from a sub-agent, or from an ability shell-out (LibreOffice conversion, etc.) — routes through a single chokepoint `run_shell()` that calls **shell_guard** for a verdict (see [Consent Gate & Shell Guard](#consent-gate--shell-guard)).

- **Owner-only** (permission 700) — only the owner can trigger the LLM to call `shell`
- **Configurable timeout** — `exec.timeout_max` (default: 300 seconds)
- **Output limit** — `exec.output_max_chars` (default: 4000 chars)
- **Sub-agents** — inherit shell access but gate through shell_guard the same way (v1.18.0 Phase 5 closed the headless bypass); a sub-agent has no human to approve, so any `CONSENT`-tier command in a sub-agent context becomes an effective denial
- **Fail-closed everywhere** — parse errors, tokenize failures, DB hiccups on the allowlist load — every uncertainty resolves to HARD_DENY, never ALLOW
- **rollback.sh** — a terminal-only recovery helper. Hard-denied via `_HARAM_PATTERNS` so no agent path can invoke it; runs only when you type it yourself in a real terminal
- **Your responsibility** — the parser is a defense, not a magic barrier. Review what you approve, especially on production systems

---

## Sub-agents

Syne can spawn isolated background agents for parallel tasks:

```
User: "Write full documentation for the project"
    │
    ├─ Syne spawns sub-agent (background)
    ├─ Main session continues chatting
    └─ Sub-agent completes → results delivered back
```

| Setting | Default | Description |
|---------|---------|-------------|
| `subagents.enabled` | `true` | Master ON/OFF switch |
| `subagents.max_concurrent` | `2` | Max simultaneous sub-agents |
| `subagents.max_rounds` | `100` | Max tool-call rounds per sub-agent |
| `subagents.round_delay` | `2.0` | Seconds between sub-agent rounds |
| `subagents.timeout_seconds` | `172800` (not seeded) | Sub-agent timeout in seconds (48 h) |

Sub-agents inherit abilities and memory access but run in isolated sessions. They cannot spawn other sub-agents or use config/management tools.

---

## Configuration Reference

All configuration lives in the `config` table. Change via conversation or `update_config` tool.

### Provider Settings

| Key | Default | Description |
|-----|---------|-------------|
| `provider.active_model` | *(set during init)* | Active chat model key |
| `provider.active_embedding` | *(set during init)* | Active embedding model key (auto-detected by hardware tier) |

### Memory Settings

| Key | Default | Description |
|-----|---------|-------------|
| `memory.recall_limit` | `5` | Max memories per query |

### Session Settings

| Key | Default | Description |
|-----|---------|-------------|
| `session.history_limit` | `50` | Max messages loaded into context per turn. Full history stays reachable via `history_search` — see [History & Recall](#history--recall--lean-window--semantic-search-over-full-archive-no-compaction). Raise (e.g. `200`) if you want more raw context in the window and your token budget allows. |
| `session.tool_loop_timeout` | `1800` | Tool loop timeout in seconds (30 min default) |

### Claude OAuth (Optional)

| Key | Default | Description |
|-----|---------|-------------|
| `claude.oauth_client_id` | *(built-in)* | Override OAuth client_id for Anthropic Claude |

### Rate Limiting

| Key | Default | Description |
|-----|---------|-------------|
| `ratelimit.max_requests` | `4` | Max requests per user per window |
| `ratelimit.window_seconds` | `60` | Rate limit window |
| `ratelimit.owner_exempt` | `true` | Owner exempt from rate limits |

### Telegram Settings

| Key | Default | Description |
|-----|---------|-------------|
| `telegram.dm_policy` | `"approval"` | DM policy: "approval" or "open" |
| `members.idle_revoke_days` | `60` | Revoke access of members inactive for N days (all platforms, history kept); 0 disables |
| `telegram.group_policy` | `"allowlist"` | Group policy: "allowlist" or "open" |
| `telegram.require_mention` | `true` | Require @mention in groups |

### Exec & Web Settings

| Key | Default | Description |
|-----|---------|-------------|
| `exec.timeout_max` | `300` | Max exec timeout (seconds) |
| `exec.output_max_chars` | `4000` | Max output characters |
| `fetch_url.timeout` | `15` | HTTP fetch timeout (seconds) — used by `fetch_url` |

### Checks & Safety Settings

| Key | Default | Description |
|-----|---------|-------------|
| `security.consent_enabled` | `true` | Consent gate on/off (`/consent`) |
| `security.rule_checker_enabled` | `true` | Rule checker on/off (`/checker`) |
| `security.rewrite_budget` | `10` | Rewrites one reply may use, shared by the checks |
| `memory.guard_enabled` | `true` | Memory guard on/off (`/guard`) |
| `citation.enabled` | `true` | Citation check on/off (`/citation`) |
| `security.keep_rejected_drafts` | `false` | Keep rejected drafts in `turn_stats.rewrites.rejected` (`/drafts`) |
| `chess.opponent` | `"off"` | Chess opponent: `off`, `model`, `stockfish` or `maia` (`/chess`; Stockfish: `sudo apt install stockfish`; Maia-3, human-like, is installed from `/chess` into `~/.syne-maia`, about 1.1 GB, no sudo) |
| `chess.level` | `5` | Stockfish level 1-20: 1-19 = Elo 1350-3150 (+100 per level), 20 = full strength (`/chess`) |
| `chess.maia_elo` | `1500` | Maia's Elo, 800-2400: the Lichess rating whose players it imitates (`/chess`) |
| `chess.analysis` | `false` | Analysis and comment after every move on/off (`/chess`; needs Stockfish) |
| `chess.undo` | `false` | Undo on request on/off (`/chess`) |
| `chess.judge_depth` | `18` | Stockfish depth for judging moves and analyse (8-30) |
| `chess.threads` | `0` | Stockfish threads, 0 = auto (half the cores, max 4) |
| `chess.hash_mb` | `128` | Stockfish hash in MB |
| `chess.max_time` | `3` | Stockfish seconds per move at level 20 (levels 1-19: 1 s) |
| `kg.extract_enabled` | `true` | Background KG extraction on/off (`/kgextract`) |
| `abilities.self_modification_enabled` | `false` | Ability creation by Syne (`/createability`) |

Sub-agent settings are in [Sub-agents](#sub-agents). Every key has a description in the `config` table: `syne config list <prefix>` shows them.

---

## CLI Commands

```bash
# Setup & Running
syne init                  # Interactive setup (fully automated)
syne start                 # Start Telegram agent
syne start --debug         # Start with debug logging
syne cli                   # Interactive CLI chat (resumes per-directory)
syne cli -n                # Start fresh conversation (clear history)
syne cli --yolo            # Skip file write approvals (auto-yes)
syne status                # Show status
syne repair                # Diagnose
syne repair --fix          # Diagnose and auto-fix
syne restart               # Restart agent
syne stop                  # Stop agent
syne reauth                # Re-authenticate the OAuth provider
syne uninstall             # Remove Syne

# Updates
syne update                # Update to latest release (includes restart)
syne updatedev             # Force pull + reinstall (includes restart)

# Database
syne db init               # Initialize schema
syne db migrate            # Apply pending schema migrations
syne db query 'SELECT ...' # Read-only SQL
syne db reset              # Reset database (destructive!)

# Identity
syne identity              # View identity
syne identity name "Syne"  # Set identity value
syne prompt                # Show system prompt

# Memory
syne memory stats                    # Memory statistics
syne memory search "query"           # Semantic search
syne memory add "info"               # Manually add memory
syne memory delete <id>              # Delete a memory by id
syne memory prune '%pattern%'        # Bulk-delete matching ILIKE pattern (with preview + confirm)
syne memory reembed-history          # Backfill embeddings for user and assistant messages (--role, --all, --newest-first, --from-id; resumable)
syne memory reembed-memory [-f]      # Backfill (or --force re-embed) rows in the memory table — use after switching to a same-dimension embedding model
syne memory kg-build [-c category]   # Build reference links in the KG (--dry-run, --prune)
syne bm25 rebuild                    # Rebuild the BM25 keyword index

# Users
syne user delete <platform_id>       # Delete a user: DM history, schedules, group entries (memories stay)

# Config
syne config                          # List all config keys
syne config list [prefix]            # Filter list by prefix
syne config get <key>                # Print a single value
syne config set <key> <value>        # Upsert (value auto-parsed: bool/int/JSON/str)
syne config delete <key>             # Remove a key

# Backup & Restore
syne backup                          # Backup database (bzip2 -9, .sql.bz2; older .sql.gz still restorable)
syne restore [file]                  # Restore from backup (--list, -y)
syne config backup                   # Snapshot config only (models, credentials, per-user model overrides)
syne config restore [file]           # Restore a config snapshot — memories and chat history untouched (no file → list)
```

Config snapshots (`syne config backup` or `/backupconf` on Telegram) live in `~/syne/backup/config/` (mode 0600 — they hold credentials). Besides manual ones, Syne takes one automatically at every start and before any tool-driven config change, skipping it when nothing changed. Like `syne backup`, only the newest 10 are kept — counted separately for manual and automatic snapshots, so automatic ones never push out a manual backup. `syne config restore` (or `/restoreconf` on Telegram) shows what will change, saves the current config first, then writes the snapshot back; run `syne restart` afterwards. The `update_config` tool cannot write `provider.*` or `credential.*` — model and credential changes go through `/models` or `syne config set`.

---

## Telegram Commands

| Command | Description | Access |
|---------|-------------|--------|
| `/start` | Welcome message | All |
| `/help` | Available commands | All |
| `/version` | Agent version | All |
| `/status` | Agent status | All |
| `/memory` | Memory statistics | All |
| `/identity` | Agent identity | All |
| `/consent [on/off]` | Toggle consent gate for destructive tools | Owner |
| `/reset` | Clear your consent grants (the next gated call asks again) | Owner |
| `/allowlist` | Manage shell_guard runtime allowlist (add/remove a binary, or a binary + sub-command such as `syne memory kg-build`) | Owner |
| `/denylist` | Manage shell_guard runtime denylist (binaries + patterns) | Owner |
| `/models` | Manage LLM models (thinking, reasoning, context, params) | Owner |
| `/embedding` | Manage embedding models | Owner |
| `/vision` | Manage vision provider (for OCR / image analysis). Any /models entry (Claude, ChatGPT/Codex, Grok, Gemini, OpenAI-compatible, Ollama, ...); the chat model can stay different. A model that cannot read images shows its own API error. Picking the chat model itself sends images to it directly | Owner |
| `/imagegen` | Manage image generation provider. Any /models entry (Together, OpenAI, Vertex/Gemini, ChatGPT/Codex, Grok, OpenAI-compatible, ...); chat-only models (Claude, Ollama, ...) draw SVG, rendered to PNG; a model that cannot make images shows its own error | Owner |
| `/checker` | Rule checker: off, default model, or any /models entry (incl. Ollama); `timeout <sec>` | Owner |
| `/guard` | Memory guard: off, default model, or any /models entry (incl. Ollama) | Owner |
| `/citation` | Citation check on/off | Owner |
| `/drafts` | Keep rejected drafts with the sent reply, on/off | Owner |
| `/kgextract` | KG extraction: off, default model, or any /models entry | Owner |
| `/search` | Web search providers (Tavily, Brave, SerpApi, Exa) and their order | Owner |
| `/writing` | Model used by the writing ability | Owner |
| `/createability` | Ability creation by Syne on/off (off by default) | Owner |
| `/browse` | Browse directories (share session with CLI) | Owner |
| `/telemembers` | Manage Telegram users & groups (active members only) | Owner |
| `/wamembers` | Manage WhatsApp members, groups & model overrides | Owner |
| `/dcmembers` | Manage Discord users, servers & model overrides (active members only) | Owner |
| `/wapair` | Pair, list, set primary or unpair your own WhatsApp numbers (DM) | Owner, Family |
| `/backup` | Backup database | Owner |
| `/restore` | Restore database from backup | Owner |
| `/backupconf` | Back up config only (models, credentials, per-user model overrides) | Owner |
| `/restoreconf` | Restore a config backup — shows the changes first, memories untouched | Owner |
| `/nodes` | Manage remote nodes | Owner |
| `/update` | Update Syne to latest version | Owner |
| `/quit` | Leave remote-node mode | Owner |
| `/cancel` | Cancel the running turn, a pending login, or running sub-agents | All |
| `/restart` | Restart agent | Owner |
| `/restartollama` | Restart Ollama, pull the embedding model if missing, test one embed | Owner |

---

## Architecture

```
+------------------------------------------------------------+
|                       SYNE AGENT                           |
|                                                            |
|  +------------------------------------------------------+  |
|  |                 CORE (Protected)                     |  |
|  |                                                      |  |
|  |  [Chat]  [Memory]  [History]  [Channels]    [Sub]    |  |
|  |  (LLM)   (hybrid)  (search)   TG·WA·DC·CLI  agent    |  |
|  |                                                      |  |
|  |  [Graph]  [Gateway]  [Checks]                        |  |
|  |  (KG)     (nodes)    rule checker · memory guard ·   |  |
|  |                      citation check                  |  |
|  |                                                      |  |
|  |  Core Tools (30):                                    |  |
|  |  shell · db_query · memory · history · web · files   |  |
|  |  config · send · schedule · reactions · voice ·      |  |
|  |  subagent · node · wa_proxy                          |  |
|  +------------------------------------------------------+  |
|                                                            |
|  +------------------------------------------------------+  |
|  |              ABILITIES (Pluggable)                   |  |
|  |                                                      |  |
|  |  [image_gen]  [image_analysis]  [maps]  [pdf]        |  |
|  |  [office]  [website_screenshot]  [writing]           |  |
|  |  [custom...]                                         |  |
|  |                                                      |  |
|  |  Self-Created: Syne adds new abilities at runtime    |  |
|  +------------------------------------------------------+  |
|                                                            |
|  +------------------------------------------------------+  |
|  |              PERMISSION LAYER                        |  |
|  |  Linux-style 3-digit octal: owner/family/public      |  |
|  |  Every tool and ability has its own permission       |  |
|  +------------------------------------------------------+  |
|                                                            |
|  +------------------------------------------------------+  |
|  |          CONSENT GATE  +  SHELL GUARD                |  |
|  |  Provenance-aware Yes/No confirmation for destructive|  |
|  |  tools; deterministic parser (ALLOW / CONSENT /      |  |
|  |  HARD_DENY) for every shell command; fail-closed.    |  |
|  +------------------------------------------------------+  |
|                                                            |
|  +------------------------------------------------------+  |
|  |              PostgreSQL + pgvector                   |  |
|  |  31 tables, all state in one database                |  |
|  |  memory · sessions · messages · config · abilities   |  |
|  |  users · groups · identity · soul · capabilities     |  |
|  |  rules · scheduled_tasks · subagent_runs · kg_*      |  |
|  |  bm25_* · paired_nodes · wa_numbers · wa_proxy_*     |  |
|  +------------------------------------------------------+  |
+------------------------------------------------------------+
```

---

## Database Schema

| Table | Purpose |
|-------|---------|
| `identity` | Agent name, motto, personality |
| `soul` | Behavioral directives by category |
| `rules` | Hard/soft rules with severity |
| `users` | Multi-user with access levels (owner/family/public/blocked) |
| `groups` | Group chat configuration and member access |
| `memory` | Semantic memory with pgvector embeddings |
| `memory_blobs` | Binary file attachments for memories (CASCADE on memory delete) |
| `sessions` | Conversation sessions |
| `messages` | Full message history |
| `capabilities` | Tool capability registry |
| `abilities` | Registered abilities + config |
| `config` | Runtime configuration (key-value) |
| `subagent_runs` | Sub-agent execution history |
| `scheduled_tasks` | Cron jobs and scheduled task definitions |
| `kg_entities` | Knowledge graph entities (name, type, aliases) |
| `kg_relations` | Knowledge graph relationships (subject → predicate → object) |
| `paired_nodes` | Remote nodes and their tokens (API-key style) |
| `kg_entity_accounts` | Links KG entities to user accounts |
| `kg_relation_sources` | The source chunk of every KG relation |
| `kg_extract_log` | KG extraction state per chunk (done / skipped / error) |
| `kg_recall_log` | KG recall log |
| `bm25_corpus` · `bm25_terms` | BM25 keyword index |
| `history_search_log` | `history_search` calls and their verdicts (for tuning recall) |
| `writing_guides` | Style guides of the writing ability |
| `shell_allowlist` · `shell_allowlist_candidates` · `shell_denylist` | Runtime shell guard lists |
| `wa_numbers` | WhatsApp numbers paired per user (one primary) |
| `wa_proxy_tasks` · `wa_proxy_messages` | WA proxy tasks and their chat log |

WhatsApp's own device state lives in the `whatsmeow_*` tables, created by neonize.

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3.11+ |
| Database | PostgreSQL 16 + pgvector |
| Chat LLM | Google Gemini, Vertex AI, Claude, ChatGPT/Codex, xAI Grok, OpenAI, Together AI, Groq, any OpenAI-compatible endpoint (Ollama included) |
| Embedding | Ollama (qwen3-embedding, local) or Google / Together AI / OpenAI (cloud) |
| DB driver | asyncpg |
| Remote nodes | websockets (gateway) |
| Voice | Groq Whisper (STT), edge-tts (TTS) |
| Scheduler | croniter |
| Telegram | python-telegram-bot |
| WhatsApp | neonize (whatsmeow, in-process) |
| Discord | discord.py |
| HTTP | httpx (async) |
| CLI | Click + Rich + prompt_toolkit |

---

## Project Structure

```
syne/
├── syne/
│   ├── main.py              # Entry point
│   ├── agent.py             # Main agent: tool registration, OAuth, startup
│   ├── boot.py              # System prompt builder (identity, soul, rules, guides)
│   ├── conversation.py      # Conversation loop: context → LLM → tools → response
│   ├── context.py           # Context window manager (token counting)
│   ├── security.py          # Permission system, SSRF protection, credential masking
│   ├── consent.py           # Per-action Yes/No gate (owner/family clean-turn skip, provenance-aware)
│   ├── shell_guard.py       # Deterministic shell parser (ALLOW/CONSENT/HARD_DENY, fail-closed)
│   ├── shell_exec.py        # run_shell() — the single subprocess chokepoint for every shell path
│   ├── rule_checker.py      # Hard-rule check of final answers
│   ├── memory_guard.py      # Checks a final draft against stored decisions before it is sent
│   ├── citation_check.py    # Citation check (first step of the rewrite loop, no LLM)
│   ├── judge_model.py       # Judge model from /models for the rule checker and memory guard
│   ├── embed_health.py      # Refuses chat turns while the embedding service is down
│   ├── members_cleanup.py   # Daily revoke of idle members
│   ├── ratelimit.py         # Per-user rate limiting
│   ├── scheduler.py         # Cron/scheduled task runner
│   ├── subagent.py          # Background sub-agent task runner
│   ├── update_checker.py    # Tells the owner when a new version is out
│   ├── config_guide.py      # Config reference (injected into system prompt)
│   ├── system_guide.py      # Architecture guide (injected into system prompt)
│   ├── communication/
│   │   ├── telegram.py      # Telegram bot (commands, groups, photos, voice, docs)
│   │   ├── telegram_search.py # /search (web search providers)
│   │   ├── whatsapp.py      # WhatsApp channel (neonize / whatsmeow)
│   │   ├── wa_hub.py        # One WhatsApp client per paired number, routing
│   │   ├── wa_numbers.py    # WhatsApp numbers per user (/wapair)
│   │   ├── wa_proxy.py      # WA proxy (chats on WhatsApp for the owner or a family member)
│   │   ├── discord.py       # Discord channel (discord.py, no privileged intents)
│   │   ├── registry.py      # Live channel lookup for cross-channel actions
│   │   ├── inbound.py       # InboundContext (source of truth per message)
│   │   ├── outbound.py      # Outbound post-processing (path strip, narration strip, MEDIA extract)
│   │   ├── turns.py         # Running and queued turns per chat
│   │   ├── formatting.py    # Output formatting, markdown → Telegram HTML
│   │   ├── tags.py          # [[reply_to]] / [[react]] tag parsing
│   │   └── errors.py        # Error classification
│   ├── channels/
│   │   ├── telegram.py      # Deprecated re-export → syne.communication.telegram
│   │   └── cli_channel.py   # Interactive CLI (local and node mode)
│   ├── auth/
│   │   ├── codex_oauth.py   # ChatGPT/Codex OAuth
│   │   ├── claude_oauth.py  # Anthropic Claude OAuth
│   │   └── xai_oauth.py     # xAI Grok OAuth (SuperGrok / X Premium+)
│   ├── llm/
│   │   ├── provider.py      # Abstract LLM interface
│   │   ├── drivers.py       # Driver registry + embedding drivers
│   │   ├── google.py        # Gemini (API key)
│   │   ├── vertex.py        # Vertex AI
│   │   ├── codex.py         # ChatGPT/Codex (OAuth)
│   │   ├── xai.py           # xAI Grok
│   │   ├── anthropic.py     # Claude (OAuth + API key)
│   │   ├── openai.py        # OpenAI-compatible (OpenAI, Groq, Ollama, ...)
│   │   ├── together.py      # Together AI
│   │   ├── ollama.py        # Ollama embeddings
│   │   └── hybrid.py        # Chat from one provider, embedding from another
│   ├── memory/
│   │   ├── engine.py        # Store, recall, dedup, conflict detection
│   │   ├── hybrid.py        # Hybrid recall: cosine + BM25, reciprocal rank fusion
│   │   ├── routing.py       # Keyword category routing
│   │   ├── graph.py         # Knowledge graph storage
│   │   ├── kg_extract.py    # Background KG extraction (LLM)
│   │   ├── kg_recall.py     # KG recall (1–2 hops)
│   │   ├── kg_build.py      # Reference links built without a model
│   │   └── embed_dims.py    # Embedding dimensions, switching, HNSW index
│   ├── tools/               # Core tool modules (30 tools visible to the LLM, registered in agent.py)
│   ├── abilities/           # Bundled + self-created abilities
│   │   ├── custom/          # User-created abilities (only writable dir)
│   │   └── ...              # 7 bundled abilities (image_gen, image_analysis, maps, pdf, office, website_screenshot, writing)
│   ├── db/
│   │   ├── schema.sql       # Database schema (31 tables)
│   │   ├── migrations.py    # Versioned schema migrations
│   │   ├── connection.py    # Async connection pool (asyncpg)
│   │   ├── config_snapshot.py # Config-only snapshots (syne config backup/restore)
│   │   ├── models.py        # Data access layer
│   │   └── credentials.py   # Encrypted credential storage
│   ├── gateway/             # Remote node support (server side)
│   │   ├── server.py        # WebSocket gateway server
│   │   ├── auth.py          # Node tokens
│   │   ├── relay.py         # Model/API calls for abilities running on a node
│   │   └── conversation_remote.py # Node chat sessions
│   ├── node/                # Remote node client (runs on the other machine)
│   │   ├── client.py        # Connection to the gateway, files received
│   │   ├── executor.py      # Shell and file tools on the node
│   │   └── abilities.py     # Abilities run on the node
│   └── cli/                 # CLI commands package
│       ├── cmd_init.py      # syne init
│       ├── cmd_start.py     # syne start / syne cli
│       ├── cmd_status.py    # syne status
│       ├── cmd_repair.py    # syne repair
│       ├── cmd_update.py    # syne update / reauth
│       ├── cmd_db.py        # syne db
│       ├── cmd_config.py    # syne config (list/get/set/delete/backup/restore)
│       ├── cmd_memory.py    # syne memory (stats/search/add/delete/prune/reembed-*/kg-build)
│       ├── cmd_node.py      # syne node + syne gateway
│       ├── cmd_backup.py    # syne backup/restore
│       ├── cmd_user.py      # syne user delete
│       ├── cmd_bm25.py      # syne bm25 rebuild
│       └── ...
├── tests/
├── docs/                    # Project website
├── install.sh               # Installer (server, restore, remote node)
├── rollback.sh              # Terminal-only recovery helper (hard-denied via shell_guard)
├── docker-compose.yml
├── Dockerfile
├── pyproject.toml
├── INSTALL.md
├── SECURITY.md
└── README.md
```

---

## Contributing

Contributions are welcome. Open an issue or a pull request.

```bash
git clone https://github.com/riyogarta/syne.git
cd syne
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

---

## Roadmap

- [x] Interactive CLI (`syne cli`)
- [x] Knowledge Graph (entity-relation extraction from memories and chat)
- [x] WhatsApp (several numbers) and Discord channels
- [x] Hybrid recall (cosine + BM25)
- [x] Rule checker, memory guard and citation check
- [x] Remote Node (multi-machine via WebSocket gateway)
- [x] Consent gate (per-action Yes/No with provenance-aware skip)
- [x] Shell guard (deterministic parser: ALLOW / CONSENT / HARD_DENY)
- [ ] Ability marketplace

---

## License

Apache 2.0

---

**Author:** [Riyogarta Pratikto](https://github.com/riyogarta)

*"I remember, therefore I am"*
