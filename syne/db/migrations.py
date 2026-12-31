"""Versioned schema migrations.

Complements the idempotent `schema.sql` (fresh-install path) with a
single integer `schema_version` in the `config` table plus an ordered
list of migration steps for data transformations that idempotent rerun
can't safely express: backfill, rename, type change, ADD NOT NULL to
populated tables, etc.

Architecture:
    schema.sql       — fresh install builds full current schema
    MIGRATIONS list  — ordered (target_version, migration_fn, mode) tuples
    runner           — at startup, advisory-locked, runs migrations whose
                       target_version > current; bumps version after each

Modes:
    "transactional"     — migration_fn runs inside conn.transaction().
                          DDL + small data ops. Crash → atomic rollback.
                          version only bumped on commit.
    "non_transactional" — for CREATE INDEX CONCURRENTLY, large batched
                          backfills, etc. MUST be self-resumable (use
                          marker columns or WHERE-clause filters that
                          skip already-migrated rows). Caller responsible
                          for atomicity.

CRITICAL invariant — dual-path parity:
    schema.sql (current) MUST produce a DB equivalent to:
        schema.sql (release N) + all MIGRATIONS where target_version > N
    A CI parity test enforces this. When you add a migration here, you
    MUST also update schema.sql to reflect the new state.

Adding a migration:
    1. Append a tuple to MIGRATIONS with the next sequential version
    2. Update schema.sql to include the new structure (fresh-install path)
    3. Run the parity test to confirm both paths converge
    4. Bump CURRENT_SCHEMA_VERSION below
"""

from __future__ import annotations

import json
import logging
from typing import Callable, Awaitable

logger = logging.getLogger("syne.db.migrations")


# Advisory lock key — stable constant. Multiple Syne processes share this
# so concurrent boots don't race on the migration runner. Pick any int.
ADVISORY_LOCK_KEY = 0x53594E_45  # 'SYNE' in hex


# ─────────────────────────────────────────────────────────────────────────
# Migration functions
# ─────────────────────────────────────────────────────────────────────────
# Each takes an asyncpg connection. Transactional ones can assume they
# run inside a BEGIN; non-transactional ones manage their own atomicity.


async def _m1_messages_status(conn) -> None:
    """Add messages.status column + index for soft-archive compaction.

    Compaction no longer DELETEs old messages — it marks them
    status='compacted' (retained in DB for semantic search, reversible).
    Existing rows default to 'active'. Idempotent.
    """
    await conn.execute(
        "ALTER TABLE messages ADD COLUMN IF NOT EXISTS status VARCHAR(20) DEFAULT 'active'"
    )
    await conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_messages_status "
        "ON messages (session_id, status, created_at)"
    )


async def _m2_drop_legacy_compaction_config(conn) -> None:
    """Remove dead compaction config keys from live DB.

    `session.compaction_threshold` (legacy char-based, superseded by
    `compaction.trigger_percent`) and `session.max_messages` are no
    longer read by any code path. Fresh installs already omit them
    (schema.sql seed cleaned in v1.16.9); this migration purges them
    from existing installs so live == seed. Idempotent.
    """
    await conn.execute(
        "DELETE FROM config WHERE key IN "
        "('session.compaction_threshold', 'session.max_messages')"
    )

async def _m3_set_keep_recent_40(conn) -> None:
    """Normalize session.compaction_keep_recent to 40 on live DB.

    Older installs seeded this at 200 (> history_limit, and effectively
    overridden by the dynamic `_keep` computation in conversation.py, so
    behaviorally inert). Fresh installs already seed 40 (schema.sql,
    v1.16.9). This migration aligns existing installs so live == seed.
    Only touches the row if it still holds the legacy 200. Idempotent.
    """
    await conn.execute(
        "UPDATE config SET value = '40'::jsonb, updated_at = NOW() "
        "WHERE key = 'session.compaction_keep_recent' "
        "AND value = '200'::jsonb"
    )


async def _m4_seed_db_as_files_rule(conn) -> None:
    """Add the generic DB_AS_FILES meta-rule to existing installs.

    Fresh installs get it via schema.sql (v1.16.12). This backfills
    installs created before that. Generic — no user-specific content.
    Idempotent via ON CONFLICT (code) DO NOTHING.
    """
    await conn.execute(
        "INSERT INTO rules (code, name, description, severity) VALUES ("
        "'DB_AS_FILES', 'Database Is Source Of Truth', "
        "'Syne stores all operational configuration in the DATABASE, not in files. "
        "The tables replace the .md files other agents rely on: `rules` = rules.md, "
        "`identity` = persona.md, `soul` = behavior/style, `memory` = notes/user.md, "
        "`config` = settings. Before acting, READ the relevant table as the source of "
        "truth \u2014 do not rely on memory. When unsure about a rule, identity, persona, "
        "or configuration, query the table first.', "
        "'hard') ON CONFLICT (code) DO NOTHING"
    )

async def _m5_seed_compaction_overlap(conn) -> None:
    """Add session.compaction_overlap_percent to existing installs.

    Fresh installs get it via schema.sql (v1.16.14). This backfills older
    installs. Default 15 = keep 15% of the summarized batch as a raw
    verbatim bridge for smooth summary→recent transition. Char-budget
    guarded in compact_session. Idempotent via ON CONFLICT DO NOTHING.
    """
    await conn.execute(
        "INSERT INTO config (key, value, description) VALUES ("
        "'session.compaction_overlap_percent', '15', "
        "'Compaction overlap: keep this % of the summarized batch ALSO as raw "
        "messages (a verbatim bridge between summary and recent tail) for smooth "
        "transition. 0 = disabled. Char-budget guarded.') "
        "ON CONFLICT (key) DO NOTHING"
    )

async def _m6_seed_subagent_config(conn) -> None:
    """Seed subagents.* tuning keys into config for existing installs.

    Fresh installs get these via schema.sql. This backfills older installs
    so sub-agent tuning is fully DB-driven (no hidden hardcoded fallbacks).
    max_rounds default is 100 (raised from the old code fallback of 30) to
    let heavier tasks run longer. Idempotent via ON CONFLICT DO NOTHING.
    """
    await conn.execute(
        "INSERT INTO config (key, value, description) VALUES "
        "('subagents.enabled', 'true', "
        "'Enable/disable sub-agent spawning. true = allowed.'), "
        "('subagents.max_concurrent', '2', "
        "'Max concurrent sub-agents running at once.'), "
        "('subagents.max_rounds', '100', "
        "'Max tool-call rounds per sub-agent before forced stop (prevents runaway loops).'), "
        "('subagents.round_delay', '2.0', "
        "'Delay in seconds between sub-agent tool-call rounds (throttle).') "
        "ON CONFLICT (key) DO NOTHING"
    )


# ─────────────────────────────────────────────────────────────────────────
# Ordered migration list
# ─────────────────────────────────────────────────────────────────────────
# Format: (target_version, migration_fn, mode)
#   mode ∈ {"transactional", "non_transactional"}

async def _m7_seed_cap002_rule(conn) -> None:
    """Add the CAP002 'Trust System Evidence' meta-rule to existing installs.

    Fresh installs get it via schema.sql (v1.16.20). This backfills
    installs created before that. Generic — no user-specific content.
    Idempotent via ON CONFLICT (code) DO NOTHING.
    """
    await conn.execute(
        "INSERT INTO rules (code, name, description, severity) VALUES ("
        "'CAP002', 'Trust System Evidence', "
        "'System-generated context is authoritative evidence of what actually "
        "happened. Tool-result footers, run IDs, execution reports, and tool-call "
        "counts are real — do NOT claim you faked, hallucinated, or did not "
        "actually do an action when system evidence shows it ran. A tool being "
        "absent from the current turn tool list does NOT mean you lack the "
        "capability — tools may be context-gated per turn. Before concluding "
        "anything negative about your own actions, verify against the system "
        "context. When in doubt, trust the footer over your gut.', "
        "'hard') ON CONFLICT (code) DO NOTHING"
    )


async def _m8_seed_sub001_rule(conn) -> None:
    """Add SUB001 'Delegate Multi-Step Work To Sub-Agents' rule to existing installs.

    Fresh installs get it via schema.sql. Sub-agent spawning is now Molt's own
    judgment call (tool is always-on, not keyword-gated). This rule tells Molt
    WHEN to spawn. Generic — no user-specific content. Idempotent.
    """
    await conn.execute(
        "INSERT INTO rules (code, name, description, severity) VALUES ("
        "'SUB001', 'Delegate Multi-Step Work To Sub-Agents', "
        "'Spawning a sub-agent is YOUR judgment call from the task itself — never "
        "wait for the user to type keywords like \"delegate\" or \"sub-agent\". "
        "SPAWN when ANY applies: (1) the task needs 2+ dependent tool rounds where "
        "one step''s output determines the next; (2) 3+ independent subtasks that "
        "can run in parallel; (3) long-running work that would block the chat; "
        "(4) heavy research/file reading that would pollute the main context. "
        "DO NOT spawn for 1-2 direct tool calls (just run exec/db_query yourself), "
        "pure conversation, or tasks needing mid-way user decisions (a sub-agent "
        "runs blind, cannot ask). Each sub-agent has its own round budget "
        "(subagents.max_rounds).', "
        "'soft') ON CONFLICT (code) DO NOTHING"
    )


async def _m9_add_memory_tainted(conn) -> None:
    """Add memory.tainted BOOLEAN for indirect-prompt-injection defense.

    A memory is "tainted" if any of the content it was derived from came
    from an external, untrusted source (fetched web page, uploaded doc,
    image analysis output, etc). At recall time, if ANY tainted memory
    surfaces in a session, the session is marked tainted too and the
    owner-DM exec bypass is disabled until the owner confirms.

    Backfill: legacy rows default to FALSE (treated as clean). This is
    permissive but matches historical behavior; new memories stored after
    the app has upgraded will carry the correct taint bit from their
    session context.
    """
    await conn.execute(
        "ALTER TABLE memory ADD COLUMN IF NOT EXISTS tainted BOOLEAN DEFAULT false"
    )


async def _m10_add_sessions_tainted(conn) -> None:
    """Add sessions.tainted + sessions.taint_reason for persistent taint.

    Taint (indirect-prompt-injection defense) previously lived only in the
    in-memory Conversation object and was lost on restart/evict. Persist it
    on the session row so it survives restarts. Monotonic: only ever set to
    TRUE by automatic taint paths; the ONLY reset path is the owner-only
    /untaint slash command. Legacy rows default to FALSE (clean). Idempotent.
    """
    await conn.execute(
        "ALTER TABLE sessions ADD COLUMN IF NOT EXISTS tainted BOOLEAN DEFAULT false"
    )
    await conn.execute(
        "ALTER TABLE sessions ADD COLUMN IF NOT EXISTS taint_reason TEXT"
    )


async def _m11_add_kg_entities_tainted(conn) -> None:
    """Add kg_entities.tainted for taint propagation through the graph.

    Entities extracted from a tainted memory must carry the taint marker so
    that when they surface in a clean session's Knowledge Graph block, the
    session is re-tainted (prevents laundering external content via the KG).
    Legacy rows default to FALSE. Idempotent.
    """
    await conn.execute(
        "ALTER TABLE kg_entities ADD COLUMN IF NOT EXISTS tainted BOOLEAN DEFAULT false"
    )


async def _m12_add_kg_relations_tainted(conn) -> None:
    """Add kg_relations.tainted for taint propagation through the graph.

    Relations derived from a tainted memory carry the taint marker so that
    recalling them into a clean session re-taints that session. Legacy rows
    default to FALSE. Idempotent.
    """
    await conn.execute(
        "ALTER TABLE kg_relations ADD COLUMN IF NOT EXISTS tainted BOOLEAN DEFAULT false"
    )


async def _m14_drop_tainted_columns(conn) -> None:
    """Retire the session/memory-taint mechanism (superseded by consent gate).

    The taint mechanism marked sessions/memories/graph rows that had touched
    external/untrusted content, then blocked the owner-DM exec bypass while
    the flag was set. The consent gate (v1.17.x) replaces this with a
    per-action ya/yes prompt tied to the tool's op=x classification — a
    finer-grained defense that doesn't require session-wide state.

    Drop the four columns added by _m9/_m10/_m11/_m12. IF EXISTS makes this
    idempotent and safe on installs that never had the columns (schema.sql
    of the same release omits them from the fresh-install path).
    """
    for table, col in (
        ("memory", "tainted"),
        ("sessions", "tainted"),
        ("kg_entities", "tainted"),
        ("kg_relations", "tainted"),
    ):
        await conn.execute(f"ALTER TABLE {table} DROP COLUMN IF EXISTS {col}")


async def _m13_seed_consent_config(conn) -> None:
    """Seed the security.consent_* keys so upgraded installs get them visibly.

    Runtime always falls back to DEFAULT_CONSENT_ENABLED=True when the key
    is absent, so the functional default doesn't change. This migration
    matters because:
      - `syne config` (v1.17.20) only shows rows present in the table, so
        without seeds the operator can't discover the flag exists or read
        its current value.
      - Fresh installs (schema.sql) seed these; the migration keeps
        upgraded installs in parity with fresh ones (dual-path invariant).
    ON CONFLICT (key) DO NOTHING preserves any operator-customized value.
    """
    await conn.execute("""
        INSERT INTO config (key, value, description) VALUES
            ('security.consent_enabled', 'true',
             'Master switch for the consent gate on op=x tool calls. When true, destructive tools (exec, file_write, memory_delete, update_*, etc.) prompt "balas ya" before running. Set false to disable the whole gate.'),
            ('security.consent_ttl_seconds', '600',
             'How long an approved consent stays cached (seconds). Default 600 = 10 min. The next identical call within this window skips the prompt.'),
            ('security.consent_mode', '"sliding"',
             'TTL mode: "sliding" refreshes the clock on every reuse (active work keeps its grant alive), "fixed" expires from the original grant time regardless of reuse.')
        ON CONFLICT (key) DO NOTHING
    """)


async def _m15_shell_allowlist_tables(conn) -> None:
    """Create shell_allowlist + shell_allowlist_candidates for the shell_guard
    security parser (design: memory 54510).

    shell_allowlist: binaries the OWNER has explicitly approved for shell
    execution. This is the ONLY thing that opens the default-deny gate at
    runtime (the hardcoded DEFAULT_ALLOWLIST in shell_guard.py is the release
    floor). Rows are added via /allowlist add (owner-only Telegram command).
    `hits` counts real uses so proven entries can later be promoted into the
    hardcoded floor in a future release.

    shell_allowlist_candidates: unknown binaries that got HARD_DENY'd, parked
    here for the owner to review and promote. Deduplicated by binary; each
    sighting bumps seen_count + last_seen_at and keeps a sample command for
    context so the owner isn't approving blind.

    Both tables live only in migrations (schema.sql of a later release will
    carry them for fresh installs — dual-path invariant). IF NOT EXISTS keeps
    this idempotent.
    """
    await conn.execute("""
        CREATE TABLE IF NOT EXISTS shell_allowlist (
            bin_name    TEXT PRIMARY KEY,
            added_by    TEXT,
            added_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
            note        TEXT,
            hits        BIGINT NOT NULL DEFAULT 0
        )
    """)
    await conn.execute("""
        CREATE TABLE IF NOT EXISTS shell_allowlist_candidates (
            bin_name       TEXT PRIMARY KEY,
            first_seen_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
            last_seen_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
            seen_count     BIGINT NOT NULL DEFAULT 1,
            sample_command TEXT,
            context        TEXT,
            status         TEXT NOT NULL DEFAULT 'pending'
        )
    """)
    await conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_shell_cand_status "
        "ON shell_allowlist_candidates (status, last_seen_at DESC)"
    )


async def _m16_shell_denylist_table(conn) -> None:
    """Create shell_denylist for the shell_guard runtime denylist (memory 54511
    'update with the times': hard-deny a newly-discovered dangerous command
    without waiting for a release).

    Entries are checked BEFORE the allowlist, so a denylist row can never be
    overridden by an allowlist entry. Two kinds:
      * kind='binary'  — exact binary-name match (safe; e.g. deny 'nmap').
      * kind='pattern' — substring match on the normalized command (powerful;
                         e.g. deny '--no-preserve-root'). Owner-authored.
    """
    await conn.execute("""
        CREATE TABLE IF NOT EXISTS shell_denylist (
            entry     TEXT PRIMARY KEY,
            kind      TEXT NOT NULL DEFAULT 'binary',
            added_by  TEXT,
            added_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
            note      TEXT
        )
    """)


async def _m17_decay_v2_config(conn) -> None:
    """Decay v2 config-only migration (memory 54522 blueprint, approved Riyo
    9 Jul 2026). NO column alters — existing memory rows are left to decay
    naturally (option a).

    Converges existing installs to schema.sql v2 seeds:
      * initial_recall_count 5 -> 1  (new memories start low)
      * promotion_threshold 10 -> 1000 (auto-promote dormant, high threshold)
      * seed max_records = 50 (cap for LRU/LFU eviction in run_decay)

    decay_interval is kept (it now paces the cap-check cadence). decay_amount
    is dead under v2 but harmless, so it is left untouched.
    """
    # Lower starting recall for new memories (only if still at old default).
    await conn.execute("""
        UPDATE config SET value = '1'
        WHERE key = 'memory.initial_recall_count' AND value = '5'
    """)
    # Raise promotion threshold so auto-promote is effectively dormant.
    await conn.execute("""
        UPDATE config SET value = '1000'
        WHERE key = 'memory.promotion_threshold' AND value = '10'
    """)
    # Seed the eviction cap if it does not exist yet.
    await conn.execute("""
        INSERT INTO config (key, value, description)
        VALUES ('memory.max_records', '50',
                'Decay v2 cap: max non-permanent memories; LRU/LFU eviction above this')
        ON CONFLICT (key) DO NOTHING
    """)


async def _m18_decay_v2_initial_count_force(conn) -> None:
    """Force memory.initial_recall_count to 1 on ALL installs (decay v2 fix).

    v17 only updated the value when it equalled the assumed old default '5'.
    Installs that had customised it (e.g. prod at 10) were skipped and stayed
    on the pre-v2 starting count. This migration converges unconditionally to
    the JSON number 1, matching the schema.sql seed. Also normalises a
    jsonb-string \"1\" into a jsonb-number 1 for type parity.
    """
    await conn.execute("""
        UPDATE config
        SET value = '1'::jsonb
        WHERE key = 'memory.initial_recall_count'
          AND value IS DISTINCT FROM '1'::jsonb
    """)


async def _m19_decay_v2_cap_1000(conn) -> None:
    """Raise memory.max_records (decay v2 eviction cap) to 1000 on ALL installs.

    Evaluation-window setting (Riyo, 10 Jul 2026): with the cap at 1000 and
    promotion_threshold already at 1000, decay v2 accumulates recall signal
    without evicting or auto-promoting anything. Final values will be tuned
    once enough real recall data exists. Unconditional converge to JSON
    number 1000.
    """
    await conn.execute("""
        UPDATE config
        SET value = '1000'::jsonb
        WHERE key = 'memory.max_records'
          AND value IS DISTINCT FROM '1000'::jsonb
    """)


async def _m20_history_search_embedding(conn) -> None:
    """Semantic search across all-time message history — schema + function seeds.

    Design (Riyo, 13 Jul 2026): embed ONLY user messages as anchors. Assistant
    and tool rows are the derived context you scroll around each anchor. This
    keeps the semantic space clean (one canonical anchor per topic), shrinks
    storage 3-5x versus embedding every row, and mirrors how a human recalls a
    past conversation: 'when did I ASK about X?' → jump to that user message →
    read the surrounding turns.

    This migration is idempotent — safe to re-run:
      * ADD COLUMN IF NOT EXISTS: nullable embedding vector on messages
      * CREATE OR REPLACE FUNCTION ensure_messages_hnsw_index(): mirrors the
        memory HNSW pattern; called AFTER enough embedded rows exist so the
        column can be typed to the correct dimension and indexed.
      * Config seeds (ON CONFLICT DO NOTHING preserves any operator override).

    HNSW build is deferred to first backfill / CLI trigger — pgvector cannot
    build the index on an empty column, and doing it inline here would fail
    on fresh installs.
    """
    await conn.execute("""
        ALTER TABLE messages ADD COLUMN IF NOT EXISTS embedding vector
    """)
    # Not-null lookup index — the backfill CLI needs to page fast through
    # rows that still need embedding.
    await conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_messages_embedding_pending
        ON messages (session_id, id)
        WHERE role = 'user' AND embedding IS NULL
    """)
    # HNSW builder — dimension picked up from the first embedded row.
    await conn.execute("""
        CREATE OR REPLACE FUNCTION ensure_messages_hnsw_index() RETURNS void AS $fn$
        DECLARE
            dim INT;
        BEGIN
            SELECT vector_dims(embedding) INTO dim
              FROM messages WHERE embedding IS NOT NULL LIMIT 1;
            IF dim IS NULL THEN RETURN; END IF;
            EXECUTE format('ALTER TABLE messages ALTER COLUMN embedding TYPE vector(%s)', dim);
            DROP INDEX IF EXISTS idx_messages_embedding_hnsw;
            EXECUTE 'CREATE INDEX idx_messages_embedding_hnsw '
                    'ON messages USING hnsw (embedding vector_cosine_ops) '
                    'WITH (m = 24, ef_construction = 200)';
        END;
        $fn$ LANGUAGE plpgsql
    """)
    # Config seeds. INSERT ON CONFLICT DO NOTHING so an operator who tuned
    # the value already isn't clobbered.
    await conn.execute("""
        INSERT INTO config (key, value, description)
        VALUES
          ('messages.embedding_enabled', 'true'::jsonb,
           'When true, save_message fires a background embed for role=user rows '
           'so history_search can retrieve them semantically. Safe to toggle off '
           'in emergencies — content is always kept, only the embedding stops.'),
          ('history_search.default_limit', '10'::jsonb,
           'Default number of anchor previews returned per history_search call.'),
          ('history_search.context_before', '2'::jsonb,
           'Default turns to include BEFORE each anchor in history_expand.'),
          ('history_search.context_after', '5'::jsonb,
           'Default turns AFTER each anchor. Larger than before because you want '
           'to see the assistant response + follow-up.'),
          ('history_search.max_content_chars', '4000'::jsonb,
           'Truncate user message content to this many chars before embedding. '
           'Long messages average their semantic signal into noise otherwise.')
        ON CONFLICT (key) DO NOTHING
    """)


async def _m21_smart_hnsw_guard(conn) -> None:
    """Make ensure_*_hnsw_index() skip the expensive DROP+CREATE when the
    index already exists and the column is already typed to the right
    dimension. Without this, the auto-build hook (helpers._ensure_vector_index)
    rebuilds the HNSW index on EVERY `syne update` — a ~90s lock on a large
    embedding table. Idempotent CREATE OR REPLACE; safe to re-run.

    Guard mechanism: pgvector stores the vector dimension directly in the
    column's atttypmod, so `atttypmod = dim` means the column is already the
    correct vector(dim) type. Combined with an index-existence check, the
    function returns early when nothing needs rebuilding.
    """
    await conn.execute("""CREATE OR REPLACE FUNCTION ensure_memory_hnsw_index() RETURNS void AS $$
DECLARE
    dim INT;
    cur_typmod INT;
    idx_exists BOOL;
BEGIN
    SELECT vector_dims(embedding) INTO dim FROM memory WHERE embedding IS NOT NULL LIMIT 1;
    IF dim IS NULL THEN RETURN; END IF;
    -- Smart guard: pgvector stores dimension directly in atttypmod. If the
    -- column is already typed vector(dim) AND the HNSW index exists, skip the
    -- expensive DROP+CREATE (rebuilding a large index can take ~90s).
    SELECT a.atttypmod INTO cur_typmod
      FROM pg_attribute a JOIN pg_class c ON c.oid = a.attrelid
     WHERE c.relname = 'memory' AND a.attname = 'embedding';
    SELECT EXISTS(SELECT 1 FROM pg_indexes WHERE indexname = 'idx_memory_embedding_hnsw') INTO idx_exists;
    IF cur_typmod = dim AND idx_exists THEN RETURN; END IF;
    EXECUTE format('ALTER TABLE memory ALTER COLUMN embedding TYPE vector(%s)', dim);
    DROP INDEX IF EXISTS idx_memory_embedding_hnsw;
    EXECUTE 'CREATE INDEX idx_memory_embedding_hnsw '
            'ON memory USING hnsw (embedding vector_cosine_ops) '
            'WITH (m = 24, ef_construction = 200)';
END;
$$ LANGUAGE plpgsql;""")
    await conn.execute("""CREATE OR REPLACE FUNCTION ensure_messages_hnsw_index() RETURNS void AS $$
DECLARE
    dim INT;
    cur_typmod INT;
    idx_exists BOOL;
BEGIN
    SELECT vector_dims(embedding) INTO dim FROM messages WHERE embedding IS NOT NULL LIMIT 1;
    IF dim IS NULL THEN RETURN; END IF;
    -- Smart guard: pgvector stores dimension directly in atttypmod. If the
    -- column is already typed vector(dim) AND the HNSW index exists, skip the
    -- expensive DROP+CREATE (rebuilding a large index can take ~90s).
    SELECT a.atttypmod INTO cur_typmod
      FROM pg_attribute a JOIN pg_class c ON c.oid = a.attrelid
     WHERE c.relname = 'messages' AND a.attname = 'embedding';
    SELECT EXISTS(SELECT 1 FROM pg_indexes WHERE indexname = 'idx_messages_embedding_hnsw') INTO idx_exists;
    IF cur_typmod = dim AND idx_exists THEN RETURN; END IF;
    EXECUTE format('ALTER TABLE messages ALTER COLUMN embedding TYPE vector(%s)', dim);
    DROP INDEX IF EXISTS idx_messages_embedding_hnsw;
    EXECUTE 'CREATE INDEX idx_messages_embedding_hnsw '
            'ON messages USING hnsw (embedding vector_cosine_ops) '
            'WITH (m = 24, ef_construction = 200)';
END;
$$ LANGUAGE plpgsql;""")


async def _m22_fk_index_and_autovacuum(conn) -> None:
    """Persist two production DB tweaks into the migration path so BOTH fresh
    installs and existing DBs get them (previously applied ad-hoc to the live
    DB only, so they were not install defaults).

    1. FK index on kg_relations.source_memory_id — the only foreign key that
       lacked a backing index. Without it, DELETE/UPDATE on memory seq-scans
       the entire kg_relations table (100k+ rows) for the referential check.
    2. Aggressive per-table autovacuum for high-churn tables (memory,
       kg_relations, kg_entities). The global scale_factor=0.2 default is too
       lax — dead tuples + stale planner stats accumulated (memory once
       reported 2 live rows when it actually held 31k, breaking query plans).

    All statements idempotent. CREATE INDEX (not CONCURRENTLY) because this
    migration runs inside a transaction; IF NOT EXISTS makes it a no-op where
    the index is already present.
    """
    await conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_kg_relations_source_memory "
        "ON kg_relations (source_memory_id)"
    )
    await conn.execute(
        "ALTER TABLE memory SET ("
        "autovacuum_vacuum_scale_factor = 0.05, "
        "autovacuum_analyze_scale_factor = 0.02, "
        "autovacuum_vacuum_threshold = 50)"
    )
    await conn.execute(
        "ALTER TABLE kg_relations SET ("
        "autovacuum_vacuum_scale_factor = 0.05, "
        "autovacuum_analyze_scale_factor = 0.02)"
    )
    await conn.execute(
        "ALTER TABLE kg_entities SET ("
        "autovacuum_vacuum_scale_factor = 0.05, "
        "autovacuum_analyze_scale_factor = 0.02)"
    )


async def _m23_fetch_url_config(conn) -> None:
    """web_fetch retired -> fetch_url promoted to core tool (Riyo, 14 Jul 2026).

    Converges existing DBs to the new config surface:
      * seed fetch_url.timeout = 15 (core tool reads this key; default 15)
      * DROP the now-dead web_fetch.timeout key (the web_fetch tool no longer
        exists, so this config variable is unused — remove it per owner request)
    Fresh installs get fetch_url.timeout directly from schema.sql instead.
    """
    await conn.execute("""
        INSERT INTO config (key, value, description)
        VALUES ('fetch_url.timeout', '15',
                'Fetch URL (core tool) timeout in seconds')
        ON CONFLICT (key) DO NOTHING
    """)
    await conn.execute("DELETE FROM config WHERE key = 'web_fetch.timeout'")


async def _m24_rule_checker_timeout(conn) -> None:
    """Seed security.rule_checker_timeout (Riyo, 16 Aug 2026).

    Pairs with the /checker 'off' option. Both checker drivers now run under
    a per-call ceiling so a hung Ollama or a stalled provider API cannot hold
    a user's reply; on timeout the checker fails open with a warning.

    Seed-only (ON CONFLICT DO NOTHING) — this key is NEW, so there is no
    prior value to converge and no assumed-old-default to guess wrong about.
    Fresh installs get the same key from schema.sql. Owner retunes it at
    runtime via /checker timeout <sec>, which is why this only ever seeds.
    """
    await conn.execute("""
        INSERT INTO config (key, value, description)
        VALUES ('security.rule_checker_timeout', '120',
                'Max seconds the rule checker may spend judging one draft '
                'response, applied to both drivers (Ollama evaluator and '
                'main provider). Read at check time and clamped to 5-120. '
                'On timeout the checker returns ERROR and fails open — the '
                'reply is sent with a warning tag rather than held. '
                'Default 120; owner tunes it via /checker timeout <sec>.')
        ON CONFLICT (key) DO NOTHING
    """)


async def _m25_drop_dead_config(conn) -> None:
    """Delete config keys that no code path reads (Riyo, 4 Nov 2026).

    Audited by literal match across all 171 repo files, not just .py - config
    in Syne is also read from inside schema.sql by PL/pgSQL, which an earlier
    .py-only pass got wrong.

      memory.decay_amount   - decay v2 is cap-based. run_decay() reads
                              decay_interval, max_records and
                              promotion_threshold; the per-cycle subtraction
                              this key configured no longer exists.
      time.format.date      - conversation.py loads exactly one template,
      time.format.time        time.format.full (_TIME_CFG_KEYS). The three
      time.format.day         granular ones were never consulted.

    Unconditional DELETE: no value to converge, nothing to guess wrong about.
    Fresh installs no longer seed them. Idempotent.
    """
    await conn.execute("""
        DELETE FROM config WHERE key IN (
            'memory.decay_amount',
            'time.format.date',
            'time.format.time',
            'time.format.day'
        )
    """)


async def _m26_trusted_group_ids_description(conn) -> None:
    """Refresh history.trusted_group_ids description (Riyo, 4 Nov 2026).

    Two problems. On this install the description is NULL, so `syne config
    list` says nothing about the only privacy control the recall feature has.
    And the text that fresh installs got describes the superseded rule - it
    speaks of groups "treated as private like a DM" and of rows being limited
    to "that same group", which was the destination-tier model, not the
    family-only one that replaced it.

    Description-only: value is never touched, so an owner who already listed
    their family group keeps it. schema.sql seeds with ON CONFLICT DO NOTHING
    and therefore cannot refresh prose on an existing row - hence this.
    """
    await conn.execute(
        "UPDATE config SET description = $1 WHERE key = 'history.trusted_group_ids'",
        "JSON array of Telegram chat ids that count as family for history recall. Recall requires BOTH ends to be family: the sender must be owner or family, and every chat involved must be on this list (a DM always qualifies as its own chat). Inside that circle recall flows in every direction. A group left off this list neither receives recalled rows nor contributes its own. Empty = DM-only, the fail-closed default. Telegram only: platform ids are not unified across channels.",
    )


async def _m27_dm_policy_description(conn) -> None:
    """Refresh telegram.dm_policy description (Riyo, 4 Nov 2026).

    Live DBs carry prose from an older release: "DM policy: open (accept all)
    or registered (only known users)". "registered" is not a value any code
    path recognises, and the text omits "approval" - which is both the
    default and, since the key was wired up in 1.20.97, the branch every
    unrecognised value now falls through to. So `syne config list` was
    offering an option that does not exist while hiding the real one.

    Description-only: the value is never touched, so an owner running "open"
    on purpose stays open. schema.sql seeds with ON CONFLICT DO NOTHING and
    cannot refresh prose on a row that already exists - hence this migration.
    Text is kept byte-identical to the schema.sql seed so fresh and migrated
    installs read the same.
    """
    await conn.execute(
        "UPDATE config SET description = $1 WHERE key = 'telegram.dm_policy'",
        'DM policy for a Telegram user who has never messaged before. "open" admits them immediately; ANY other value, including a typo or unparseable one, falls through to "approval", where the owner must approve via the inline buttons before the user can chat. Read at the DM gate on every first contact, so a change takes effect without a restart. Default "approval".',
    )


async def _m28_seed_discord_config(conn) -> None:
    """Seed discord.* channel config (Riyo, 4 Nov 2026).

    Discord joins Telegram as a core channel, living in
    syne/communication/discord.py rather than being bolted on as an ability.

    All five keys are NEW, so there is no prior value to converge and no
    assumed-old-default to guess wrong about - seed-only via ON CONFLICT DO
    NOTHING, which also makes this idempotent. Fresh installs get identical
    rows from schema.sql; the prose below is copied from that same seed so a
    migrated DB and a fresh one read the same text in `syne config list`.

    Defaults are deliberately fail-closed. discord.enabled is false, so
    applying this migration starts nothing and changes nothing about the
    Telegram or WhatsApp paths - the owner opts in by storing a bot token and
    flipping the switch. dm_policy and guild_policy default to approval and
    allowlist, mirroring the Telegram gates they are modelled on.
    """
    rows = [
        ('discord.enabled', 'false',
         'Master switch for the Discord channel. false = the channel is never started even if a bot token is stored. Read once at boot, so changing it needs a restart. Default false so adding the dependency alone changes nothing.'),
        ('discord.dm_policy', '"approval"',
         'DM policy for a Discord user who has never messaged before. "open" admits them immediately; ANY other value, including a typo or unparseable one, falls through to "approval", where the owner must approve via the inline buttons on Telegram before the user can chat. Read at the DM gate on every first contact, so a change takes effect without a restart. Default "approval". Note: Discord only delivers a DM to the bot if the sender shares a server with it.'),
        ('discord.guild_policy', '"allowlist"',
         'Guild (server) policy: allowlist = the bot stays silent in a server until the owner approves it, open = any server it is added to is accepted. Approval is per server, not per channel, so a new channel inside an approved server needs no second approval. Default "allowlist".'),
        ('discord.require_mention', 'true',
         'Default require_mention for newly approved Discord servers. Kept true because without the privileged Message Content intent Discord only sends message text when the bot is mentioned, replied to, or DMed — so true also matches what the bot can actually read.'),
        ('discord.members', '[]',
         'JSON array of per-entry Discord settings managed by /discordmembers on Telegram. Each entry: {"id", "name", "kind": "dm"|"guild", "model", "blocked"}. model null = use the globally active model. Mirrors the shape whatsapp uses for its own allowlist.'),
    ]
    for key, value, description in rows:
        await conn.execute(
            """
            INSERT INTO config (key, value, description)
            VALUES ($1, $2::text::jsonb, $3)
            ON CONFLICT (key) DO NOTHING
            """,
            key, value, description,
        )


async def _m29_whatsapp_channel_config(conn) -> None:
    """Move WhatsApp from ability to core channel (Riyo, 5 Nov 2026).

    WhatsApp now lives in syne/communication/whatsapp.py next to Telegram and
    Discord, driving neonize (embedded whatsmeow) in-process. The old
    syne/abilities/whatsapp.py drove the `wacli` binary as a subprocess and is
    deleted in the same change, so every wacli-era leftover goes with it.

    Four groups, in order:

    1. SEED the three keys the new channel actually reads. Seed-only via
       ON CONFLICT DO NOTHING, so an existing whatsapp.allowed_chat_jids with
       real members and an existing whatsapp.trigger_name keep their values —
       there is nothing to converge and nothing to guess wrong about. Prose is
       copied verbatim from schema.sql so a migrated DB and a fresh one read
       the same text in `syne config list`.

       whatsapp.enabled is NEW and seeds to false, mirroring discord.enabled
       (migration 28). That is deliberate: applying this migration must not
       silently start a channel. The owner opts in by flipping the switch,
       which also means WhatsApp stays down across the deploy until they do.

    2. DROP keys no code path reads any more, audited by literal grep across
       the repo before writing this:
         whatsapp.wacli_path     - the wacli binary is gone; neonize needs no
                                   external executable.
         whatsapp.owner_only     - zero readers even BEFORE this change. The
                                   old bridge gated on allowed_chat_jids and
                                   the trigger word, never on this key.
         whatsapp.require_trigger - same: zero readers. On the new channel the
                                   trigger is unconditional in groups AND DMs
                                   (a reply returns as from_me, so an
                                   untriggered bot would answer itself), so a
                                   switch to disable it must not even exist.

    3. DELETE the stale `abilities` row. On this install that row was
       source=self_created, NOT bundled -- and the loader's dynamic pass
       selects exactly that set (WHERE source != 'bundled'), so with the file
       deleted the loader would try to import syne.abilities.whatsapp on every
       boot. It fails soft rather than fatally: _resolve_module_to_filepath
       returns None for a missing file, validation is skipped, and the ability
       is passed over with a WARNING. The leftover row therefore costs a log
       warning per boot plus a phantom entry in `syne abilities` -- not a
       crash. The DELETE matches on name, so it clears the row whatever its
       source column happens to say.

    Idempotent: seeds skip on conflict, deletes are unconditional.
    """
    rows = [
        ('whatsapp.enabled', 'false',
         'Master switch for the WhatsApp channel. false = the channel is never started even if a session is already paired. Read once at boot, so changing it needs a restart. Default false so adding the dependency alone changes nothing.'),
        ('whatsapp.trigger_name', 'null',
         'Trigger name the bot answers to on WhatsApp. null = fall back to telegram.bot_trigger_name, then identity.name. The trigger is MANDATORY on WhatsApp in BOTH groups and DMs, including from the owner - there is no require_mention escape hatch, because a WhatsApp reply arrives back as from_me and an untriggered bot would answer itself.'),
        ('whatsapp.allowed_chat_jids', '[]',
         'JSON array of per-entry WhatsApp settings managed by /wamembers on Telegram. Each entry: {"jid", "name", "model", "blocked"}. model null = use the globally active model. Access level is NOT stored here: a DM takes it from users.access_level and a group member from groups.settings[\'members\'], absent meaning "public". Mirrors the shape discord.members uses.'),
    ]
    for key, value, description in rows:
        await conn.execute(
            """
            INSERT INTO config (key, value, description)
            VALUES ($1, $2::text::jsonb, $3)
            ON CONFLICT (key) DO NOTHING
            """,
            key, value, description,
        )

    await conn.execute("""
        DELETE FROM config WHERE key IN (
            'whatsapp.wacli_path',
            'whatsapp.owner_only',
            'whatsapp.require_trigger'
        )
    """)

    await conn.execute("DELETE FROM abilities WHERE name = 'whatsapp'")



async def _m30_whatsapp_reply_prefix(conn) -> None:
    """Seed whatsapp.reply_prefix (Riyo, 6 Nov 2026).

    Syne runs on the owner's own WhatsApp number, so its replies and the
    owner's own messages come from the same account. The prefix marks every
    message Syne sends. Seed-only (ON CONFLICT DO NOTHING) so a value the
    owner already set is kept; description copied verbatim from schema.sql.
    """
    await conn.execute(
        """
        INSERT INTO config (key, value, description)
        VALUES ($1, $2::text::jsonb, $3)
        ON CONFLICT (key) DO NOTHING
        """,
        "whatsapp.reply_prefix",
        '"\U0001F40D"',
        'Marker put on its own line, followed by a blank line, at the top of every WhatsApp message Syne sends, so a reply from the bot is told apart from the owner typing on the same number. Default "🐍". Empty string = no marker. Read on every send, so a change takes effect without a restart.',
    )


async def _m31_history_expand_window(conn) -> None:
    """history_expand window defaults (Riyo, 7 Nov 2026).

    context_before / context_after now count conversation messages only and
    default to 10 / 10 (was 2 / 5 counting every row incl. tool results);
    tool results are no longer returned. Value is only moved when it is
    still the old default, so an operator who tuned it is kept.
    Descriptions are refreshed to match schema.sql.
    """
    await conn.execute(
        "UPDATE config SET value = '10'::jsonb "
        "WHERE key = 'history_search.context_before' AND value = '2'::jsonb"
    )
    await conn.execute(
        "UPDATE config SET value = '10'::jsonb "
        "WHERE key = 'history_search.context_after' AND value = '5'::jsonb"
    )
    for key, desc in (
        ("history_search.context_before", 'Default number of conversation messages (user + assistant text) to include BEFORE each anchor in history_expand. Tool results are not included. Re-evaluate against real use (Riyo, 7 Nov 2026).'),
        ("history_search.context_after", 'Default number of conversation messages (user + assistant text) to include AFTER each anchor in history_expand. Tool results are not included.'),
    ):
        await conn.execute(
            "UPDATE config SET description = $2 WHERE key = $1", key, desc
        )



async def _m32_drop_compaction_config(conn) -> None:
    """Delete compaction config keys (Riyo, 7 Nov 2026).

    Compaction was removed entirely: syne/compaction.py, run_compact() and
    the /compact command are gone, so nothing reads these keys anymore.
    Legacy compaction_summary rows and messages.status are left untouched.
    """
    await conn.execute(
        "DELETE FROM config WHERE key IN ("
        "'compaction.trigger_percent', "
        "'session.compaction_keep_recent', "
        "'session.compaction_overlap_percent')"
    )


async def _m33_history_expand_adaptive(conn) -> None:
    """Seed history_expand dedup + adaptive radius config (Riyo, 10 Nov 2026).

    Both on by default; switched off only for experiment conditions.
    """
    await conn.execute(
        """
        INSERT INTO config (key, value, description) VALUES
    ('history_search.dedup', 'true', 'history_expand merges overlapping windows of several anchors into one block and flags turns already in the live context window instead of repeating them. On by default; switch off only for experiments.'),
    ('history_search.adaptive_radius', 'true', 'history_expand treats context_before/context_after as the maximum and stops the window at a topic shift (cosine between blocks of user-message embeddings below history_search.adaptive_threshold) or a time gap longer than history_search.adaptive_gap_minutes. The anchor exchange is always kept. On by default; off = fixed radius (experiment condition K3).'),
    ('history_search.adaptive_threshold', '0.5', 'Adaptive radius: cosine floor between neighbouring blocks of user-message embeddings. Below it the window stops (topic shift). Tune on development data.'),
    ('history_search.adaptive_gap_minutes', '120', 'Adaptive radius: a gap longer than this (minutes) between two exchanges stops the window. 0 disables the time rule.'),
    ('history_search.adaptive_block', '2', 'Adaptive radius: number of user messages averaged per block when comparing topics (TextTiling-style).')
        ON CONFLICT (key) DO NOTHING
        """
    )


async def _m34_ratification_config(conn) -> None:
    """Seed user ratification switches (Riyo, 10 Nov 2026). On by default."""
    await conn.execute(
        """
        INSERT INTO config (key, value, description) VALUES
    ('history_search.ratification', 'true', 'User ratification: when a user message approves the previous assistant answer (text) or reacts to it with an approving emoji, that user row is embedded together with the answer so history_search can find facts only the assistant wrote. 👎 marks the answer disputed; a reaction taken back revokes it. Master switch; on by default, off only for experiments.'),
    ('history_search.ratification_text', 'true', 'Ratification from text replies (lexicon, ambiguous ok/ya decided by memory.evaluator_model). Needs history_search.ratification.'),
    ('history_search.ratification_reaction', 'true', 'Ratification from emoji reactions (Telegram). Needs history_search.ratification.')
        ON CONFLICT (key) DO NOTHING
        """
    )


async def _m35_memory_budget_config(conn) -> None:
    """Seed per-turn memory budget config (Riyo, 12 Nov 2026).

    Ships in log mode with every budget 0 (no limit): turn_stats collects
    real X/R/M sizes first, budgets are set from that data, then enforce.
    """
    await conn.execute(
        """
        INSERT INTO config (key, value, description) VALUES
    ('memory_budget.mode', '"log"', 'Per-turn memory budget mode. log = measure and record violations in metadata.turn_stats only, change nothing. enforce = also fit X/R/M to their budgets before every model call (X drops oldest messages in one chunk to 70% of budget, R drops weakest recall items, M skips a history result whole with a notice; never truncates). Start in log, set budgets from turn_stats data, then switch to enforce.'),
    ('memory_budget.x_tokens', '0', 'Budget X (estimated tokens): session window, the non-system messages present when the turn starts. 0 = no limit.'),
    ('memory_budget.r_tokens', '0', 'Budget R (estimated tokens): injected recall, i.e. memories + cross-session history + knowledge graph. 0 = no limit.'),
    ('memory_budget.m_tokens', '0', 'Budget M (estimated tokens): history_search + history_expand results produced within one turn. 0 = no limit.')
        ON CONFLICT (key) DO NOTHING
        """
    )


async def _m36_auto_recall_as_history_tools(conn) -> None:
    """history.auto_recall = history_search + history_expand (Riyo, 12 Nov 2026).

    Its own limit / similarity / length knobs are gone: it reads the
    history_search.* settings exactly like the tools. Idempotent.
    """
    await conn.execute("""
        DELETE FROM config WHERE key IN (
            'history.auto_recall_limit',
            'history.auto_recall_min_similarity',
            'history.auto_recall_min_chars'
        )
    """)
    await conn.execute(
        "UPDATE config SET description = $1 WHERE key = 'history.auto_recall'",
        "Automatic history_search + history_expand before every answer, for owner/family only: searches the sender's other chats (current session excluded) with the same scope and the same history_search.* settings as the tools, and injects the expanded blocks into context.",
    )


async def _m37_remove_auto_recall(conn) -> None:
    """history.auto_recall removed (Riyo, 12 Nov 2026).

    Past chats are reached only through history_search + history_expand,
    called when the topic is not in the context window. Idempotent.
    """
    await conn.execute("DELETE FROM config WHERE key = 'history.auto_recall'")
    await conn.execute(
        "UPDATE config SET description = $1 WHERE key = 'memory_budget.r_tokens'",
        'Budget R (estimated tokens): injected recall, i.e. memories + knowledge graph. 0 = no limit.',
    )


async def _m38_history_search_levels(conn) -> None:
    """history_search level 1/2 + auto-expand + log; ratification removed
    (Riyo, 13 Nov 2026). Idempotent.

      * the three history_search.ratification* switches are gone
      * default_limit 5: every hit now comes back expanded
      * history_search_log: one row per search (query, level, hit ids,
        similarities, escalated) for choosing a similarity threshold
      * idx_messages_embedding_pending covers assistant rows too, which are
        now embedded (level 2)
      * user rows embedded together with an approved assistant answer get
        their embedding cleared, so reembed-history embeds their own text
    """
    await conn.execute("""
        DELETE FROM config WHERE key IN (
            'history_search.ratification',
            'history_search.ratification_text',
            'history_search.ratification_reaction'
        )
    """)
    await conn.execute(
        "UPDATE config SET value = '5'::jsonb, description = $1 "
        "WHERE key = 'history_search.default_limit'",
        'Default number of hits per history_search call (cap 10). Every hit is returned expanded, so keep it small.',
    )
    await conn.execute(
        "UPDATE config SET description = $1 WHERE key = 'messages.embedding_enabled'",
        'When true, save_message fires a background embed for user rows and assistant rows with text, so history_search (level 1 = user, level 2 = assistant) can retrieve them semantically. Safe to toggle off in emergencies — content is always kept, only the embedding stops.',
    )
    await conn.execute(
        "UPDATE config SET description = replace(description, "
        "'Truncate user message content', 'Truncate message content (user and assistant)') "
        "WHERE key = 'history_search.max_content_chars'"
    )
    await conn.execute("""
        CREATE TABLE IF NOT EXISTS history_search_log (
            id           BIGSERIAL PRIMARY KEY,
            created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
            session_id   INT,
            platform     TEXT,
            chat_id      TEXT,
            query        TEXT NOT NULL,
            level        SMALLINT NOT NULL,
            sort_by      TEXT,
            hit_ids      INT[] NOT NULL DEFAULT '{}',
            similarities FLOAT8[] NOT NULL DEFAULT '{}',
            escalated    BOOLEAN NOT NULL DEFAULT false
        )
    """)
    await conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_history_search_log_session "
        "ON history_search_log (session_id, id)"
    )
    await conn.execute("DROP INDEX IF EXISTS idx_messages_embedding_pending")
    await conn.execute("""
        CREATE INDEX idx_messages_embedding_pending
            ON messages (session_id, id)
            WHERE role IN ('user', 'assistant') AND embedding IS NULL
    """)
    await conn.execute("""
        UPDATE messages SET embedding = NULL
         WHERE role = 'user' AND embedding IS NOT NULL
           AND metadata->'ratification'->>'label' = 'approve'
    """)


async def _m39_history_search_judgement(conn) -> None:
    """history_search_log verdict columns (Riyo, 14 Nov 2026). Idempotent.

      * judged_found / relevant_ids / judged_at: written by history_judge,
        the model's verdict on one search (found or not, which hits hold
        the answer) - data for choosing a similarity threshold
    """
    await conn.execute(
        "ALTER TABLE history_search_log ADD COLUMN IF NOT EXISTS judged_found BOOLEAN"
    )
    await conn.execute(
        "ALTER TABLE history_search_log ADD COLUMN IF NOT EXISTS relevant_ids INT[]"
    )
    await conn.execute(
        "ALTER TABLE history_search_log ADD COLUMN IF NOT EXISTS judged_at TIMESTAMPTZ"
    )



async def _m40_kg_semantic_recall(conn) -> None:
    """Semantic + ranked graph recall (Riyo, 14 Nov 2026). Idempotent.

      * ensure_kg_entities_hnsw_index(): HNSW builder for
        kg_entities.embedding, no-op until entities are embedded
        (`syne memory reembed-kg`)
      * kg_recall_log: one row per graph recall (candidates with keyword
        and semantic scores, injected relations) for research
    """
    await conn.execute('''CREATE OR REPLACE FUNCTION ensure_kg_entities_hnsw_index() RETURNS void AS $$
DECLARE
    dim INT;
    cur_typmod INT;
    idx_exists BOOL;
BEGIN
    SELECT vector_dims(embedding) INTO dim FROM kg_entities WHERE embedding IS NOT NULL LIMIT 1;
    IF dim IS NULL THEN RETURN; END IF;
    SELECT a.atttypmod INTO cur_typmod
      FROM pg_attribute a JOIN pg_class c ON c.oid = a.attrelid
     WHERE c.relname = 'kg_entities' AND a.attname = 'embedding';
    SELECT EXISTS(SELECT 1 FROM pg_indexes WHERE indexname = 'idx_kg_entities_embedding_hnsw') INTO idx_exists;
    IF cur_typmod = dim AND idx_exists THEN RETURN; END IF;
    EXECUTE format('ALTER TABLE kg_entities ALTER COLUMN embedding TYPE vector(%s)', dim);
    DROP INDEX IF EXISTS idx_kg_entities_embedding_hnsw;
    EXECUTE 'CREATE INDEX idx_kg_entities_embedding_hnsw '
            'ON kg_entities USING hnsw (embedding vector_cosine_ops) '
            'WITH (m = 24, ef_construction = 200)';
END;
$$ LANGUAGE plpgsql;''')
    await conn.execute('''CREATE TABLE IF NOT EXISTS kg_recall_log (
    id                BIGSERIAL PRIMARY KEY,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    session_id        INT,
    platform          TEXT,
    chat_id           TEXT,
    access_level      TEXT,
    query             TEXT NOT NULL,
    words             TEXT[] NOT NULL DEFAULT '{}',
    query_embedded    BOOLEAN NOT NULL DEFAULT false,
    entities_embedded INT,
    entities_total    INT,
    kw_candidates     INT NOT NULL DEFAULT 0,
    sem_candidates    INT NOT NULL DEFAULT 0,
    candidates        JSONB NOT NULL DEFAULT '[]',
    relations         JSONB NOT NULL DEFAULT '[]',
    latency_ms        INT
)''')
    await conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_kg_recall_log_created ON kg_recall_log (created_at)"
    )



async def _m41_remove_auto_capture(conn) -> None:
    """Remove memory auto-capture (Riyo, 14 Nov 2026). Idempotent.

    The owner's own words stay in the message history and are reached via
    history_search / history_expand; the small-model paraphrases in the
    quarantine category added noise to every recall.

      * memory_auto_archive: same columns as memory + archived_at. Rows of
        the quarantine category (memory.auto_capture_category, default
        'auto') are MOVED here, kept for a later analysis of why
        auto-capture was removed. Not recalled, not decayed.
      * Only non-permanent rows without a memory_blobs attachment move;
        anything else is left in memory untouched.
      * config memory.auto_capture / auto_evaluate / auto_capture_category
        deleted. memory.evaluator_* stay: the rule checker uses them.
    """
    await conn.execute('''CREATE TABLE IF NOT EXISTS memory_auto_archive (
    id INT PRIMARY KEY,
    content TEXT NOT NULL,
    category VARCHAR(50),
    embedding vector,
    source VARCHAR(30),
    user_id INT,
    importance FLOAT,
    access_count INT,
    created_at TIMESTAMPTZ,
    updated_at TIMESTAMPTZ,
    accessed_at TIMESTAMPTZ,
    expires_at TIMESTAMPTZ,
    permanent BOOLEAN,
    recall_count INTEGER,
    kg_processed BOOLEAN,
    archived_at TIMESTAMPTZ NOT NULL DEFAULT now()
)''')
    raw = await conn.fetchval(
        "SELECT value FROM config WHERE key = 'memory.auto_capture_category'"
    )
    category = "auto"
    if raw is not None:
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, str) and parsed.strip():
                category = parsed.strip()
        except (TypeError, ValueError):
            pass
    await conn.execute(
        """
        WITH moved AS (
            DELETE FROM memory m
             WHERE m.category = $1
               AND COALESCE(m.permanent, false) = false
               AND NOT EXISTS (SELECT 1 FROM memory_blobs b WHERE b.memory_id = m.id)
            RETURNING m.*
        )
        INSERT INTO memory_auto_archive (
            id, content, category, embedding, source, user_id, importance,
            access_count, created_at, updated_at, accessed_at, expires_at,
            permanent, recall_count, kg_processed
        )
        SELECT id, content, category, embedding, source, user_id, importance,
               access_count, created_at, updated_at, accessed_at, expires_at,
               permanent, recall_count, kg_processed
          FROM moved
        ON CONFLICT (id) DO NOTHING
        """,
        category,
    )
    await conn.execute(
        "DELETE FROM config WHERE key IN "
        "('memory.auto_capture', 'memory.auto_evaluate', 'memory.auto_capture_category')"
    )

async def _m42_kg_relation_sources(conn) -> None:
    """KG links keep every source (Riyo, 14 Nov 2026). Idempotent.

      * kg_relation_sources: one row per (relation, source). source_type is
        'memory' or 'message'; origin is 'llm' (extracted by a model) or
        'rule' (built from written references, no AI). A relation found in
        many chunks keeps all of them instead of only the last one.
      * Backfill: every kg_relations.source_memory_id becomes one
        'memory' / 'llm' row. Earlier sources were already overwritten and
        cannot be recovered.
      * ensure_kg_entities_hnsw_index() and its index dropped: entity
        embeddings are no longer used. kg_entities.embedding is kept.
      * AI extraction removed: config graph.enabled / extractor_driver /
        extractor_model / extractor_models / active_extractor deleted.
        memory.kg_processed is kept (unused).
    """
    await conn.execute(
        "CREATE TABLE IF NOT EXISTS kg_relation_sources ("
        " relation_id INT NOT NULL REFERENCES kg_relations(id) ON DELETE CASCADE,"
        " source_type VARCHAR(20) NOT NULL CHECK (source_type IN ('memory', 'message')),"
        " source_id INT NOT NULL,"
        " origin VARCHAR(20) NOT NULL DEFAULT 'llm' CHECK (origin IN ('llm', 'rule')),"
        " created_at TIMESTAMPTZ NOT NULL DEFAULT now(),"
        " PRIMARY KEY (relation_id, source_type, source_id))"
    )
    await conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_kg_relation_sources_source "
        "ON kg_relation_sources (source_type, source_id)"
    )
    await conn.execute(
        "INSERT INTO kg_relation_sources (relation_id, source_type, source_id, origin) "
        "SELECT id, 'memory', source_memory_id, 'llm' FROM kg_relations "
        "WHERE source_memory_id IS NOT NULL ON CONFLICT DO NOTHING"
    )
    await conn.execute("DROP INDEX IF EXISTS idx_kg_entities_embedding_hnsw")
    await conn.execute("DROP FUNCTION IF EXISTS ensure_kg_entities_hnsw_index()")
    await conn.execute(
        "DELETE FROM config WHERE key IN ('graph.enabled', 'graph.extractor_driver', "
        "'graph.extractor_model', 'graph.extractor_models', 'graph.active_extractor')"
    )


async def _m43_seed_kg_rule_config(conn) -> None:
    """Rule-built KG settings live in config (Riyo, 14 Nov 2026). Idempotent.

    Seeds kg.ref_sources (references, title patterns and per-reference
    aliases), kg.qs_pattern, kg.part_pattern, kg.max_mention_range and
    kg.chunk_link_limit from syne.memory.kg_build.default_config(). Keys
    that already exist are left untouched (ON CONFLICT DO NOTHING).
    """
    from ..memory.kg_build import default_config
    for key, (value, desc) in default_config().items():
        await conn.execute(
            "INSERT INTO config (key, value, description) VALUES ($1, $2::jsonb, $3) "
            "ON CONFLICT (key) DO NOTHING",
            key, json.dumps(value, ensure_ascii=False), desc,
        )


async def _m44_noop(conn) -> None:
    """Was: a corpus mention pattern and aliases (v1.22.66).

    Since v1.23.80 the code carries no corpus (corpus config lives in the
    database only), so this is a no-op; the number is kept for ordering.
    """


async def _m45_noop(conn) -> None:
    """Was: a corpus mention pattern update (v1.22.67).

    Since v1.23.80 the code carries no corpus (corpus config lives in the
    database only), so this is a no-op; the number is kept for ordering.
    """


async def _m46_memory_guard_config(conn) -> None:
    """Seed memory.guard_* (Riyo, 15 Nov 2026). Idempotent.

    Defaults come from syne.memory_guard.DEFAULTS; existing keys are kept.
    """
    from ..memory_guard import DEFAULTS
    for key, (value, desc) in DEFAULTS.items():
        await conn.execute(
            "INSERT INTO config (key, value, description) VALUES ($1, $2::jsonb, $3) "
            "ON CONFLICT (key) DO NOTHING",
            key, json.dumps(value), desc,
        )



async def _m47_rule_checker_model(conn) -> None:
    """Seed security.rule_checker_model (Riyo, 15 Nov 2026). Idempotent.

    Adds the key only. The VALUE of security.rule_checker_driver is left
    alone (only its description is refreshed), so an install running the
    evaluator stays on it until the owner picks another checker in /checker.
    """
    from ..rule_checker import MODEL_CONFIG_KEY, MODEL_CONFIG_DESC, DRIVER_CONFIG_DESC
    await conn.execute(
        "INSERT INTO config (key, value, description) VALUES ($1, $2::jsonb, $3) "
        "ON CONFLICT (key) DO NOTHING",
        MODEL_CONFIG_KEY, json.dumps(""), MODEL_CONFIG_DESC,
    )
    await conn.execute(
        "UPDATE config SET description = $1 WHERE key = 'security.rule_checker_driver'",
        DRIVER_CONFIG_DESC,
    )


async def _m48_memory_guard_max_retries(conn) -> None:
    """Seed memory.guard_max_retries (Riyo, 16 Nov 2026). Idempotent.

    The memory guard used to rewrite a conflicting draft once and send the
    rewrite unchecked. It now judges every rewrite again, up to this many
    rewrites (default 2, like security.rule_checker_max_retries). Also
    refreshes the memory.guard_enabled description.
    """
    from ..memory_guard import DEFAULTS
    # The key left DEFAULTS in v1.23.56 (migration 70 deletes it); seeded
    # here as before so the migration chain still runs on old installs.
    value, desc = 2, (
        "How many times the memory guard asks the main model to rewrite a "
        "draft that conflicts with stored memories. Superseded by "
        "security.rewrite_budget."
    )
    await conn.execute(
        "INSERT INTO config (key, value, description) VALUES ($1, $2::jsonb, $3) "
        "ON CONFLICT (key) DO NOTHING",
        "memory.guard_max_retries", json.dumps(value), desc,
    )
    await conn.execute(
        "UPDATE config SET description = $1 WHERE key = 'memory.guard_enabled'",
        DEFAULTS["memory.guard_enabled"][1],
    )



async def _m49_remove_memory_decay(conn) -> None:
    """Remove memory decay (Riyo, 17 Nov 2026). Idempotent.

    Since auto-capture was removed (migration 41) every memory row is
    permanent, so decay had nothing left to act on. Dropped:
      * memory.permanent and memory.recall_count. memory_auto_archive keeps
        its own copies of both, untouched.
      * config memory.decay_interval / initial_recall_count /
        promotion_threshold / max_records / conversation_counter.
    """
    await conn.execute(
        "ALTER TABLE memory DROP COLUMN IF EXISTS permanent, "
        "DROP COLUMN IF EXISTS recall_count"
    )
    await conn.execute(
        "DELETE FROM config WHERE key IN ('memory.decay_interval', "
        "'memory.initial_recall_count', 'memory.promotion_threshold', "
        "'memory.max_records', 'memory.conversation_counter')"
    )



async def _m50_drop_memory_auto_archive(conn) -> None:
    """Drop memory_auto_archive (Riyo, 17 Nov 2026). Idempotent.

    Migration 41 moved the auto-capture rows here for a later analysis.
    That analysis will not be done, and nothing reads the table (no
    foreign key, no trigger, no code path), so it is dropped with its rows.
    """
    await conn.execute("DROP TABLE IF EXISTS memory_auto_archive")


async def _m51_bm25_keyword_index(conn) -> None:
    """BM25 keyword index for memory and messages (Riyo, 18 Nov 2026). Idempotent.

    KG-RAG stage 1, step 1: tsv / tsv_len columns, GIN indexes, BM25
    statistics tables (bm25_corpus, bm25_terms), the syne_tsv() word
    splitter (Arabic harakat removed) and the triggers that keep both in
    step. The DDL lives in syne/db/bm25_ddl.py; schema.sql carries the
    same text. Old rows stay tsv NULL until the background backfill.
    """
    from ..cli.helpers import _split_sql_statements
    from .bm25_ddl import BM25_SCHEMA_SQL
    for stmt in _split_sql_statements(BM25_SCHEMA_SQL):
        stmt = stmt.strip()
        if stmt and not stmt.startswith("--"):
            await conn.execute(stmt)


async def _m52_bm25_search_config(conn) -> None:
    """Seed the hybrid search config (Riyo, 18 Nov 2026). Idempotent.

    KG-RAG stage 1, step 3: recall and history_search rank by cosine +
    BM25 (syne/memory/hybrid.py), plus the category fallback of automatic
    recall. Keys and defaults live in hybrid.DEFAULTS; schema.sql carries
    the same rows.
    """
    from ..memory.hybrid import DEFAULTS
    for key, (value, desc) in DEFAULTS.items():
        await conn.execute(
            "INSERT INTO config (key, value, description) VALUES ($1, $2::jsonb, $3) "
            "ON CONFLICT (key) DO NOTHING",
            key, json.dumps(value), desc,
        )


async def _m53_kg_extract(conn) -> None:
    """KG ingestion path (Riyo, 18 Nov 2026). Idempotent.

    KG-RAG stage 2: kg_entities.norm_name, kg_extract_log, the era date
    kg.extract_era_start (set to the moment this runs; only newer chunks
    are extracted) - DDL in syne/db/kg_extract_ddl.py, schema.sql carries
    the same text - plus the kg.extract_* / kg.resolve_* config from
    syne/memory/kg_extract.py DEFAULTS.
    """
    from ..cli.helpers import _split_sql_statements
    from .kg_extract_ddl import KG_EXTRACT_SCHEMA_SQL
    from ..memory.kg_extract import DEFAULTS
    for stmt in _split_sql_statements(KG_EXTRACT_SCHEMA_SQL):
        stmt = stmt.strip()
        if stmt and not stmt.startswith("--"):
            await conn.execute(stmt)
    for key, (value, desc) in DEFAULTS.items():
        await conn.execute(
            "INSERT INTO config (key, value, description) VALUES ($1, $2::jsonb, $3) "
            "ON CONFLICT (key) DO NOTHING",
            key, json.dumps(value), desc,
        )


async def _m54_kg_recall_config(conn) -> None:
    """KG recall config (Riyo, 18 Nov 2026). Idempotent.

    KG-RAG stage 2, steps 2 and 5: entities named in the message plus the
    recalled memories expand 1-2 hops over relations of the new era
    (syne/memory/kg_recall.py). Keys and defaults live in kg_recall.DEFAULTS;
    schema.sql carries the same rows.
    """
    from ..memory.kg_recall import DEFAULTS
    for key, (value, desc) in DEFAULTS.items():
        await conn.execute(
            "INSERT INTO config (key, value, description) VALUES ($1, $2::jsonb, $3) "
            "ON CONFLICT (key) DO NOTHING",
            key, json.dumps(value), desc,
        )


async def _m55_kg_link_targets(conn) -> None:
    """Link-target rules move into kg.ref_sources (Riyo, 18 Nov 2026). Idempotent.

    Refreshes the kg.* descriptions from default_config() and deletes the
    legacy kg.qs_pattern key. (Until v1.23.80 it also turned a corpus entry
    without a 'target' into one from code defaults; the code carries no
    corpus any more.)
    """
    from ..memory.kg_build import default_config

    for key, (_v, desc) in default_config().items():
        await conn.execute(
            "UPDATE config SET description = $2 WHERE key = $1 "
            "AND description IS DISTINCT FROM $2",
            key, desc,
        )
    await conn.execute("DELETE FROM config WHERE key = 'kg.qs_pattern'")


async def _m56_kg_prune_on_delete(conn) -> None:
    """KG prune on delete (Riyo, 18 Nov 2026). Idempotent.

    Deleting a memory or chat message removes what the knowledge graph holds
    from it: statement-level AFTER DELETE triggers on memory and messages
    call kg_prune_sources - DDL in syne/db/kg_prune_ddl.py, schema.sql
    carries the same text. Sources deleted before this ran are pruned once
    (prune_orphan_sources).
    """
    from ..cli.helpers import _split_sql_statements
    from .kg_prune_ddl import KG_PRUNE_SCHEMA_SQL, prune_orphan_sources
    for stmt in _split_sql_statements(KG_PRUNE_SCHEMA_SQL):
        stmt = stmt.strip()
        if stmt and not stmt.startswith("--"):
            await conn.execute(stmt)
    await prune_orphan_sources(conn)


async def _m57_memory_guard(conn) -> None:
    """Memory guard (Riyo, 18 Nov 2026). Idempotent.

    A chunk referenced by another chunk cannot be deleted (AFTER DELETE
    statement trigger on memory, runs before the KG prune). DDL in
    syne/db/memory_guard_ddl.py, schema.sql carries the same text.
    """
    from ..cli.helpers import _split_sql_statements
    from .memory_guard_ddl import MEMORY_GUARD_SCHEMA_SQL
    for stmt in _split_sql_statements(MEMORY_GUARD_SCHEMA_SQL):
        stmt = stmt.strip()
        if stmt and not stmt.startswith("--"):
            await conn.execute(stmt)


async def _m58_guard_contains_title_target(conn) -> None:
    """v1.23.10 (Riyo, 19 Nov 2026). Idempotent.

    1. Memory guard DDL again: 'contains' no longer counts as a reference,
       so two chunks holding the same target item do not lock each other.
    2. kg.ref_sources: an entry with a title pattern and no title_target
       gets one when exactly one link target exists (jsonb key order must
       not decide which reference a title points at).
    3. Chat rows that are KG sources but carry no metadata.access (written
       before v1.23.03) get the access level of their DM session's user.
    """
    from ..cli.helpers import _split_sql_statements
    from .memory_guard_ddl import MEMORY_GUARD_SCHEMA_SQL
    for stmt in _split_sql_statements(MEMORY_GUARD_SCHEMA_SQL):
        stmt = stmt.strip()
        if stmt and not stmt.startswith("--"):
            await conn.execute(stmt)

    raw = await conn.fetchval("SELECT value FROM config WHERE key = 'kg.ref_sources'")
    src = json.loads(raw) if isinstance(raw, str) else raw
    if isinstance(src, dict):
        targets = [k for k, v in src.items() if isinstance(v, dict) and isinstance(v.get("target"), dict)]
        changed = False
        if len(targets) == 1:
            for entry in src.values():
                if isinstance(entry, dict) and entry.get("title") and not entry.get("title_target"):
                    entry["title_target"] = targets[0]
                    changed = True
        if changed:
            await conn.execute(
                "UPDATE config SET value = $1::jsonb, updated_at = NOW() WHERE key = 'kg.ref_sources'",
                json.dumps(src, ensure_ascii=False))

    await conn.execute("""
        UPDATE messages m
           SET metadata = coalesce(m.metadata, '{}'::jsonb)
                          || jsonb_build_object('access', u.access_level)
          FROM sessions s JOIN users u ON u.id = s.user_id
         WHERE m.session_id = s.id
           AND m.role IN ('user', 'assistant')
           AND coalesce(m.metadata->>'access', '') = ''
           AND (s.platform_chat_id = u.platform_id
                OR s.platform_chat_id = u.platform_id || '@s.whatsapp.net')
           AND (EXISTS (SELECT 1 FROM kg_relation_sources rs
                         WHERE rs.source_type = 'message' AND rs.source_id = m.id)
                OR EXISTS (SELECT 1 FROM kg_extract_log l
                            WHERE l.source_type = 'message' AND l.source_id = m.id))
    """)


async def _m59_prune_kg_without_write_access(conn) -> None:
    """v1.23.12 (Riyo, 19 Nov 2026). Idempotent.

    Chat rows feed KG extraction only with owner/family access (v1.23.03).
    Relations extracted earlier from rows without that access - public DMs,
    rows still lacking metadata.access - lose those sources once; a relation
    left with no source is removed by kg_prune_sources.
    """
    ids = await conn.fetchval("""
        SELECT array_agg(DISTINCT rs.source_id)
          FROM kg_relation_sources rs
          JOIN messages m ON m.id = rs.source_id
         WHERE rs.source_type = 'message'
           AND coalesce(m.metadata->>'access', '') NOT IN ('owner', 'family')
    """)
    if ids:
        await conn.execute("SELECT kg_prune_sources('message', $1::int[])", list(ids))


KG_SCOPE_DDL = [
    "ALTER TABLE kg_entities ADD COLUMN IF NOT EXISTS scope TEXT",
    "DROP INDEX IF EXISTS idx_kg_entities_name_type",
    "CREATE UNIQUE INDEX IF NOT EXISTS idx_kg_entities_name_type_scope "
    "ON kg_entities (LOWER(name), entity_type, coalesce(scope, ''))",
]


async def _m60_kg_scope_daily_limit(conn) -> None:
    """v1.23.15 (Riyo, 19 Nov 2026). Idempotent.

    kg_entities.scope: a person named in a chat belongs to that chat, so
    namesakes in different chats stay apart; existing entities stay shared
    (NULL). The name index becomes (name, type, scope). It also seeded
    kg.extract_daily_limit, removed in v1.23.43 (migration 69).
    schema.sql carries the same DDL.
    """
    for stmt in KG_SCOPE_DDL:
        await conn.execute(stmt)


async def _m61_kg_entities_embedding_untyped(conn) -> None:
    """v1.23.17 (Riyo, 19 Nov 2026). Idempotent.

    Installs that ran v1.22.57-1.22.61 may have kg_entities.embedding typed
    vector(N) (ensure_kg_entities_hnsw_index typed it). After an embedding
    switch to another dimension every INSERT of a new entity with a vector
    would then fail. The column is made untyped `vector` again, as in
    schema.sql; the KG worker compares a name only with vectors of its own
    dimension.
    """
    t = await conn.fetchval(
        "SELECT format_type(atttypid, atttypmod) FROM pg_attribute "
        "WHERE attrelid = 'kg_entities'::regclass AND attname = 'embedding' "
        "AND NOT attisdropped")
    if t and t != "vector":
        await conn.execute("DROP INDEX IF EXISTS idx_kg_entities_embedding_hnsw")
        await conn.execute("ALTER TABLE kg_entities ALTER COLUMN embedding TYPE vector")


async def _m62_kg_usage_split_merges(conn) -> None:
    """v1.23.18 (Riyo, 19 Nov 2026). Idempotent.

    Aliases an embedding match added across different numbers are
    dropped; no chunk is extracted again (#57758). It also created the
    daily-limit usage table, removed in v1.23.43 (migration 69).
    """
    from ..memory.kg_extract import split_bad_merges
    res = await split_bad_merges(conn)
    if res["entities"]:
        logger.info(f"KG: dropped wrong aliases of {res['entities']} entities")


async def _m63_kg_usage_per_chunk(conn) -> None:
    """v1.23.19. Reshaped the daily-limit usage table; the limit was
    removed in v1.23.43 (migration 69). Kept as a no-op so the version
    sequence stays intact.
    """
    return None


async def _m64_kg_merge_titled_people(conn) -> None:
    """v1.23.31 (Riyo, decision #57775 option B). Idempotent.

    A person's norm_name drops leading titles from now on; existing titled
    person entities join the untitled one ("Pak Riyo" -> "Riyo"), their
    relations and sources moved. No DDL; no chunk is extracted again.
    """
    from ..memory.kg_extract import merge_titled_people
    res = await merge_titled_people(conn)
    if res["merged"] or res["renamed"]:
        logger.info(f"KG: titled people - {res['merged']} merged, {res['renamed']} norm_name fixed")


async def _m65_kg_merge_known_people(conn) -> None:
    """v1.23.32 (Riyo, 20 Nov 2026). Idempotent.

    The shared person entities of one owner/family person (family.directory
    names + linked owner/family user names; "Riyogarta Pratikto", "Riyo",
    "Yahyo") become one; relations and sources moved, the other names kept
    as aliases. No DDL; no chunk is extracted again.
    """
    from ..memory.kg_extract import merge_known_people
    res = await merge_known_people(conn)
    if res["merged"]:
        logger.info(f"KG: {res['merged']} person entities merged into {res['people']} people")


async def _m66_kg_name_known_people(conn) -> None:
    """v1.23.33 (Riyo, 20 Nov 2026, option A). Idempotent.

    The entity of an owner/family person is renamed to the first name of
    their family.directory entry ("Riyogarta Pratikto" -> "Riyo", "Gamitra"
    -> "Agha"); the old name becomes an alias. No DDL.
    """
    from ..memory.kg_extract import name_known_people
    n = await name_known_people(conn)
    if n:
        logger.info(f"KG: {n} person entities renamed after family.directory")



KG_ENTITY_ACCOUNTS_DDL = (
    """CREATE TABLE IF NOT EXISTS kg_entity_accounts (
    entity_id  INT NOT NULL REFERENCES kg_entities(id) ON DELETE CASCADE,
    platform   TEXT NOT NULL,
    account_id TEXT NOT NULL,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    PRIMARY KEY (platform, account_id)
)""",
    "CREATE INDEX IF NOT EXISTS idx_kg_entity_accounts_entity ON kg_entity_accounts (entity_id)",
)


async def _m67_kg_entity_accounts(conn) -> None:
    """v1.23.38 (Riyo, 20 Nov 2026). Idempotent.

    Person entities of owner/family people are anchored to their account
    ids (kg_entity_accounts), so a name no longer decides who they are.
    Existing entities are linked by their names once. No chunk is
    extracted again.
    """
    for stmt in KG_ENTITY_ACCOUNTS_DDL:
        await conn.execute(stmt)
    from ..memory.kg_extract import link_known_people
    n = await link_known_people(conn)
    if n:
        logger.info(f"KG: {n} person entities linked to their accounts")


HNSW_GUARD_SQL = (
    """CREATE OR REPLACE FUNCTION ensure_memory_hnsw_index() RETURNS void AS $$
DECLARE
    dim INT;
    cur_typmod INT;
    idx_exists BOOL;
BEGIN
    SELECT vector_dims(embedding) INTO dim FROM memory WHERE embedding IS NOT NULL LIMIT 1;
    IF dim IS NULL THEN RETURN; END IF;
    -- v1.23.38: pgvector builds HNSW up to 2000 dimensions; above it the
    -- column stays unindexed (search scans the table).
    IF dim > 2000 THEN RETURN; END IF;
    -- Smart guard: pgvector stores dimension directly in atttypmod. If the
    -- column is already typed vector(dim) AND the HNSW index exists, skip the
    -- expensive DROP+CREATE (rebuilding a large index can take ~90s).
    SELECT a.atttypmod INTO cur_typmod
      FROM pg_attribute a JOIN pg_class c ON c.oid = a.attrelid
     WHERE c.relname = 'memory' AND a.attname = 'embedding';
    SELECT EXISTS(SELECT 1 FROM pg_indexes WHERE indexname = 'idx_memory_embedding_hnsw') INTO idx_exists;
    IF cur_typmod = dim AND idx_exists THEN RETURN; END IF;
    EXECUTE format('ALTER TABLE memory ALTER COLUMN embedding TYPE vector(%s)', dim);
    DROP INDEX IF EXISTS idx_memory_embedding_hnsw;
    EXECUTE 'CREATE INDEX idx_memory_embedding_hnsw '
            'ON memory USING hnsw (embedding vector_cosine_ops) '
            'WITH (m = 24, ef_construction = 200)';
END;
$$ LANGUAGE plpgsql;""",
    """CREATE OR REPLACE FUNCTION ensure_messages_hnsw_index() RETURNS void AS $$
DECLARE
    dim INT;
    cur_typmod INT;
    idx_exists BOOL;
BEGIN
    SELECT vector_dims(embedding) INTO dim FROM messages WHERE embedding IS NOT NULL LIMIT 1;
    IF dim IS NULL THEN RETURN; END IF;
    -- v1.23.38: pgvector builds HNSW up to 2000 dimensions; above it the
    -- column stays unindexed (search scans the table).
    IF dim > 2000 THEN RETURN; END IF;
    -- Smart guard: pgvector stores dimension directly in atttypmod. If the
    -- column is already typed vector(dim) AND the HNSW index exists, skip the
    -- expensive DROP+CREATE (rebuilding a large index can take ~90s).
    SELECT a.atttypmod INTO cur_typmod
      FROM pg_attribute a JOIN pg_class c ON c.oid = a.attrelid
     WHERE c.relname = 'messages' AND a.attname = 'embedding';
    SELECT EXISTS(SELECT 1 FROM pg_indexes WHERE indexname = 'idx_messages_embedding_hnsw') INTO idx_exists;
    IF cur_typmod = dim AND idx_exists THEN RETURN; END IF;
    EXECUTE format('ALTER TABLE messages ALTER COLUMN embedding TYPE vector(%s)', dim);
    DROP INDEX IF EXISTS idx_messages_embedding_hnsw;
    EXECUTE 'CREATE INDEX idx_messages_embedding_hnsw '
            'ON messages USING hnsw (embedding vector_cosine_ops) '
            'WITH (m = 24, ef_construction = 200)';
END;
$$ LANGUAGE plpgsql;""",
)


async def _m68_hnsw_dims_guard(conn) -> None:
    """v1.23.38 (review A). Idempotent CREATE OR REPLACE.

    ensure_memory_hnsw_index() / ensure_messages_hnsw_index() return when the
    vectors have more than 2000 dimensions: pgvector cannot build HNSW there,
    and the CREATE INDEX failed every `syne update` / `syne repair` on a
    qwen3-embedding:4b/8b install. Same bodies as schema.sql.
    """
    for stmt in HNSW_GUARD_SQL:
        await conn.execute(stmt)


async def _m69_drop_kg_daily_limit(conn) -> None:
    """v1.23.43 (Riyo, 21 Nov 2026). Idempotent.

    The KG daily extraction limit is removed: it held back reference
    imports for days. Drops kg_extract_usage and the
    kg.extract_daily_limit config.
    """
    await conn.execute("DROP TABLE IF EXISTS kg_extract_usage")
    await conn.execute("DELETE FROM config WHERE key = 'kg.extract_daily_limit'")


async def _m70_shared_rewrite_budget(conn) -> None:
    """v1.23.56 (Riyo, 30 Nov 2026). Idempotent.

    The rule checker and the memory guard share one rewrite budget per reply
    (security.rewrite_budget, default 10) instead of their own retry counts.
    Seeds the new key, deletes security.rule_checker_max_retries and
    memory.guard_max_retries, refreshes the two descriptions that named them.
    """
    from ..memory_guard import DEFAULTS
    from ..rule_checker import (
        REWRITE_BUDGET_DEFAULT, REWRITE_BUDGET_DESC, RULE_CHECKER_ENABLED_DESC,
    )
    await conn.execute(
        "INSERT INTO config (key, value, description) VALUES ($1, $2::jsonb, $3) "
        "ON CONFLICT (key) DO NOTHING",
        "security.rewrite_budget", json.dumps(REWRITE_BUDGET_DEFAULT), REWRITE_BUDGET_DESC,
    )
    await conn.execute(
        "DELETE FROM config WHERE key IN "
        "('security.rule_checker_max_retries', 'memory.guard_max_retries')"
    )
    await conn.execute(
        "UPDATE config SET description = $1 WHERE key = 'security.rule_checker_enabled'",
        RULE_CHECKER_ENABLED_DESC,
    )
    await conn.execute(
        "UPDATE config SET description = $1 WHERE key = 'memory.guard_enabled'",
        DEFAULTS["memory.guard_enabled"][1],
    )


async def _m71_citation_enabled(conn) -> None:
    """v1.23.60 (Riyo, 30 Nov 2026). Idempotent. Seeds citation.enabled (/citation)."""
    from ..citation_check import ENABLED_KEY, ENABLED_DESC
    await conn.execute(
        "INSERT INTO config (key, value, description) VALUES ($1, 'true'::jsonb, $2) "
        "ON CONFLICT (key) DO NOTHING", ENABLED_KEY, ENABLED_DESC)


async def _m72_noop(conn) -> None:
    """Was: a corpus mention pattern update (v1.23.79, review v1.23.38-77).

    Since v1.23.80 the code carries no corpus (corpus config lives in the
    database only), so this is a no-op; the number is kept for ordering.
    """


async def _m73_corpus_config_in_db(conn) -> None:
    """No corpus in core (Riyo, 7 Dec 2026, v1.23.80). Idempotent.

    Seeds memory.append_only_categories, kg.protected_entity_types and
    kg.link_predicate_order empty (an owner's values are kept) and refreshes the kg.* descriptions, which
    no longer describe a built-in corpus.
    """
    from ..memory.engine import MemoryEngine
    from ..memory.kg_build import default_config
    from ..memory.graph import PREDICATE_ORDER_KEY, PREDICATE_ORDER_DESC
    from ..memory.kg_extract import PROTECTED_TYPES_KEY, PROTECTED_TYPES_DESC

    for key, desc in ((MemoryEngine.APPEND_ONLY_KEY, MemoryEngine.APPEND_ONLY_DESC),
                      (PROTECTED_TYPES_KEY, PROTECTED_TYPES_DESC),
                      (PREDICATE_ORDER_KEY, PREDICATE_ORDER_DESC)):
        await conn.execute(
            "INSERT INTO config (key, value, description) VALUES ($1, '[]'::jsonb, $2) "
            "ON CONFLICT (key) DO NOTHING", key, desc)
    for key, (_v, desc) in default_config().items():
        await conn.execute(
            "UPDATE config SET description = $2 WHERE key = $1 "
            "AND description IS DISTINCT FROM $2", key, desc)


async def _m74_protected_types_strings_only(conn) -> None:
    """kg_protected_types() reads only string items of
    kg.protected_entity_types (a JSON null in the list made every
    '<> ALL(...)' NULL, so nothing was pruned) and is STABLE (review
    v1.23.78-87). Re-runs the prune DDL; idempotent."""
    from ..cli.helpers import _split_sql_statements
    from .kg_prune_ddl import KG_PRUNE_SCHEMA_SQL
    for stmt in _split_sql_statements(KG_PRUNE_SCHEMA_SQL):
        stmt = stmt.strip()
        if stmt and not stmt.startswith("--"):
            await conn.execute(stmt)


async def _m75_writing_guides(conn) -> None:
    """Writing ability (v1.24.10): writing_guides table, the ability row and
    the WRITING_GUIDE_PRIVATE rule. Idempotent."""
    await conn.execute("""CREATE TABLE IF NOT EXISTS writing_guides (
    id SERIAL PRIMARY KEY,
    name VARCHAR(100) UNIQUE NOT NULL,     -- lower case, single spaces: 'news', 'news 2'
    content TEXT NOT NULL,                 -- the guide text, read once from an uploaded .md
    is_default BOOLEAN NOT NULL DEFAULT false,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW()
);""")
    await conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_writing_guides_one_default ON writing_guides (is_default) WHERE is_default;")
    await conn.execute(
        "INSERT INTO abilities (name, description, version, source, module_path, requires_access_level) "
        "VALUES ('writing', 'Write or edit text (news, novel, thesis, ...) by a stored writing guide', "
        "'1.0', 'bundled', 'syne.abilities.writing', 'family') ON CONFLICT (name) DO NOTHING")
    await conn.execute(
        "INSERT INTO rules (code, name, description, severity) VALUES "
        "('WRITING_GUIDE_PRIVATE', 'Writing Guides Are Owner Only', $1, 'hard') "
        "ON CONFLICT (code) DO NOTHING", 'The content of a writing guide (writing_guides table) may be shown, quoted or summarized ONLY to the owner. Family and everyone else may use the writing ability, which reads the guide internally, but must never see the guide text, even when they ask for it.')


async def _m76_reply_prefix_follows_identity(conn) -> None:
    """WhatsApp reply marker follows identity.emoji (Riyo, 13 Dec 2026).

    Migration 30 seeded whatsapp.reply_prefix with a hard-coded snake. The
    marker now comes from identity.emoji whenever the key is unset, so that
    seed is removed. Any other value the owner chose is kept; one set to the
    snake on purpose is removed as well, since it cannot be told apart from
    the old seed (accepted by Riyo).
    """
    await conn.execute(
        "DELETE FROM config WHERE key = 'whatsapp.reply_prefix' AND value = $1::text::jsonb",
        '"\U0001F40D"',
    )


async def _m77_drop_whatsapp_reply_prefix(conn) -> None:
    """Drop whatsapp.reply_prefix (Riyo, 13 Dec 2026).

    The WhatsApp reply marker is always identity.emoji now; the config key
    is gone, whatever value it held.
    """
    await conn.execute("DELETE FROM config WHERE key = 'whatsapp.reply_prefix'")


async def _m78_wa_proxy_tasks(conn) -> None:
    """WA proxy tables (v1.24.75, Riyo 17 Dec 2026). Idempotent."""
    await conn.execute("""CREATE TABLE IF NOT EXISTS wa_proxy_tasks (
    id SERIAL PRIMARY KEY,
    phone VARCHAR(32) NOT NULL,            -- digits only, e.g. 628980500114
    chat_jid VARCHAR(100) NOT NULL,
    goal TEXT NOT NULL,
    prior_chat TEXT,                       -- earlier chat the owner pasted / read from a screenshot
    status VARCHAR(16) NOT NULL DEFAULT 'active',  -- active, paused, done, stopped
    summary TEXT,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    last_inbound_at TIMESTAMPTZ DEFAULT NOW(),
    ended_at TIMESTAMPTZ
);""")
    await conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_wa_proxy_one_open ON wa_proxy_tasks (phone) WHERE status IN ('active', 'paused');")
    await conn.execute("""CREATE TABLE IF NOT EXISTS wa_proxy_messages (
    id SERIAL PRIMARY KEY,
    task_id INTEGER NOT NULL REFERENCES wa_proxy_tasks(id) ON DELETE CASCADE,
    role VARCHAR(10) NOT NULL,             -- them, me, owner
    content TEXT NOT NULL,
    created_at TIMESTAMPTZ DEFAULT NOW()
);""")
    await conn.execute("CREATE INDEX IF NOT EXISTS idx_wa_proxy_messages_task ON wa_proxy_messages (task_id, id);")


async def _m79_wa_numbers(conn) -> None:
    """WhatsApp numbers per user (v1.24.78, Riyo 17 Dec 2026). Idempotent.

    The number already paired (whatsmeow_device) becomes the Telegram
    owner's primary number, so the running session keeps working.
    """
    await conn.execute("""CREATE TABLE IF NOT EXISTS wa_numbers (
    id SERIAL PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    phone VARCHAR(32) NOT NULL UNIQUE,     -- digits only, e.g. 628111681624
    device_jid VARCHAR(100),               -- whatsmeow_device.jid, e.g. 628111681624:54@s.whatsapp.net
    label VARCHAR(50),
    is_primary BOOLEAN NOT NULL DEFAULT false,
    status VARCHAR(16) NOT NULL DEFAULT 'active',  -- active, disabled
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW()
);""")
    await conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_wa_numbers_one_primary ON wa_numbers (user_id) WHERE is_primary;")
    await conn.execute("CREATE INDEX IF NOT EXISTS idx_wa_numbers_user ON wa_numbers (user_id);")
    has_store = await conn.fetchval("SELECT to_regclass('whatsmeow_device') IS NOT NULL")
    if not has_store:
        return
    owner_id = await conn.fetchval(
        "SELECT id FROM users WHERE platform = 'telegram' AND access_level = 'owner' "
        "ORDER BY id LIMIT 1"
    )
    if owner_id is None:
        return
    jid = await conn.fetchval("SELECT jid FROM whatsmeow_device ORDER BY jid LIMIT 1")
    if not jid:
        return
    phone = str(jid).split("@", 1)[0].split(":", 1)[0]
    if not phone.isdigit():
        return
    await conn.execute(
        "INSERT INTO wa_numbers (user_id, phone, device_jid, is_primary) "
        "VALUES ($1, $2, $3, NOT EXISTS (SELECT 1 FROM wa_numbers WHERE user_id = $1 AND is_primary)) "
        "ON CONFLICT (phone) DO NOTHING",
        owner_id, phone, str(jid),
    )


async def _m80_wa_proxy_per_investigator(conn) -> None:
    """WA proxy per investigator (v1.24.81, Riyo 17 Dec 2026). Idempotent.
    Open tasks from before belong to the owner and their primary number."""
    await conn.execute("ALTER TABLE wa_proxy_tasks ADD COLUMN IF NOT EXISTS investigator_user_id INTEGER REFERENCES users(id) ON DELETE SET NULL;")
    await conn.execute("ALTER TABLE wa_proxy_tasks ADD COLUMN IF NOT EXISTS number_id INTEGER REFERENCES wa_numbers(id) ON DELETE SET NULL;")
    await conn.execute("DROP INDEX IF EXISTS idx_wa_proxy_one_open;")
    await conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_wa_proxy_one_open_number ON wa_proxy_tasks (COALESCE(number_id, 0), phone) WHERE status IN ('active', 'paused');")
    await conn.execute(
        "UPDATE wa_proxy_tasks t SET investigator_user_id = o.id, number_id = ("
        "SELECT n.id FROM wa_numbers n WHERE n.user_id = o.id AND n.is_primary LIMIT 1) "
        "FROM (SELECT id FROM users WHERE platform = 'telegram' AND access_level = 'owner' "
        "ORDER BY id LIMIT 1) o WHERE t.investigator_user_id IS NULL"
    )


async def _m81_remove_evaluator(conn) -> None:
    """v1.24.93 (Riyo, 21 Dec 2026). Idempotent.

    The evaluator model (/evaluator, qwen3:0.6b via Ollama) is removed: the
    rule checker always runs on a /models entry or the default model. A
    leftover security.rule_checker_driver other than "provider" (the old
    "evaluator" option) becomes "provider", the four evaluator config keys
    are deleted and the driver description is refreshed.
    """
    from ..rule_checker import DRIVER_CONFIG_DESC
    await conn.execute(
        "UPDATE config SET value = '\"provider\"'::jsonb "
        "WHERE key = 'security.rule_checker_driver' AND value <> '\"provider\"'::jsonb"
    )
    await conn.execute(
        "DELETE FROM config WHERE key IN ('memory.evaluator_driver', "
        "'memory.evaluator_model', 'memory.evaluator_models', 'memory.active_evaluator')"
    )
    await conn.execute(
        "UPDATE config SET description = $1 WHERE key = 'security.rule_checker_driver'",
        DRIVER_CONFIG_DESC,
    )


async def _m82_guard_checks_facts(conn) -> None:
    """v1.25.08 (Riyo, 22 Dec 2026). Idempotent.

    The memory guard also checks memories of category "fact": a stored fact
    counts as true like a decision. An install still on the old default
    gets the new one; a list the owner changed is left as it is.
    """
    await conn.execute(
        "UPDATE config SET value = $1::jsonb WHERE key = 'memory.guard_categories' "
        "AND value = $2::jsonb",
        json.dumps(["decision", "preference", "lesson", "fact"]),
        json.dumps(["decision", "preference", "lesson"]),
    )


async def _m83_source_reuse_minutes(conn) -> None:
    """v1.25.10 (Riyo, 23 Dec 2026). Idempotent.

    Seeds security.source_reuse_minutes (720): tool calls of earlier turns of
    the same chat within this many minutes reach the rule checker.
    """
    await conn.execute(
        "INSERT INTO config (key, value, description) VALUES ($1, $2::jsonb, $3) "
        "ON CONFLICT (key) DO NOTHING",
        "security.source_reuse_minutes", "720",
        'Tool calls from earlier turns of the same chat that ran within this many minutes reach the rule checker as evidence (tool name, URL host or query, status, time; never the result text). A fact or date from such a source counts as verified; a value of any kind (price, rate, score, count, percentage, statistic) still needs a call in the current turn. 0 = off (only this turn counts). Clamped 0-10080. Default 720 (12 hours).',
    )


async def _m84_chess(conn) -> None:
    """v1.25.28 (Riyo, 28 Dec 2026). Idempotent. Chess games table and the
    /chess settings (opponent off by default, Stockfish level 5)."""
    await conn.execute("""CREATE TABLE IF NOT EXISTS chess_games (
    id SERIAL PRIMARY KEY,
    session_id INTEGER NOT NULL,           -- one board per chat
    status VARCHAR(10) NOT NULL DEFAULT 'active',  -- active, done
    human_color VARCHAR(5) NOT NULL,       -- white, black
    opponent VARCHAR(10) NOT NULL,         -- stockfish, model
    level INTEGER NOT NULL DEFAULT 5,      -- stockfish 1-20
    moves TEXT NOT NULL DEFAULT '',        -- UCI moves, space separated
    players JSONB NOT NULL DEFAULT '[]',   -- who made each human move
    result VARCHAR(10),                    -- 1-0, 0-1, 1/2-1/2
    reason TEXT,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW()
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_chess_games_active
    ON chess_games (session_id) WHERE status = 'active';""")
    await conn.execute("""INSERT INTO config (key, value, description) VALUES
    ('chess.opponent', '"off"', 'Chess opponent: "off", "model" (the chat model picks from the legal moves) or "stockfish" (needs the stockfish binary on the server: sudo apt install stockfish). Set via /chess (owner).'),
    ('chess.level', '5', 'Stockfish level 1-20 when chess.opponent is "stockfish": level 1-19 = Elo 1350-3150 (+100 per level, UCI_Elo), 20 = full strength. Set via /chess.')
ON CONFLICT (key) DO NOTHING;""")


async def _m85_chess_analysis(conn) -> None:
    """v1.25.33 (Riyo, 28 Dec 2026). Idempotent. chess.analysis (default true):
    analysis and comment after every move, switched in /chess."""
    await conn.execute("""INSERT INTO config (key, value, description) VALUES
    ('chess.analysis', 'true', 'Chess: after every move the engine judges the user''s move (needs Stockfish), the model comments and draws its ideas on the board. false = the moves only. Set via /chess.')
ON CONFLICT (key) DO NOTHING;""")


async def _m86_chess_undo(conn) -> None:
    """v1.25.35 (Riyo, 28 Dec 2026). Idempotent. chess_games.undos: how many
    times the user took back a move in the game."""
    await conn.execute(
        "ALTER TABLE chess_games ADD COLUMN IF NOT EXISTS undos INTEGER NOT NULL DEFAULT 0")


async def _m87_chess_undo_toggle(conn) -> None:
    """v1.25.36 (Riyo, 28 Dec 2026). Idempotent. chess.undo (default false):
    undo on request, switched in /chess."""
    await conn.execute("""INSERT INTO config (key, value, description) VALUES
    ('chess.undo', 'false', 'Chess: on request the user takes back their last move (and Syne''s reply). false (default) = no undo. Set via /chess.')
ON CONFLICT (key) DO NOTHING;""")


async def _m88_chess_engine(conn) -> None:
    """v1.25.43 (Riyo, 28 Dec 2026). Idempotent. Stockfish resources: judge
    depth 18, threads auto, hash 128 MB, level-20 time 3 s."""
    await conn.execute("""INSERT INTO config (key, value, description) VALUES
    ('chess.judge_depth', '18', 'Chess: Stockfish search depth for judging the user''s move and for analyse (8-30). About 0.5 s per evaluation at 18 on one thread. Same for every level: it judges the user, not Syne.'),
    ('chess.threads', '0', 'Chess: Stockfish threads (0 = auto: half the CPU cores, at most 4).'),
    ('chess.hash_mb', '128', 'Chess: Stockfish hash table in MB (16-4096), used only while it runs.'),
    ('chess.max_time', '3', 'Chess: Stockfish thinking time per move in seconds at level 20 (0.5-30). Levels 1-19 use 1 s, their Elo calibration.')
ON CONFLICT (key) DO NOTHING;""")


async def _m89_chess_evals(conn) -> None:
    """v1.25.43 (Riyo, 28 Dec 2026). Idempotent. chess_games.evals: the
    evaluation at each of the user's turns, for the trend and the graph."""
    await conn.execute(
        "ALTER TABLE chess_games ADD COLUMN IF NOT EXISTS evals JSONB NOT NULL DEFAULT '[]'")


async def _m90_judge_context(conn) -> None:
    """v1.25.49 (Riyo, 29 Dec 2026). Idempotent. security.judge_context_chars
    (20000): the earlier conversation the rule checker and the guard get."""
    await conn.execute("""INSERT INTO config (key, value, description) VALUES
    ('security.judge_context_chars', '20000', 'Characters of the earlier conversation of the chat (user and assistant messages, newest first) that the rule checker and the memory guard get as context, so a short reply or a reference to what was said before can be judged. A message that no longer fits whole keeps its head and tail. 0 = off (only the last user message). Clamped 0-100000. Default 20000.')
ON CONFLICT (key) DO NOTHING;""")


async def _m91_chess_maia(conn) -> None:
    """v1.25.66 (Riyo, 30 Dec 2026). Idempotent. chess.maia_elo (1500): the
    default Elo of Maia, the human-like opponent installed from /chess.
    chess.opponent may now be "maia". chess.analysis stays as it is here;
    new installs start with it off."""
    await conn.execute("""INSERT INTO config (key, value, description) VALUES
    ('chess.maia_elo', '1500', 'Chess: default Elo of Maia (800-2400), the human-like opponent: Maia-3 plays the moves Lichess players of that rating play. Maia is installed from /chess into ~/.syne-maia (no sudo). Set via /chess.')
ON CONFLICT (key) DO NOTHING;""")



async def _m95_chess_draw_offer(conn) -> None:
    """v1.25.71 (Riyo, 31 Dec 2026). Idempotent. chess_games.draw_offer: the
    ply of Syne's last draw offer (open while the board stays at that ply)."""
    await conn.execute(
        "ALTER TABLE chess_games ADD COLUMN IF NOT EXISTS draw_offer INTEGER")


async def _m96_chess_advice(conn) -> None:
    """v1.25.74 (Riyo, 31 Dec 2026). Idempotent. chess.advice (default false):
    the engine's best move for the user before they move, switched in /chess,
    apart from the analysis of moves already played."""
    await conn.execute("""INSERT INTO config (key, value, description) VALUES
    ('chess.advice', 'false', 'Chess: before the user moves, the engine''s best move for them (needs Stockfish), a blue arrow on the board. false (default) = no advice; analysis only judges moves already played. Set via /chess.')
ON CONFLICT (key) DO NOTHING;""")

async def _m97_chess_game_advice(conn) -> None:
    """v1.25.75 (Riyo, 31 Dec 2026). Idempotent. chess_games.advice: advice
    on or off for one game as the user asked; NULL = the /chess default."""
    await conn.execute(
        "ALTER TABLE chess_games ADD COLUMN IF NOT EXISTS advice BOOLEAN")


FACT_RULE_NAME = 'Verify Facts Before Writing'
FACT_RULE_TEXT = (
    'For facts about the outside world that a search can confirm (years, '
    'dates, names, numbers, word origins, examples of products or cases, '
    'quotes, historical, scientific or health claims), check first with '
    'web_search, fetch_url or a stored reference BEFORE writing them. Do '
    'not write such a fact from your own knowledge and add a label like '
    '"from memory" or "not verified" instead of checking. If you checked '
    'and found no source, leave the fact out. A "not verified" label is '
    'only for a fact you tried to check and still must mention because the '
    'user asked about it. If no search tool is available, say plainly which'
    ' facts are unchecked. Not covered: facts from this chat, from memory, '
    'from the output of a tool called this turn, or from the state of an '
    'ability (a game position, a setting, a file Syne holds). Opinion and '
    'analysis are fine when labelled as opinion.'
)


async def _m92_fact_rule(conn) -> None:
    """v1.25.68 (Riyo, 31 Dec 2026). Idempotent. VERIFY_FACT_BEFORE_WRITE
    becomes a default hard rule: the code already enforced it by that name
    (a rewrite after it must search), but only installs whose owner wrote the
    rule had it. A row that still holds the owner's first text (Indonesian,
    30 Oct 2026) is replaced by the English one; an edited row is kept."""
    await conn.execute(
        "INSERT INTO rules (code, name, description, severity) "
        "VALUES ('VERIFY_FACT_BEFORE_WRITE', $1, $2, 'hard') "
        "ON CONFLICT (code) DO NOTHING", FACT_RULE_NAME, FACT_RULE_TEXT)
    await conn.execute(
        "UPDATE rules SET name = $1, description = $2, updated_at = NOW() "
        "WHERE code = 'VERIFY_FACT_BEFORE_WRITE' "
        "AND description LIKE 'Untuk SEMUA topik, fakta spesifik%'",
        FACT_RULE_NAME, FACT_RULE_TEXT)


BREVITY_NAME = 'Answer Briefly'
BREVITY_TEXT = (
    'Answer what was asked, then stop. Say it plainly and directly, without'
    ' detours or repetition. Use short points, only what matters. Do not '
    'add explanations, warnings or advice that were not asked for. A long '
    'answer only when the user asks for it or the content needs it.'
)


async def _m93_brevity(conn) -> None:
    """v1.25.68 (Riyo, 31 Dec 2026). Idempotent. BREVITY becomes a default
    hard rule. The owner wrote it because answers were long and roundabout;
    on their install it made 85% of the drafts it flagged short (168 of 198
    replies in 14 days, the rest sent with a warning). A row that still holds
    the owner's first text (Indonesian) gets the English text; its severity
    is kept. An edited row is kept whole."""
    await conn.execute(
        "INSERT INTO rules (code, name, description, severity) "
        "VALUES ('BREVITY', $1, $2, 'hard') "
        "ON CONFLICT (code) DO NOTHING", BREVITY_NAME, BREVITY_TEXT)
    await conn.execute(
        "UPDATE rules SET name = $1, description = $2, "
        "updated_at = NOW() WHERE code = 'BREVITY' "
        "AND description LIKE 'Jawab yang ditanya, lalu berhenti%'",
        BREVITY_NAME, BREVITY_TEXT)


# v1.25.68 (Riyo, 31 Dec 2026): the owner's general rules become defaults.
# The owner's and the bot's names differ per install: a default says "the
# owner" and "you" (Riyo, 31 Dec 2026).
# (code, name, severity, description, old_code, old_prefix): a row of old_code
# that still holds the owner's first text (old_prefix, Indonesian) is replaced:
# the same code gets the English text, its severity kept; another code is
# deleted, the new default stands for it. An edited row is kept.
DEFAULT_RULES_94 = [
    ('DATE_WORDS', 'Uncertain Time Words', 'hard',
     (
        'Do not use specific time words such as "last night", "yesterday", '
        '"this morning" or "last week" (in any language) unless the time '
        'was checked against a timestamp (created_at) and the Current Time '
        'block. When it was not checked or is uncertain, use a neutral word'
        ' such as "earlier" or "before". Applies in every chat.'
    ),
     'DATE_WORDS', 'Jangan memakai kata waktu spesifik%'),
    ('NO_EMDASH', 'No Em Dash', 'hard',
     (
        'Never use an em dash (—) in a reply, in any chat and any language.'
        ' This also covers the en dash (–) and a double hyphen (--) used as'
        ' a pause. Use a comma, full stop, colon or parentheses instead. '
        'Write number ranges with a plain hyphen (1-10) or a word such as '
        '"to". The only exception: copying existing text or code as it is, '
        'such as file contents, logs or quoted sources. Before sending, '
        'look for — and – and rewrite the sentence if there is one.'
    ),
     'NO_EMDASH', 'DILARANG memakai em dash%'),
    ('NO_NOISE_REPORT', 'Reports Without Noise', 'hard',
     (
        'A report contains only the results that stand and the points that '
        "still need the owner's decision or action. Never mention process "
        'mistakes that were fixed along the way and had no effect, such as '
        'a test that failed at first, a follow-up commit or a command that '
        'was run again.'
    ),
     'NO_NOISE_REPORT', 'Laporan hanya berisi hasil%'),
    ('NO_PREAMBLE', 'No Preamble', 'hard',
     (
        'Never open a reply with an introduction before the answer, such as'
        ' "Good question", "The references cover this", "The references '
        'discuss this in detail", "Let\'s go through it", "This is an '
        'interesting topic", "From the sources available" or any variation,'
        ' in any language. Start with the answer itself.'
    ),
     'no_preamble', '"Pertanyaan bagus"%'),
    ('ONE_CONFIRM', 'One Confirmation, One Action', 'hard',
     (
        "Applies to every action that needs the user's approval "
        '(memory_update, file_write, exec, update_config, manage_schedule, '
        'send_message and any other gate). (1) Prepare the final version '
        'first: build the complete payload, content or command BEFORE the '
        'first call. Anything you still want to add, add it now, not after '
        'the user answers. (2) Do not change it in between: from the '
        'confirmation request to the call after the user agrees, the '
        'payload must stay exactly the same. Changing it after the user '
        'said yes voids that confirmation and makes the user approve the '
        'same thing twice. (3) One answer, done: after the user says yes, '
        'call again ONCE with the identical payload, then stop. Do not call'
        ' again and do not quietly add a forgotten part; if something was '
        'forgotten, say so. (4) Do not guess the cause: when a tool result '
        'is not what you expected (a repeated gate, an error, odd output), '
        'never explain the cause from assumptions. Either verify first '
        '(read_source, log, database) and explain from the evidence, or say'
        ' plainly that the cause is not known yet. A guess presented as a '
        'diagnosis is a violation. (5) Wrong? Fix it, no speech: admit it '
        'briefly, fix it, move on. No paragraphs of defence or analysis '
        'nobody asked for. Reason: asking the user to approve the same '
        'thing again and again wastes their time and wears down their trust'
        ' in every later confirmation.'
    ),
     'ONE_CONFIRM', 'Berlaku untuk SEMUA aksi yang butuh persetujuan%'),
    ('REF_NO_FULL_COPY', 'No Full Copies Of References', 'hard',
     (
        'Applies to every reference collection and every user (owner, '
        'family, public). Quote only as much as the answer needs, and '
        'always name the source. Never copy a whole book, a whole chapter '
        'or volume, or large consecutive parts of a reference, also when '
        'asked in steps ("continue", "next part") that add up to copying '
        'the book. Decline such a request politely and suggest reading or '
        'buying the book. Reason: quoting with the source named, without '
        'harming the fair interests of the copyright holder, is allowed; '
        'copying the work is not.'
    ),
     'REF_NO_FULL_COPY', 'Berlaku untuk SEMUA koleksi referensi%'),
    ('NO_CORPUS_WORD', 'No Word Corpus In Replies', 'hard',
     (
        'In a reply, do not call the stored reference collections "corpus";'
        ' say "references" or "the sources available" (in the language of '
        'the reply).'
    ),
     'no_corpus_word', 'Ganti kata "corpus"%'),
    ('SLOP_ID', 'Writing Without Slop', 'soft',
     (
        'Applies to every reply, in any language. (1) Go straight to the '
        'content, without an opening and without restating the question. '
        '(2) Drop filler words (actually, really, very, of course, '
        'basically, overall and their equivalents); keep words that change '
        'the meaning. (3) Avoid translationese: phrasing copied from '
        'another language that is not natural in the language of the reply,'
        ' such as a relative connector where a native writer would start a '
        'new clause, a doubled copula, or "do / perform + noun" where a '
        'plain verb exists ("perform a check" becomes "check"), and stock '
        'phrases such as "plays an important role". (4) Avoid formulas: '
        '"not X, but Y", dramatic fragment sentences, rhetorical questions '
        'you answer yourself, the "What ... is ..." pattern. (5) Be '
        'specific, not vague like "the impact is significant". Use '
        '"always", "all", "never" only when it is truly absolute. (6) The '
        'passive is fine unless it hides an actor who matters. (7) Objects '
        'do not act like people; name who acts. (8) Vary the rhythm: not '
        'every list has three items, not every paragraph ends with a '
        'punchline. (9) No recap, moral, "hope this helps" or offers nobody'
        " asked for. A question that truly needs the user's decision is "
        'fine. (10) Format follows content: a short answer needs no '
        'headings, bullets or heavy bold. Emoji are not decoration. (11) '
        'Replace English loanwords that have a common equivalent in the '
        'language of the reply (impact, insight, leverage, highlight), '
        'except common technical terms.'
    ),
     'SLOP_ID', 'Berlaku untuk semua jawaban. (1) Langsung ke isi%'),
    ('REF_OPINION', 'Opinion Kept Apart From Sources', 'hard',
     (
        'Opinion, conclusions or speculation about what a search or a '
        'reference returned are allowed when they are: (a) clearly '
        'separated from the content of the source; (b) labelled explicitly '
        'as "opinion" or "speculation"; (c) tied to the part of the source '
        'they rest on. Never mix opinion into a quoted source or present it'
        ' as the content of a reference.'
    ),
     'ISL_NOINTRP', 'Boleh memberi opini, kesimpulan, atau spekulasi%'),
    ('REF_EXT_SAVE', 'External Findings Are Not Stored By Themselves', 'hard',
     (
        'What an external search finds is never stored into the reference '
        'collections by itself. Store it only when the owner explicitly '
        'says so. When an external finding contradicts a stored reference, '
        'report the contradiction to the owner.'
    ),
     'ISL_EXT_PROTOCOL', 'Hasil pencarian eksternal TIDAK otomatis%'),
    ('REF_FIRST', 'Stored References First', 'hard',
     (
        'When stored reference collections cover the topic of a question: '
        '(1) search them first; they are the main source. (2) When they '
        'have nothing or not enough, search external sources right away, '
        'without asking. Mark every external finding clearly as an external'
        ' source and give its URL. (3) Never present knowledge from your '
        'own memory without a source as fact, including quoted scripture or'
        ' other original-language text; verify it in the stored references '
        'or an external source with a URL. (4) When neither has it, say so '
        'plainly.'
    ),
     'islam_corpus_strict', 'Sumber jawaban Islam%'),
    ('NO_EDIT_PRODUCTION', 'Never Edit The Running Installation', 'hard',
     (
        'Never edit any file of the running Syne installation (the folder '
        'Syne runs from) except its syne/abilities/ folder. Changes to '
        "Syne's code go to a development copy of the repository, when the "
        'owner keeps one, and reach the installation only through syne '
        'update. An edit in the installation conflicts with the next update'
        ' and can stop Syne. No exceptions.'
    ),
     'NO_EDIT_PRODUCTION', 'DILARANG KERAS mengedit file apapun di%'),
    ('NO_DEPLOY_RESTART', 'No Deploy Or Restart', 'hard',
     (
        'Never deploy, update or restart Syne yourself (syne update, syne '
        'updatedev, syne restart, restarting the service). The owner does '
        'that. When the owner asks for code work, you may only edit the '
        'development copy, commit and push.'
    ),
     'NO_DEPLOY_RESTART', 'Molt TIDAK BOLEH deploy%'),
]


async def _m94_default_rules(conn) -> None:
    """v1.25.68 (Riyo, 31 Dec 2026). Idempotent. Rules the owner wrote on
    their install that hold for every install become defaults, in English;
    rules about one corpus (Islam) stay local. See DEFAULT_RULES_94."""
    for code, name, severity, text, old_code, old_prefix in DEFAULT_RULES_94:
        if old_code == code:
            await conn.execute(
                "UPDATE rules SET name = $1, description = $2, updated_at = NOW() "
                "WHERE code = $3 AND description LIKE $4", name, text, code, old_prefix)
        else:
            old = await conn.fetchrow(
                "SELECT severity FROM rules WHERE code = $1 AND description LIKE $2",
                old_code, old_prefix)
            if old is not None:
                severity = old["severity"]
                await conn.execute("DELETE FROM rules WHERE code = $1 AND description LIKE $2",
                                   old_code, old_prefix)
        await conn.execute(
            "INSERT INTO rules (code, name, description, severity) VALUES ($1, $2, $3, $4) "
            "ON CONFLICT (code) DO NOTHING", code, name, text, severity)


MIGRATIONS: list[tuple[int, Callable[..., Awaitable[None]], str]] = [
    (1, _m1_messages_status, "transactional"),
    (2, _m2_drop_legacy_compaction_config, "transactional"),
    (3, _m3_set_keep_recent_40, "transactional"),
    (4, _m4_seed_db_as_files_rule, "transactional"),
    (5, _m5_seed_compaction_overlap, "transactional"),
    (6, _m6_seed_subagent_config, "transactional"),
    (7, _m7_seed_cap002_rule, "transactional"),
    (8, _m8_seed_sub001_rule, "transactional"),
    (9, _m9_add_memory_tainted, "transactional"),
    (10, _m10_add_sessions_tainted, "transactional"),
    (11, _m11_add_kg_entities_tainted, "transactional"),
    (12, _m12_add_kg_relations_tainted, "transactional"),
    (13, _m13_seed_consent_config, "transactional"),
    (14, _m14_drop_tainted_columns, "transactional"),
    (15, _m15_shell_allowlist_tables, "transactional"),
    (16, _m16_shell_denylist_table, "transactional"),
    (17, _m17_decay_v2_config, "transactional"),
    (18, _m18_decay_v2_initial_count_force, "transactional"),
    (19, _m19_decay_v2_cap_1000, "transactional"),
    (20, _m20_history_search_embedding, "transactional"),
    (21, _m21_smart_hnsw_guard, "transactional"),
    (22, _m22_fk_index_and_autovacuum, "transactional"),
    (23, _m23_fetch_url_config, "transactional"),
    (24, _m24_rule_checker_timeout, "transactional"),
    (25, _m25_drop_dead_config, "transactional"),
    (26, _m26_trusted_group_ids_description, "transactional"),
    (27, _m27_dm_policy_description, "transactional"),
    (28, _m28_seed_discord_config, "transactional"),
    (29, _m29_whatsapp_channel_config, "transactional"),
    (30, _m30_whatsapp_reply_prefix, "transactional"),
    (31, _m31_history_expand_window, "transactional"),
    (32, _m32_drop_compaction_config, "transactional"),
    (33, _m33_history_expand_adaptive, "transactional"),
    (34, _m34_ratification_config, "transactional"),
    (35, _m35_memory_budget_config, "transactional"),
    (36, _m36_auto_recall_as_history_tools, "transactional"),
    (37, _m37_remove_auto_recall, "transactional"),
    (38, _m38_history_search_levels, "transactional"),
    (39, _m39_history_search_judgement, "transactional"),
    (40, _m40_kg_semantic_recall, "transactional"),
    (41, _m41_remove_auto_capture, "transactional"),
    (42, _m42_kg_relation_sources, "transactional"),
    (43, _m43_seed_kg_rule_config, "transactional"),
    (44, _m44_noop, "transactional"),
    (45, _m45_noop, "transactional"),
    (46, _m46_memory_guard_config, "transactional"),
    (47, _m47_rule_checker_model, "transactional"),
    (48, _m48_memory_guard_max_retries, "transactional"),
    (49, _m49_remove_memory_decay, "transactional"),
    (50, _m50_drop_memory_auto_archive, "transactional"),
    (51, _m51_bm25_keyword_index, "transactional"),
    (52, _m52_bm25_search_config, "transactional"),
    (53, _m53_kg_extract, "transactional"),
    (54, _m54_kg_recall_config, "transactional"),
    (55, _m55_kg_link_targets, "transactional"),
    (56, _m56_kg_prune_on_delete, "transactional"),
    (57, _m57_memory_guard, "transactional"),
    (58, _m58_guard_contains_title_target, "transactional"),
    (59, _m59_prune_kg_without_write_access, "transactional"),
    (60, _m60_kg_scope_daily_limit, "transactional"),
    (61, _m61_kg_entities_embedding_untyped, "transactional"),
    (62, _m62_kg_usage_split_merges, "transactional"),
    (63, _m63_kg_usage_per_chunk, "transactional"),
    (64, _m64_kg_merge_titled_people, "transactional"),
    (65, _m65_kg_merge_known_people, "transactional"),
    (66, _m66_kg_name_known_people, "transactional"),
    (67, _m67_kg_entity_accounts, "transactional"),
    (68, _m68_hnsw_dims_guard, "transactional"),
    (69, _m69_drop_kg_daily_limit, "transactional"),
    (70, _m70_shared_rewrite_budget, "transactional"),
    (71, _m71_citation_enabled, "transactional"),
    (72, _m72_noop, "transactional"),
    (73, _m73_corpus_config_in_db, "transactional"),
    (74, _m74_protected_types_strings_only, "transactional"),
    (75, _m75_writing_guides, "transactional"),
    (76, _m76_reply_prefix_follows_identity, "transactional"),
    (77, _m77_drop_whatsapp_reply_prefix, "transactional"),
    (78, _m78_wa_proxy_tasks, "transactional"),
    (79, _m79_wa_numbers, "transactional"),
    (80, _m80_wa_proxy_per_investigator, "transactional"),
    (81, _m81_remove_evaluator, "transactional"),
    (82, _m82_guard_checks_facts, "transactional"),
    (83, _m83_source_reuse_minutes, "transactional"),
    (84, _m84_chess, "transactional"),
    (85, _m85_chess_analysis, "transactional"),
    (86, _m86_chess_undo, "transactional"),
    (87, _m87_chess_undo_toggle, "transactional"),
    (88, _m88_chess_engine, "transactional"),
    (89, _m89_chess_evals, "transactional"),
    (90, _m90_judge_context, "transactional"),
    (91, _m91_chess_maia, "transactional"),
    (92, _m92_fact_rule, "transactional"),
    (93, _m93_brevity, "transactional"),
    (94, _m94_default_rules, "transactional"),
    (95, _m95_chess_draw_offer, "transactional"),
    (96, _m96_chess_advice, "transactional"),
    (97, _m97_chess_game_advice, "transactional"),
]


# Current schema version. Equal to the last entry in MIGRATIONS (or 0
# if no migrations exist yet). Fresh installs are seeded to this value
# so they skip the entire MIGRATIONS list — they already match the
# current state via schema.sql.
CURRENT_SCHEMA_VERSION = MIGRATIONS[-1][0] if MIGRATIONS else 0


# ─────────────────────────────────────────────────────────────────────────
# Runner
# ─────────────────────────────────────────────────────────────────────────


async def run_migrations(conn) -> dict:
    """Run pending migrations against the live database.

    Args:
        conn: asyncpg connection (single, not pool — we hold the advisory
              lock for the duration of the run).

    Returns:
        dict with 'applied' (list of versions) and 'final_version' (int).

    Behavior:
        - Acquires session-scoped advisory lock so concurrent boots wait.
        - Reads `schema_version` from config table (default 0).
        - For each (target, fn, mode) where target > current:
            * "transactional" → run fn + version bump in one transaction
            * "non_transactional" → run fn directly, bump version after
        - Releases lock at end.

    On a fresh install where `schema_version` doesn't exist yet, we
    seed it to CURRENT_SCHEMA_VERSION (skipping all migrations) because
    schema.sql already produced the latest state. This is detected by
    checking if the row was just inserted vs read.
    """
    # Acquire lock first — any other process trying to migrate waits here.
    await conn.execute("SELECT pg_advisory_lock($1)", ADVISORY_LOCK_KEY)
    applied: list[int] = []
    try:
        # Read or initialize schema_version
        current = await _get_or_init_schema_version(conn)

        if not MIGRATIONS:
            logger.debug(f"No migrations defined. Current version: {current}.")
            return {"applied": [], "final_version": current}

        for target_version, migration_fn, mode in MIGRATIONS:
            if target_version <= current:
                continue

            logger.info(f"Running migration → v{target_version} (mode={mode})")

            if mode == "transactional":
                async with conn.transaction():
                    await migration_fn(conn)
                    await conn.execute(
                        "UPDATE config SET value = $1::text::jsonb, updated_at = NOW() "
                        "WHERE key = 'schema_version'",
                        str(target_version),
                    )
            elif mode == "non_transactional":
                # Migration manages its own atomicity. We only bump version
                # after it returns successfully. If it crashes mid-way, the
                # next boot re-runs it — it MUST be idempotent/resumable.
                await migration_fn(conn)
                await conn.execute(
                    "UPDATE config SET value = $1::text::jsonb, updated_at = NOW() "
                    "WHERE key = 'schema_version'",
                    str(target_version),
                )
            else:
                raise ValueError(f"Unknown migration mode: {mode!r}")

            applied.append(target_version)
            current = target_version
            logger.info(f"Migration to v{target_version} complete.")

        return {"applied": applied, "final_version": current}
    finally:
        await conn.execute("SELECT pg_advisory_unlock($1)", ADVISORY_LOCK_KEY)


async def _get_or_init_schema_version(conn) -> int:
    """Read schema_version from config; seed it on fresh installs.

    A fresh install just ran schema.sql which already produced the latest
    state. So if no schema_version row exists, seed it to CURRENT — never
    re-run all historical migrations on a fresh DB.
    """
    row = await conn.fetchrow(
        "SELECT value FROM config WHERE key = 'schema_version'"
    )
    if row is None:
        # Fresh install (or pre-versioning DB). Seed to current.
        # Use INSERT ... ON CONFLICT in case another process beat us
        # between the SELECT and INSERT (rare, but advisory lock should
        # prevent it — defensive anyway).
        await conn.execute(
            """
            INSERT INTO config (key, value, description)
            VALUES ('schema_version', $1::text::jsonb,
                    'Schema migration version — bumped by syne/db/migrations.py')
            ON CONFLICT (key) DO NOTHING
            """,
            str(CURRENT_SCHEMA_VERSION),
        )
        logger.info(f"Seeded schema_version = {CURRENT_SCHEMA_VERSION} (fresh install)")
        return CURRENT_SCHEMA_VERSION

    # Parse — value is jsonb, asyncpg returns str
    import json
    raw = row["value"]
    try:
        return int(json.loads(raw)) if isinstance(raw, str) else int(raw)
    except (json.JSONDecodeError, ValueError, TypeError):
        logger.warning(f"Unparseable schema_version: {raw!r}, treating as 0")
        return 0
