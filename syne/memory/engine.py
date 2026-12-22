"""Memory engine — store and recall with semantic search."""

import logging
from datetime import datetime, timezone
from typing import Optional
from ..db.connection import get_connection
from ..llm.provider import LLMProvider
from ..security import check_rule_760

logger = logging.getLogger("syne.memory.engine")


def format_relative_time(dt, now: Optional[datetime] = None, locale: str = "id") -> str:
    """Render a past datetime as a short relative-time phrase.

    Returns a phrase like "baru saja" / "3 jam lalu" / "5 hari lalu" /
    "2 bulan lalu" / "1 tahun lalu". Locale 'id' (default) returns Indonesian;
    anything else returns English ("3 hours ago", etc.).

    Returns "" if dt is None or not a datetime, so callers can drop the prefix
    cleanly when no timestamp is available (e.g. legacy memories).
    """
    if not isinstance(dt, datetime):
        return ""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    if now is None:
        now = datetime.now(timezone.utc)
    elif now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)

    delta = now - dt
    seconds = delta.total_seconds()
    # Treat slight clock skew (memory stamped microseconds in the "future") as now.
    if seconds < 60:
        return "baru saja" if locale == "id" else "just now"

    minutes = int(seconds // 60)
    if minutes < 60:
        return f"{minutes} menit lalu" if locale == "id" else f"{minutes} min ago"

    hours = int(seconds // 3600)
    if hours < 24:
        return f"{hours} jam lalu" if locale == "id" else f"{hours} hr ago"

    days = int(seconds // 86400)
    if days < 30:
        return f"{days} hari lalu" if locale == "id" else f"{days} day{'s' if days != 1 else ''} ago"

    months = int(days // 30)
    if months < 12:
        return f"{months} bulan lalu" if locale == "id" else f"{months} mo ago"

    years = int(days // 365)
    return f"{years} tahun lalu" if locale == "id" else f"{years} yr{'s' if years != 1 else ''} ago"



def format_local_time(dt, tz=None) -> str:
    """created_at as 'YYYY-MM-DD HH:MM ZONE' in the Syne timezone (v1.25.01).

    Written next to the relative phrase so a date taken from a memory is
    already in the user's zone with its date, the form the rule checker
    accepts. tz: a tzinfo; None = the server's local zone. "" when dt is not
    a datetime."""
    if not isinstance(dt, datetime):
        return ""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    local = dt.astimezone(tz) if tz is not None else dt.astimezone()
    label = local.strftime("%Z").strip() or local.strftime("UTC%z")
    return local.strftime("%Y-%m-%d %H:%M") + f" {label}"


def resolve_tz(name):
    """tzinfo for a zone name such as 'Asia/Jakarta'; None when unknown."""
    try:
        from zoneinfo import ZoneInfo
        return ZoneInfo(str(name)) if name else None
    except Exception:
        return None


class MemoryEngine:
    """Handles storing and recalling memories using PostgreSQL + pgvector."""

    def __init__(self, provider: LLMProvider):
        self.provider = provider

    async def store(
        self,
        content: str,
        category: str = "fact",
        source: str = "user_confirmed",
        user_id: Optional[int] = None,
        importance: float = 0.5,
    ) -> int:
        """Store a memory with its embedding vector.

        Raises:
            RuntimeError: if embedding generation returns an empty vector. We refuse
                to insert zombie memory rows (memories without embedding can't be
                recalled and crash similarity comparisons).
        """
        # Generate embedding
        embedding_resp = await self.provider.embed(content)
        vector = embedding_resp.vector
        if not vector:
            raise RuntimeError(
                "Refusing to store memory: embedding provider returned empty vector. "
                "Check Ollama/provider status."
            )

        async with get_connection() as conn:
            row = await conn.fetchrow("""
                INSERT INTO memory (content, category, embedding, source, user_id, importance)
                VALUES ($1, $2, $3::vector, $4, $5, $6)
                RETURNING id
            """, content, category, str(vector), source, user_id, importance)
            return row["id"]

    async def recall(
        self,
        query: str,
        limit: int = 5,
        min_similarity: float = 0.3,
        category: Optional[str] = None,
        categories: Optional[list[str]] = None,
        exclude_categories: Optional[list[str]] = None,
        user_id: Optional[int] = None,
        requester_access_level: str = "public",
        query_vector: Optional[list] = None,
    ) -> list[dict]:
        """Recall memories by semantic similarity.

        Args:
            query: Search query
            limit: Maximum results to return
            min_similarity: Minimum similarity threshold
            category: Filter by single category (legacy, still supported)
            categories: Filter by multiple categories (e.g. ["fact", "preference"])
            exclude_categories: Categories to keep OUT of the result. Used by
                keyword routing (see memory/routing.py) when no route fired:
                every routed category is excluded so the remaining "default"
                categories are searched instead.
            user_id: Filter by user
            requester_access_level: Access level of the requester (for Rule 760 filtering)
            query_vector: Embedding of the same query, already computed by
                the caller. Supplied to avoid embedding one string twice
                in a turn; when omitted recall embeds it itself as before.

        Returns:
            List of matching memories (filtered by Rule 760 for privacy)
        """
        # ═══════════════════════════════════════════════════════
        # RULE 760/765 — PRIVACY PROTECTION
        # Owner/family: access all. Public: only allowed categories (Rule 765).
        # ═══════════════════════════════════════════════════════
        # Public categories must be applied IN THE SQL WHERE clause, before
        # ORDER BY / LIMIT. Doing this in a Python post-filter (the previous
        # design) meant a public requester's top-K slot would fill with
        # private memories, then those would be dropped in Python — often
        # leaving the actual permitted corpus empty
        # even when it had strong semantic matches. Push the filter down.
        public_cats: list[str] = []
        if requester_access_level not in ("owner", "family"):
            from ..security import _load_public_categories
            public_cats = await _load_public_categories() or []
            if not public_cats:
                # No categories opened to public → no memory is reachable.
                # Skip the DB round-trip; return an empty list directly.
                logger.debug(
                    "Recall: public requester + empty public_categories → skip"
                )
                return []

        # Skip recall for very short queries (1 word) — no meaningful semantic match
        words = [w for w in query.strip().split() if len(w) > 1]
        if len(words) < 2:
            logger.debug(f"Recall skipped: query too short ({query!r})")
            return []

        # Generate query embedding, unless the caller already did.
        # conversation.py embeds this exact string for its own past-chat
        # lookup and hands the vector over, so one turn buys one vector
        # instead of two. Deliberately AFTER the access and word-count
        # checks above: a requester who can reach nothing, or a query too
        # short to mean anything, must still not cost an embed.
        if query_vector:
            vector = query_vector
        else:
            embedding_resp = await self.provider.embed(query)
            vector = embedding_resp.vector

        async with get_connection() as conn:
            # Build query with optional filters. All columns prefixed with m. so
            # that the LEFT JOIN to memory_blobs (alias b) doesn't conflict.
            conditions = ["1 = 1"]
            params = [str(vector), limit]
            param_idx = 3

            # Category filter: categories (list) takes priority over category (single)
            _cats = categories if categories else ([category] if category else None)
            if _cats:
                if len(_cats) == 1:
                    conditions.append(f"m.category = ${param_idx}")
                    params.append(_cats[0])
                else:
                    conditions.append(f"m.category = ANY(${param_idx})")
                    params.append(_cats)
                param_idx += 1

            # Exclusion must live in SQL for the same reason as the Rule 765
            # filter above: a Python post-filter lets unwanted rows occupy the
            # top-K slots and then discards them, starving the categories that
            # were actually wanted.
            if exclude_categories:
                conditions.append(f"NOT (LOWER(m.category) = ANY(${param_idx}))")
                params.append([c.lower().strip() for c in exclude_categories])
                param_idx += 1

            if user_id is not None:
                conditions.append(f"(m.user_id = ${param_idx} OR m.user_id IS NULL)")
                params.append(user_id)
                param_idx += 1

            # Rule 765 pushed into SQL — see comment at the top of this method.
            # Compare case-insensitively so seed categories saved with any
            # capitalisation still match. Public_cats is already lowercased by
            # _load_public_categories().
            if public_cats:
                conditions.append(f"LOWER(m.category) = ANY(${param_idx})")
                params.append(public_cats)
                param_idx += 1

            where = " AND ".join(conditions)

            # Hybrid ranking (KG-RAG stage 1): the cosine list and a BM25
            # keyword list over the same filters, fused by reciprocal rank
            # (syne/memory/hybrid.py). Cosine rows below min_similarity are
            # dropped as before; a BM25 row keeps its real cosine similarity
            # (what the model sees as confidence) even when it is lower.
            # Any BM25 error -> cosine only.
            from . import hybrid as _hy
            try:
                _hs = await _hy.load_settings()
            except Exception:
                _hs = None
            use_bm25 = bool(_hs and _hs["bm25.recall_enabled"])
            params[1] = max(limit, _hs["bm25.candidates"]) if use_bm25 else limit

            # LEFT JOIN memory_blobs is cheap (only metadata, no BYTEA content)
            # so semantic search reveals which results have attachments.
            select_cols = """
                    m.id, m.content, m.category, m.source, m.importance,
                    m.access_count, m.created_at, m.updated_at,
                    1 - (m.embedding <=> $1::vector) as similarity,
                    (b.memory_id IS NOT NULL) AS has_attachment,
                    b.filename AS attachment_filename,
                    b.mime_type AS attachment_mime,
                    b.size_bytes AS attachment_size"""
            rows = await conn.fetch(f"""
                SELECT {select_cols}
                FROM memory m
                LEFT JOIN memory_blobs b ON b.memory_id = m.id
                WHERE {where}
                  AND m.embedding IS NOT NULL
                ORDER BY m.embedding <=> $1::vector
                LIMIT $2
            """, *params)
            # Null guard — defensive; SQL filter should make this impossible
            cosine = [
                dict(r) for r in rows
                if r["similarity"] is not None and r["similarity"] >= min_similarity
            ]
            ranked = cosine[:limit]
            if use_bm25:
                bm25_rows: list = []
                try:
                    bq = await _hy.query_terms(conn, query, "memory", _hs)
                    if bq is not None:
                        cte = _hy.bm25_cte(
                            "memory m", f"{where} AND m.embedding IS NOT NULL", 2, param_idx)
                        bm25_rows = [dict(r) for r in await conn.fetch(f"""
                            WITH {cte}
                            SELECT {select_cols}, sc.bm25
                            FROM sc
                            JOIN memory m ON m.id = sc.id
                            LEFT JOIN memory_blobs b ON b.memory_id = m.id
                            ORDER BY sc.bm25 DESC, m.id DESC
                        """, *params, *bq.params(_hs))]
                except Exception as e:
                    logger.warning(f"BM25 recall skipped, cosine only: {e}")
                    bm25_rows = []
                ranked = _hy.fuse(cosine, bm25_rows, _hs["bm25.rrf_k"], limit)

            results = []
            ids_to_update = []
            for row in ranked:
                if row.get("similarity") is None:
                    continue
                # ═══════════════════════════════════════════════════════
                # RULE 760 CHECK — FAMILY PRIVACY PROTECTION
                # Filter out private memory categories for non-owner/family
                # ═══════════════════════════════════════════════════════
                mem_category = row.get("category", "")
                allowed, reason = check_rule_760(mem_category, requester_access_level)
                if not allowed:
                    logger.debug(f"Rule 760 filtered memory id={row['id']}: {reason}")
                    continue  # Skip this memory

                results.append(row)
                ids_to_update.append(row["id"])

            # Update access stats
            if ids_to_update:
                await conn.execute("""
                    UPDATE memory
                    SET access_count = access_count + 1,
                        accessed_at = NOW()
                    WHERE id = ANY($1)
                """, ids_to_update)

            # ═══════════════════════════════════════════════════════════
            # CONFLICT DETECTION — flag contradictory memories
            # If multiple high-similarity results are about the same
            # topic but have different content, mark them as conflicting.
            # This is CODE-ENFORCED so the LLM gets structured metadata
            # instead of relying on prompt instructions to detect conflicts.
            # ═══════════════════════════════════════════════════════════
            # Two results only conflict when they are about the SAME topic,
            # i.e. their own embeddings are close to each other — not merely
            # both close to the query. Pairwise similarity is computed in SQL
            # for same-category result pairs only (a handful of rows).
            from ..db.models import get_config
            mutual = await self._mutual_similarity(conn, results)
            conflict_threshold = float(
                await get_config("memory.conflict_threshold", "0.70")
            )
            results = self._detect_conflicts(results, mutual, conflict_threshold)

            return results

    async def _mutual_similarity(self, conn, results: list[dict]) -> dict:
        """Cosine similarity between recalled memories of the same category.

        Returns {(low_id, high_id): similarity}. Empty when no category has
        two or more results, so the common case costs no query.
        """
        by_cat: dict = {}
        for r in results:
            by_cat.setdefault(r.get("category", "fact"), []).append(r["id"])
        ids = [i for group in by_cat.values() if len(group) > 1 for i in group]
        if len(ids) < 2:
            return {}
        rows = await conn.fetch("""
            SELECT a.id AS a_id, b.id AS b_id,
                   1 - (a.embedding <=> b.embedding) AS sim
            FROM memory a
            JOIN memory b
              ON a.id < b.id
             AND a.category IS NOT DISTINCT FROM b.category
            WHERE a.id = ANY($1::int[]) AND b.id = ANY($1::int[])
              AND a.embedding IS NOT NULL AND b.embedding IS NOT NULL
        """, ids)
        return {
            (row["a_id"], row["b_id"]): float(row["sim"])
            for row in rows if row["sim"] is not None
        }

    def _detect_conflicts(
        self,
        results: list[dict],
        mutual: Optional[dict] = None,
        threshold: float = 0.70,
    ) -> list[dict]:
        """Detect and flag conflicting memories in recall results.

        Two memories conflict when they:
        1. Are in the same category
        2. Have high mutual similarity (same topic): the cosine similarity
           between the two memories themselves, from `mutual`
           ({(low_id, high_id): sim}), must be >= `threshold`
           (memory.conflict_threshold). Both being close to the QUERY is
           not enough — that flagged unrelated memories of one category.
           A pair missing from `mutual` is never flagged.
        3. But different content (different values)

        When conflicts are found:
        - Higher authority (user_confirmed > auto_captured) gets "authoritative" flag
        - Lower authority gets "conflicted" flag with reference to the authoritative one
        - Same authority: newer gets "authoritative", older gets "conflicted".
          "Newer" = updated_at (falls back to created_at), so a memory
          edited via memory_update counts as the latest statement.

        This gives the LLM structured metadata to work with, instead of
        relying on prompt instructions to detect contradictions.
        """
        if len(results) < 2:
            return results
        mutual = mutual or {}

        # Group by category
        by_category: dict[str, list[dict]] = {}
        for r in results:
            cat = r.get("category", "fact")
            by_category.setdefault(cat, []).append(r)

        # Check for conflicts within each category
        conflict_pairs = set()  # (lower_id, higher_id) to avoid double-marking
        for cat, mems in by_category.items():
            if len(mems) < 2:
                continue
            for i in range(len(mems)):
                for j in range(i + 1, len(mems)):
                    a, b = mems[i], mems[j]
                    # Both high similarity to query means same topic
                    # But they're different memories → potential conflict
                    # Only flag if both have similarity > 0.5 to the query
                    # and their content is meaningfully different
                    if a.get("similarity", 0) < 0.5 or b.get("similarity", 0) < 0.5:
                        continue
                    if a["content"].strip() == b["content"].strip():
                        continue  # Same content, not a conflict
                    pair = (min(a["id"], b["id"]), max(a["id"], b["id"]))
                    pair_sim = mutual.get(pair)
                    if pair_sim is None or pair_sim < threshold:
                        continue  # Different topics, not a conflict

                    # Determine winner
                    a_pri = self._source_priority(a.get("source", "system"))
                    b_pri = self._source_priority(b.get("source", "system"))

                    if a_pri > b_pri:
                        winner, loser = a, b
                    elif b_pri > a_pri:
                        winner, loser = b, a
                    else:
                        # Same priority → newer wins
                        a_time = a.get("updated_at") or a.get("created_at")
                        b_time = b.get("updated_at") or b.get("created_at")
                        if a_time and b_time and a_time > b_time:
                            winner, loser = a, b
                        else:
                            winner, loser = b, a

                    # Flag
                    winner["_conflict_status"] = "authoritative"
                    loser["_conflict_status"] = "conflicted"
                    loser["_conflicts_with"] = winner["id"]
                    conflict_pairs.add((loser["id"], winner["id"]))

        if conflict_pairs:
            logger.info(f"Detected {len(conflict_pairs)} memory conflict(s) during recall")

        return results

    async def find_similar(self, content: str, threshold: float = 0.85) -> Optional[dict]:
        """Check if a similar memory already exists (for dedup)."""
        results = await self.recall(content, limit=1, min_similarity=threshold)
        return results[0] if results else None

    # ================================================================
    # SOURCE PRIORITY (for conflict resolution)
    # Higher number = higher authority. Used when deciding whether
    # a new memory should overwrite an existing one.
    # ================================================================
    SOURCE_PRIORITY = {
        "user_confirmed": 3,  # User explicitly stated or confirmed
        "observed": 2,        # Inferred from user behavior/messages
        "system": 1,          # System-generated (auto_capture, etc.)
        "auto_captured": 1,   # Alias for system
    }

    # ================================================================
    # APPEND-ONLY CATEGORIES — immutable knowledge corpus.
    #
    # Corpus categories hold SOURCE TEXT (books, documents), not mutable
    # facts about the user. Chunk N and chunk N+1 of the same chapter are
    # naturally 0.70-0.85 similar, which is exactly the conflict zone —
    # so recency-based "newer wins" resolution would silently EAT the
    # corpus, one chunk per write.
    #
    # A memory in one of these categories is NEVER overwritten by
    # store_if_new(); a colliding write is inserted as a new row.
    # Deliberate edits must go through memory_update (consent-gated).
    # The list is the owner's config memory.append_only_categories: core
    # knows no corpus (v1.23.80).
    # ================================================================
    APPEND_ONLY_KEY = "memory.append_only_categories"
    APPEND_ONLY_DESC = ("Memory categories never overwritten by store_if_new (a colliding "
                        "write becomes a new row). Corpus stores. Edits go through memory_update.")

    async def _append_only_categories(self) -> set:
        """Lower-cased categories from config (empty on error)."""
        from ..db.models import get_config
        try:
            val = await get_config(self.APPEND_ONLY_KEY, None)
        except Exception as e:
            logger.warning(f"Reading {self.APPEND_ONLY_KEY} failed: {e}")
            return set()
        if not isinstance(val, list):
            return set()
        return {str(c).strip().lower() for c in val if isinstance(c, str) and c.strip()}

    def _is_append_only(self, category: Optional[str], categories: set) -> bool:
        """True if the category is an immutable corpus store."""
        cat = (category or "").strip().lower()
        return cat in categories

    def _source_priority(self, source: str) -> int:
        """Get numeric priority for a memory source. Higher = more authoritative."""
        return self.SOURCE_PRIORITY.get(source, 0)

    async def store_if_new(
        self,
        content: str,
        category: str = "fact",
        source: str = "user_confirmed",
        user_id: Optional[int] = None,
        importance: float = 0.5,
        similarity_threshold: float = None,
        conflict_threshold: float = None,
    ) -> Optional[int]:
        """Store a memory. APPEND-ONLY — never overwrites an existing row.

        Two outcomes based on similarity to existing memories:
        - >= similarity_threshold: byte-equivalent duplicate → SKIP
        - everything else:                                   → INSERT

        This function does not resolve conflicts and does not update
        rows. Two memories that contradict each other are both kept;
        _detect_conflicts() decides which is authoritative at recall
        time, by source priority then recency. That keeps every write
        recoverable — the losing memory still exists and can be read,
        audited, or promoted later.

        In-place edits go through memory_update(), which is explicit and
        consent-gated.

        Returns the new memory ID, or None if skipped as a duplicate.
        """
        from ..db.models import get_config

        # Read thresholds from config (allow per-call override)
        if similarity_threshold is None:
            similarity_threshold = float(await get_config("memory.similarity_threshold", "0.85"))
        if conflict_threshold is None:
            conflict_threshold = float(await get_config("memory.conflict_threshold", "0.70"))

        # Embed ONCE — reuse vector for similarity search + store/update
        embedding_resp = await self.provider.embed(content)
        vector = embedding_resp.vector
        if not vector:
            raise RuntimeError(
                "Refusing to store memory: embedding provider returned empty vector."
            )

        # Find the most similar existing memory using the pre-computed
        # vector, RESTRICTED TO THE SAME CATEGORY. The category filter
        # belongs in SQL, not in a Python post-check: this probe takes
        # LIMIT 1, so a cross-category row sitting in the top slot would
        # mask a real same-category duplicate ranked #2 and defeat dedup.
        async with get_connection() as conn:
            rows = await conn.fetch("""
                SELECT id, content, category, source, importance,
                       1 - (embedding <=> $1::vector) as similarity
                FROM memory
                WHERE 1 - (embedding <=> $1::vector) >= $2
                  AND LOWER(TRIM(COALESCE(category, ''))) = LOWER(TRIM($3))
                ORDER BY embedding <=> $1::vector
                LIMIT 1
            """, str(vector), conflict_threshold, category or "")

        if rows:
            existing = dict(rows[0])
            sim = existing["similarity"]

            # ═══════════════════════════════════════════════════════════
            # GUARD 1 — NAMESPACE. A memory may only ever collide with a
            # memory of the SAME category. Categories are namespaces:
            # "docs" (source corpus) and "docs_ext" (external addendum)
            # are deliberately separate stores, not two versions of one
            # fact. Without this, a new note could UPDATE — i.e. destroy —
            # an unrelated corpus chunk that merely discussed the same
            # topic. Different namespace → always insert.
            # ═══════════════════════════════════════════════════════════
            if (existing.get("category") or "").strip().lower() != (
                (category or "").strip().lower()
            ):
                logger.info(
                    f"Cross-category collision ignored (sim={sim:.3f}): "
                    f"new '{category}' vs existing #{existing['id']} "
                    f"'{existing.get('category')}'. Inserting as new."
                )
                return await self._store_with_vector(
                    content, vector, category, source, user_id, importance
                )

            # Exact duplicate → skip. This check must come BEFORE the
            # append-only guard: skipping a byte-identical write is not
            # destructive, and letting the guard insert first would fill
            # corpus categories with duplicate rows.
            if sim >= similarity_threshold:
                logger.debug(f"Duplicate (sim={sim:.3f}), skipping: {content[:80]}")
                return None

            # ═══════════════════════════════════════════════════════════
            # GUARD 2 — APPEND-ONLY. Corpus rows are immutable source
            # text. Never overwrite one, even from the same category:
            # adjacent chunks of one chapter sit squarely in the conflict
            # band, so "newer wins" would consume the corpus chunk by
            # chunk. Deliberate corpus edits go through memory_update.
            #
            # NOTE ON SOURCE PRIORITY: corpus rows carry importer sources
            # (e.g. "docs_import") that are absent from SOURCE_PRIORITY,
            # so they score 0 — while memory_store always writes as
            # "user_confirmed" (3). Rule 1 would thus overwrite ANY
            # corpus row it collided with, deterministically. This guard
            # is what stops that.
            # ═══════════════════════════════════════════════════════════
            if self._is_append_only(existing.get("category"),
                                    await self._append_only_categories()):
                logger.info(
                    f"Append-only category '{existing.get('category')}' "
                    f"protected (sim={sim:.3f}): #{existing['id']} kept "
                    f"intact, new content inserted as a separate row."
                )
                return await self._store_with_vector(
                    content, vector, category, source, user_id, importance
                )

            # ═══════════════════════════════════════════════════════════
            # GUARD 3 — NEVER OVERWRITE. A store is a store.
            #
            # This used to be the "conflict zone": a same-category write
            # whose similarity landed between conflict_threshold and
            # similarity_threshold was resolved by UPDATING the existing
            # row, i.e. deleting its content. That cost us corpus row
            # #24774 and was capable of eating the rest one write at a
            # time.
            #
            # Conflict resolution is NOT lost — it moved to read time.
            # _detect_conflicts() runs on every recall and flags the
            # winner "authoritative" and the loser "conflicted" using the
            # same rules (source priority, then recency). Deciding at
            # read time is strictly better: a wrong write-time decision
            # destroys data permanently, a wrong read-time flag is just
            # a label on two rows that both still exist.
            #
            # The ONLY in-place edit path left is memory_update, which is
            # explicit and consent-gated.
            # ═══════════════════════════════════════════════════════════
            logger.info(
                f"Similar memory #{existing['id']} (sim={sim:.3f}, "
                f"category='{category}') — inserting as a new row, not "
                f"overwriting. Conflict, if any, is resolved at recall."
            )
            return await self._store_with_vector(
                content, vector, category, source, user_id, importance
            )

        # No similar memory at all — insert new (reuse vector)
        return await self._store_with_vector(
            content, vector, category, source, user_id, importance
        )

    async def store_if_new_verbose(
        self, **kwargs
    ) -> tuple[Optional[int], str]:
        """store_if_new() + what actually happened to the database.

        store_if_new() returns a bare id, which is indistinguishable
        between "inserted a new row" and "OVERWROTE row #id, its old
        content is gone". Callers that report back to a human need to
        know the difference. Detected by comparing against MAX(id)
        before the write — an id at or below the previous maximum can
        only mean an existing row was updated.

        Returns:
            (memory_id, action) where action is one of:
            "inserted" | "updated" | "skipped"  (id is None if skipped)
        """
        async with get_connection() as conn:
            row = await conn.fetchrow("SELECT COALESCE(MAX(id), 0) AS m FROM memory")
        before_max = row["m"] if row else 0

        mem_id = await self.store_if_new(**kwargs)
        if mem_id is None:
            return None, "skipped"
        return mem_id, ("inserted" if mem_id > before_max else "updated")

    async def _store_with_vector(
        self,
        content: str,
        vector: list,
        category: str = "fact",
        source: str = "user_confirmed",
        user_id: Optional[int] = None,
        importance: float = 0.5,
    ) -> int:
        """Store a memory with a pre-computed embedding vector."""
        if not vector:
            raise RuntimeError("Refusing to store memory with empty vector.")
        async with get_connection() as conn:
            row = await conn.fetchrow("""
                INSERT INTO memory (content, category, embedding, source, user_id, importance)
                VALUES ($1, $2, $3::vector, $4, $5, $6)
                RETURNING id
            """, content, category, str(vector), source, user_id, importance)
            return row["id"]

    async def _update_memory(
        self,
        memory_id: int,
        content: str,
        category: str,
        source: str,
        importance: float,
        vector: Optional[list] = None,
    ) -> int:
        """Update an existing memory with new content and embedding.

        If vector is provided, reuses it instead of re-embedding.
        """
        if vector is None:
            embedding_resp = await self.provider.embed(content)
            vector = embedding_resp.vector

        # KG (Riyo, 19 Nov 2026) - v1.23.08: a memory of the KG era whose
        # content or category changes loses what the KG worker extracted from
        # it, in the same transaction, and is extracted again. Memories from
        # before the era keep their graph (old chunks are never re-extracted).
        from . import kg_extract as _kg
        era = await _kg.current_era()

        async with get_connection() as conn:
            async with conn.transaction():
                old = await conn.fetchrow(
                    "SELECT content, category, created_at FROM memory "
                    "WHERE id = $1 FOR UPDATE", memory_id)
                await conn.execute("""
                    UPDATE memory
                    SET content = $1, embedding = $2::vector, category = $3,
                        source = $4, importance = $5, updated_at = NOW()
                    WHERE id = $6
                """, content, str(vector), category, source, importance, memory_id)
                if _kg.needs_reextract(old, content, category, era):
                    n = await _kg.reset_extraction(conn, memory_id)
                    logger.info(f"memory {memory_id} changed: KG extraction reset "
                                f"({n} relation sources removed), extracted again")

        return memory_id

    async def delete(self, memory_id: int):
        """Delete a memory by ID."""
        async with get_connection() as conn:
            await conn.execute("DELETE FROM memory WHERE id = $1", memory_id)

    # ─────────────────────────────────────────────────────────────────────
    # Binary attachments — memory_blobs table
    # ─────────────────────────────────────────────────────────────────────

    # 50 MB limit per blob (matches Telegram bot API cap).
    MAX_BLOB_BYTES = 50 * 1024 * 1024

    async def attach_file(
        self,
        memory_id: int,
        content: bytes,
        mime_type: str = "application/octet-stream",
        filename: str = "",
    ) -> None:
        """Attach a binary file to an existing memory.

        Raises ValueError if file too large or memory_id doesn't exist.
        Overwrites any existing blob for the same memory_id.
        """
        if not isinstance(content, (bytes, bytearray)):
            raise ValueError("content must be bytes")
        size = len(content)
        if size == 0:
            raise ValueError("content is empty")
        if size > self.MAX_BLOB_BYTES:
            mb = size / 1024 / 1024
            limit_mb = self.MAX_BLOB_BYTES / 1024 / 1024
            raise ValueError(
                f"File too large ({mb:.1f} MB). Maximum is {limit_mb:.0f} MB per attachment."
            )

        async with get_connection() as conn:
            exists = await conn.fetchval(
                "SELECT 1 FROM memory WHERE id = $1", memory_id,
            )
            if not exists:
                raise ValueError(f"Memory #{memory_id} not found")
            await conn.execute(
                """
                INSERT INTO memory_blobs (memory_id, mime_type, filename, size_bytes, content)
                VALUES ($1, $2, $3, $4, $5)
                ON CONFLICT (memory_id) DO UPDATE
                SET mime_type = EXCLUDED.mime_type,
                    filename = EXCLUDED.filename,
                    size_bytes = EXCLUDED.size_bytes,
                    content = EXCLUDED.content,
                    created_at = NOW()
                """,
                memory_id, mime_type, filename, size, bytes(content),
            )

    async def get_file(self, memory_id: int) -> Optional[dict]:
        """Retrieve attachment for a memory.

        Returns dict {filename, mime_type, size_bytes, content} or None if no blob.
        """
        async with get_connection() as conn:
            row = await conn.fetchrow(
                """
                SELECT filename, mime_type, size_bytes, content
                FROM memory_blobs
                WHERE memory_id = $1
                """,
                memory_id,
            )
        if not row:
            return None
        return {
            "filename": row["filename"],
            "mime_type": row["mime_type"],
            "size_bytes": row["size_bytes"],
            "content": bytes(row["content"]),
        }

    async def has_file(self, memory_id: int) -> bool:
        """Quick check if a memory has an attached blob."""
        async with get_connection() as conn:
            return bool(await conn.fetchval(
                "SELECT 1 FROM memory_blobs WHERE memory_id = $1", memory_id,
            ))

    async def count(self) -> int:
        """Get total memory count."""
        async with get_connection() as conn:
            row = await conn.fetchrow("SELECT COUNT(*) as count FROM memory")
            return row["count"]

    async def dedup(self, similarity_threshold: float = 0.95, dry_run: bool = False) -> dict:
        """Remove duplicate memories based on embedding similarity.
        
        Compares all pairs of memories and removes newer duplicates.
        Keeps the memory with the higher importance, or the older one if equal.
        
        Args:
            similarity_threshold: Similarity above which memories are considered duplicates
            dry_run: If True, only report duplicates without deleting
            
        Returns:
            dict with keys: duplicates_found, deleted_ids, kept_ids
        """
        async with get_connection() as conn:
            rows = await conn.fetch("""
                SELECT id, content, embedding, importance, created_at
                FROM memory
                WHERE embedding IS NOT NULL
                ORDER BY id
            """)

        if len(rows) < 2:
            return {"duplicates_found": 0, "deleted_ids": [], "kept_ids": []}

        # Compare each pair using cosine similarity via DB
        duplicates_found = []
        deleted_ids = set()

        for i in range(len(rows)):
            if rows[i]["id"] in deleted_ids:
                continue
            for j in range(i + 1, len(rows)):
                if rows[j]["id"] in deleted_ids:
                    continue

                # Compute similarity via DB
                async with get_connection() as conn:
                    sim_row = await conn.fetchrow(
                        "SELECT 1 - ($1::vector <=> $2::vector) as similarity",
                        str(rows[i]["embedding"]),
                        str(rows[j]["embedding"]),
                    )
                sim = sim_row["similarity"]

                if sim >= similarity_threshold:
                    # Determine which to keep: higher importance wins, then older wins
                    imp_i = rows[i]["importance"] or 0
                    imp_j = rows[j]["importance"] or 0
                    if imp_i >= imp_j:
                        keep, remove = rows[i], rows[j]
                    else:
                        keep, remove = rows[j], rows[i]

                    duplicates_found.append({
                        "keep_id": keep["id"],
                        "remove_id": remove["id"],
                        "similarity": round(sim, 3),
                        "keep_preview": keep["content"][:60],
                        "remove_preview": remove["content"][:60],
                    })
                    deleted_ids.add(remove["id"])

        blocked_ids = []
        if not dry_run and deleted_ids:
            from ..db.memory_guard_ddl import guard_refusal
            # One by one: a duplicate the memory guard protects (a chunk
            # referenced by another chunk) is skipped, the rest still go.
            async with get_connection() as conn:
                for mid in sorted(deleted_ids):
                    try:
                        await conn.execute("DELETE FROM memory WHERE id = $1", mid)
                    except Exception as e:
                        if guard_refusal(e) is None:
                            raise
                        blocked_ids.append(mid)
            deleted_ids -= set(blocked_ids)
            logger.info(f"Dedup: removed {len(deleted_ids)} duplicate memories"
                        f" ({len(blocked_ids)} kept by the memory guard)")

        return {
            "duplicates_found": len(duplicates_found),
            "deleted_ids": list(deleted_ids),
            "blocked_ids": blocked_ids,
            "kept_ids": [d["keep_id"] for d in duplicates_found],
            "details": duplicates_found,
        }
