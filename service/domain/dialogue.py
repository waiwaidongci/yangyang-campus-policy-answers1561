"""Keep context as revocable citations owned by an authenticated reader."""
from dataclasses import dataclass, field
from hashlib import sha256
import json

from service.errors import ServiceError

from . import corpus, identity, retrieval
from .alignment import SequenceEntry, align_exact


POINTER_FIELDS = ("document", "version", "section", "start", "end")


@dataclass
class AnchorSelection:
    """Current authorized rows that may ground a follow-up question."""

    rows: list[dict]
    sources: dict[tuple, list[dict]] = field(default_factory=dict)


def configure(db):
    db.execute("""
        CREATE TABLE IF NOT EXISTS policy_conversations(
            principal TEXT REFERENCES policy_principals(principal), conversation TEXT NOT NULL,
            PRIMARY KEY(principal,conversation)
        )
    """)
    db.execute("""
        CREATE TABLE IF NOT EXISTS policy_turns(
            principal TEXT NOT NULL, conversation TEXT NOT NULL, turn INTEGER NOT NULL,
            prompt_checksum TEXT NOT NULL, cited_offsets TEXT NOT NULL,
            PRIMARY KEY(principal,conversation,turn),
            FOREIGN KEY(principal,conversation) REFERENCES policy_conversations(principal,conversation)
        )
    """)


def lookup(db, actor, identifier):
    if not db.execute("""
        SELECT 1 FROM policy_conversations WHERE principal=? AND conversation=?
    """, (actor["principal"], identifier)).fetchone():
        raise ServiceError(404, "conversation_not_found", "Conversation not found")


def create(db, actor, data):
    identifier = identity.key(data.get("conversation"), "conversation")
    db.execute("INSERT OR IGNORE INTO policy_conversations VALUES(?,?)", (actor["principal"], identifier))
    return {"conversation": identifier, "opened": True}


def pointers(citations):
    return [{field: entry[field] for field in POINTER_FIELDS} for entry in citations]


def pointer_from_stored(stored):
    if not isinstance(stored, dict):
        return {}
    return {field: stored[field] for field in POINTER_FIELDS if field in stored}


def parse_stored_entries(raw):
    """Return ``(pointer, lineage)`` pairs from a turn's JSON citation list."""
    try:
        items = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return []
    if not isinstance(items, list):
        return []
    entries = []
    for item in items:
        if not isinstance(item, dict):
            continue
        lineage = item.get("lineage")
        if not isinstance(lineage, dict):
            lineage = {}
        entries.append((pointer_from_stored(item), lineage))
    return entries


def read_live_refs(db, actor, reference_offsets):
    hits = []
    for stored in reference_offsets or []:
        record = pointer_from_stored(stored)
        current = corpus.resolve(db, actor, record)
        if current is not None:
            hit = retrieval.reconstructed(current, record)
            if hit is not None:
                hits.append(hit)
    return hits


def lineage_allows(lineage, entries_by_turn, _active=None):
    """Whether a stored citation may still supply context after redaction.

    Legacy pointers without lineage are treated as independently discovered.  A
    chain citation is allowed only when every turn/entry it continued from is
    still present and itself allowed.  Clearing a turn writes ``[]`` and therefore
    breaks the whole downstream continuation.
    """
    if not lineage or lineage.get("independent", True):
        return True
    sources = lineage.get("sources")
    if not isinstance(sources, list) or not sources:
        return False

    active = set() if _active is None else set(_active)
    for source in sources:
        if not isinstance(source, dict):
            return False
        turn = source.get("turn")
        if (turn, source.get("index")) in active:
            continue
        active.add((turn, source.get("index")))
        entries = entries_by_turn.get(turn)
        if not entries:
            return False
        index = source.get("index")
        if type(index) is int and not isinstance(index, bool) and 0 <= index < len(entries):
            _, source_lineage = entries[index]
            if not lineage_allows(source_lineage, entries_by_turn, active):
                return False
        elif not any(lineage_allows(item_lineage, entries_by_turn, active)
                     for _, item_lineage in entries):
            return False
    return True


def visible_match(visible, pointer):
    wanted = (pointer.get("document"), pointer.get("version"), pointer.get("section"))
    for row in visible:
        if retrieval.scope(row) == wanted and retrieval.reconstructed(row, pointer) is not None:
            return row
    return None


def load_old_citation(db, pointer):
    """Reconstruct one immutable old citation for internal alignment only."""
    if not all(type(pointer.get(field)) is int and not isinstance(pointer.get(field), bool)
               for field in ("version", "start", "end")):
        return None
    if not isinstance(pointer.get("document"), str) or not isinstance(pointer.get("section"), str):
        return None
    row = db.execute("""
        SELECT v.document, v.version, v.title, v.checksum, s.section, s.label,
               s.body, s.rowid AS section_rowid
        FROM policy_versions v
        JOIN policy_sections s USING(document, version)
        WHERE v.document=? AND v.version=? AND s.section=?
    """, (pointer["document"], pointer["version"], pointer["section"])).fetchone()
    if row is None:
        return None
    start, end = pointer["start"], pointer["end"]
    if not 0 <= start < end <= len(row["body"]):
        return None
    return {
        "key": tuple(pointer[field] for field in POINTER_FIELDS),
        "quote": row["body"][start:end],
        "order": (row["section_rowid"], start, end),
    }


def new_sentence_entries(visible, db, document):
    rows = [row for row in visible if row["document"] == document]
    if not rows:
        return []
    version = rows[0]["version"]
    section_rows = db.execute("""
        SELECT section, rowid FROM policy_sections
        WHERE document=? AND version=?
    """, (document, version)).fetchall()
    section_order = {row["section"]: row["rowid"] for row in section_rows}
    entries = []
    for row in rows:
        section_position = section_order.get(row["section"], 10**12)
        for start, quote in retrieval.sentences(row["body"]):
            end = start + len(quote)
            key = (document, version, row["section"], start, end)
            entries.append(SequenceEntry(
                key=key,
                text=quote,
                order=(section_position, start, end),
                payload={"row": row, "start": start, "end": end},
            ))
    entries.sort(key=lambda entry: entry.order)
    return entries


def select_anchors(db, actor, conversation, visible=None):
    """Resolve directly valid anchors and consensus-safe revision carry-overs."""
    if visible is None:
        visible = list(corpus.visible(db, actor))

    turn_rows = db.execute("""
        SELECT turn, cited_offsets FROM policy_turns
        WHERE principal=? AND conversation=? ORDER BY turn
    """, (actor["principal"], conversation)).fetchall()
    entries_by_turn = {row["turn"]: parse_stored_entries(row["cited_offsets"]) for row in turn_rows}

    # The live context window is still the two most recent turns.  All turns
    # are retained in entries_by_turn so redaction ancestry can be closed.
    recent_rows = turn_rows[-2:]
    anchors = {}
    sources = {}
    pending_groups: dict[tuple, dict[tuple, dict]] = {}

    def add_anchor(row, source):
        key = retrieval.scope(row)
        if key not in anchors:
            anchors[key] = row
            sources[key] = []
        if source is not None and source not in sources[key]:
            sources[key].append(dict(source))

    for turn_row in reversed(recent_rows):
        turn = turn_row["turn"]
        for index, (pointer, lineage) in enumerate(entries_by_turn[turn]):
            source = {"turn": turn, "index": index}
            if not lineage_allows(lineage, entries_by_turn):
                continue
            current = visible_match(visible, pointer)
            if current is not None:
                add_anchor(current, source)
                continue

            old_citation = load_old_citation(db, pointer)
            if old_citation is None:
                continue
            group_key = (pointer["document"], pointer["version"])
            group = pending_groups.setdefault(group_key, {})
            previous = group.get(old_citation["key"])
            if previous is None:
                group[old_citation["key"]] = {"citation": old_citation, "sources": [source]}
            elif source not in previous["sources"]:
                previous["sources"].append(source)

    for (document, _old_version), old_map in pending_groups.items():
        old_entries = [
            SequenceEntry(
                key=data["citation"]["key"],
                text=data["citation"]["quote"],
                order=data["citation"]["order"],
                payload=data,
            )
            for data in old_map.values()
        ]
        old_entries.sort(key=lambda entry: entry.order)
        new_entries = new_sentence_entries(visible, db, document)
        if not old_entries or not new_entries:
            continue

        target_data = max(
            old_map.values(),
            key=lambda data: max((source["turn"], source["index"]) for source in data["sources"]),
        )
        target_key = target_data["citation"]["key"]
        alignment = align_exact(old_entries, new_entries, target_old_key=target_key)

        # Only pairs forced by every maximum pairing are trusted.  Ambiguous
        # duplicate wording must not point the follow-up at the wrong offset.
        for pair in alignment.forced:
            data = old_map[pair.old.key]
            new_row = pair.new.payload["row"]
            for source in data["sources"]:
                add_anchor(new_row, source)

    return AnchorSelection(rows=list(anchors.values()), sources=sources)


def find_anchors(db, actor, conversation):
    return select_anchors(db, actor, conversation).rows


def lineage_for_citation(ref, trace, profile, selection):
    if not profile["follow_up"] or trace.get("independent"):
        return {"independent": True, "sources": []}
    scope = retrieval.scope(ref)
    return {"independent": False, "sources": [dict(source) for source in selection.sources.get(scope, [])]}


def answer(db, actor, data):
    question = identity.phrase(data.get("question"), "question", 500)
    limit = identity.int_range(data.get("limit", 2), "limit", 1, 5)
    conversation = identity.key(data.get("conversation"), "conversation")
    lookup(db, actor, conversation)

    # One authorized corpus snapshot is used for anchor取证 and answer ranking.
    corpus_sections = list(corpus.visible(db, actor))
    selection = select_anchors(db, actor, conversation, corpus_sections)
    profile = retrieval.query_profile(question)
    use_anchors = selection.rows if profile["follow_up"] else []
    references, traces = retrieval.rank_traced(corpus_sections, question, use_anchors, limit)

    turn = db.execute("""
        SELECT COALESCE(MAX(turn),0)+1 FROM policy_turns WHERE principal=? AND conversation=?
    """, (actor["principal"], conversation)).fetchone()[0]

    stored_citations = []
    for ref, trace in zip(references, traces):
        pointer = pointers([ref])[0]
        lineage = lineage_for_citation(ref, trace, profile, selection)
        stored_citations.append({**pointer, "lineage": lineage})

    db.execute("INSERT INTO policy_turns VALUES(?,?,?,?,?)", (
        actor["principal"], conversation, turn, sha256(question.encode()).hexdigest(),
        json.dumps(stored_citations, ensure_ascii=False),
    ))
    return {
        "conversation": conversation, "turn": turn, **retrieval.format_answer(references),
        "context_sections": retrieval.anchor_summary(use_anchors),
    }


def history(db, actor, data):
    identifier = identity.key(data.get("conversation"), "conversation")
    lookup(db, actor, identifier)
    after = identity.int_range(data.get("after", 0), "after", 0, 1_000_000)
    limit = identity.int_range(data.get("limit", 10), "limit", 1, 30)
    rows = db.execute("""
        SELECT turn,cited_offsets FROM policy_turns WHERE principal=? AND conversation=? AND turn>?
        ORDER BY turn LIMIT ?
    """, (actor["principal"], identifier, after, limit + 1)).fetchall()
    active_turns = []
    for row in rows[:limit]:
        citations = read_live_refs(db, actor, json.loads(row["cited_offsets"]))
        active_turns.append({"turn": row["turn"], **retrieval.format_answer(citations)})
    return {"conversation": identifier, "turns": active_turns,
            "next_after": active_turns[-1]["turn"] if len(rows) > limit else None}


def erase(db, actor, data):
    identifier = identity.key(data.get("conversation"), "conversation")
    lookup(db, actor, identifier)
    args = (actor["principal"], identifier)
    removed = db.execute("DELETE FROM policy_turns WHERE principal=? AND conversation=?", args).rowcount
    db.execute("DELETE FROM policy_conversations WHERE principal=? AND conversation=?", args)
    return {"deleted": identifier, "removed_turns": removed}


def list_conversations(db, actor, data):
    limit = identity.int_range(data.get("limit", 25), "limit", 1, 100)
    after = data.get("after")
    if after is not None:
        after = identity.key(after, "after")
    results = db.execute("""
        SELECT c.conversation,COUNT(t.turn) AS turns FROM policy_conversations c
        LEFT JOIN policy_turns t USING(principal,conversation)
        WHERE c.principal=? AND c.conversation>? GROUP BY c.conversation ORDER BY c.conversation LIMIT ?
    """, (actor["principal"], after or "", limit + 1)).fetchall()
    return {"items": [dict(row) for row in results[:limit]],
            "next_after": results[limit - 1]["conversation"] if len(results) > limit else None}


def cite_turn(db, actor, data):
    code = identity.key(data.get("conversation"), "conversation")
    lookup(db, actor, code)
    turn = identity.int_range(data.get("turn"), "turn", 1, 1_000_000)
    found = db.execute("""
        SELECT cited_offsets FROM policy_turns WHERE principal=? AND conversation=? AND turn=?
    """, (actor["principal"], code, turn)).fetchone()
    if found is None:
        raise ServiceError(404, "turn_not_found", "Conversation turn not found")
    permitted = read_live_refs(db, actor, json.loads(found["cited_offsets"]))
    return {"conversation": code, "turn": turn, **retrieval.format_answer(permitted)}


def clear_context(db, actor, data):
    code = identity.key(data.get("conversation"), "conversation")
    lookup(db, actor, code)
    through = identity.int_range(data.get("through"), "through", 1, 1_000_000)
    redacted = db.execute("""
        UPDATE policy_turns SET cited_offsets='[]'
        WHERE principal=? AND conversation=? AND turn<=? AND cited_offsets<>'[]'
    """, (actor["principal"], code, through)).rowcount
    return {"conversation": code, "through": through, "redacted_turns": redacted}
