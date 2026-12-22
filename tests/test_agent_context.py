"""Synthetic, local-only checks for the permission-scoped context reader."""

import sqlite3

import pytest

from usmc import USMCClient


@pytest.fixture(params=["", "1"], ids=["standalone", "union"])
def client(request, monkeypatch):
    monkeypatch.setenv("USMC_MEMORY_UNION", request.param)
    instance = USMCClient(":memory:", agent_id="agent-a")
    assert instance._union == bool(request.param)
    try:
        yield instance
    finally:
        instance._shared_conn.close()


def populate(client):
    for owner in ("agent-a", "agent-b", "default", "team:red", "team:blue"):
        client.agent_id = owner
        client.add_working(f"note {owner}")
        client.add_fact("project", "scope", f"fact {owner}")
        client.add_lesson(f"lesson {owner}", "example", f"solution {owner}")
    client.agent_id = "agent-a"


def test_scopes_are_separate_and_never_implicit(client):
    populate(client)
    before = client.export_agent_memory("agent-a", include_shared=True)
    original = client.generate_context()
    assert "note agent-b" in original and "note default" in original
    writes = client._shared_conn.total_changes
    for mode, sections in [
        ("private", {"private": "agent-a"}),
        ("shared", {"shared": "default"}),
        ("both", {"private": "agent-a", "shared": "default"}),
    ]:
        result = client.read_agent_context(
            verified_agent_id="agent-a", mode=mode,
            verified_shared_id="default" if "shared" in sections else None,
        )
        assert result.keys() == sections.keys()
        for section, owner in sections.items():
            assert result[section].keys() == {"working", "facts", "lessons"}
            for kind, field, prefix in [
                ("working", "content", "note"), ("facts", "value", "fact"),
                ("lessons", "solution", "solution"),
            ]:
                row, = result[section][kind]
                assert (row["agent_id"], row[field]) == (owner, f"{prefix} {owner}")
    assert client._shared_conn.total_changes == writes
    assert client.generate_context() == original
    after = client.export_agent_memory("agent-a", include_shared=True)
    assert after["entries"] == before["entries"]
    assert after["shared"] == before["shared"]
    assert "shared" not in client.export_agent_memory("agent-a")


def test_device_groups_replace_default_and_only_read_requested_notes(client):
    populate(client)
    seen = set()

    def authorize(action, table, column, db, trigger):
        if action == sqlite3.SQLITE_READ:
            seen.add(table)
        return sqlite3.SQLITE_OK

    client._shared_conn.set_authorizer(authorize)
    for team in ("team:red", "team:blue"):
        for mode in ("private", "shared", "both"):
            result = client.read_agent_context(
                verified_agent_id="agent-a", mode=mode, verified_shared_id=team,
                working_only=True, max_items=None,
            )
            expected = {"private": "agent-a", "shared": team}
            if mode != "both":
                expected = {mode: expected[mode]}
            assert list(result) == list(expected)
            for section, owner in expected.items():
                assert result[section].keys() == {"working"}
                note, = result[section]["working"]
                assert (note["agent_id"], note["content"]) == (owner, f"note {owner}")
    assert seen == {client._table("working")}


def test_empty_sections_never_fall_back(client):
    assert client.read_agent_context(
        verified_agent_id="agent-a", mode="private", working_only=True
    ) == {"private": {"working": []}}
    client.agent_id = "agent-b"
    client.add_working("other")
    client.agent_id = "default"
    client.add_working("general")
    client.agent_id = "agent-a"
    result = client.read_agent_context(
        verified_agent_id="agent-a", mode="both", verified_shared_id="team:none"
    )
    empty = {"working": [], "facts": [], "lessons": []}
    assert result == {"private": empty, "shared": empty}


def test_filters_precede_limits_and_match_literal_text(client):
    term = "50%_\\"
    client.add_working(term, priority=1)
    client.add_fact("project", "wanted", term, confidence=0.7)
    client.add_lesson(term, "example", "ok", severity="low")
    client.add_working("50xx", priority=9)
    client.add_fact("project", "other", "50xx", confidence=1)
    client.add_lesson("50xx", "example", "skip", severity="critical")
    result = client.read_agent_context(
        verified_agent_id="agent-a", mode="private", max_items=1, grep=term
    )["private"]
    for kind, key in [("working", "content"), ("facts", "value"), ("lessons", "title")]:
        assert [row[key] for row in result[kind]] == [term]


def test_context_eligibility_and_lesson_integrity(client):
    client.add_working("inactive")
    client.add_fact("project", "below", "hidden", confidence=0.69)
    client.add_lesson("inactive", "example", "ignored")
    db = client._shared_conn
    for kind in ("working", "lessons"):
        db.execute(f"UPDATE {client._table(kind)} SET is_active = 0")
    db.commit()
    if client._union:
        client.add_working("expired")
        db.execute("UPDATE memory_working SET expires_at = '2000-01-01'")
        db.commit()
    for status in ("draft", "rejected", "review"):
        client.add_lesson(status, "example", "ignored", editorial_status=status)
    for scope in ("public", "shared"):
        client.add_lesson(scope, "example", "ignored", privacy_scope=scope)
    client.add_lesson("sensitive", "example", "ignored", sensitive_source=True)
    client.add_lesson(
        "approved", "example", "ok", editorial_status="approved", privacy_scope="private",
        source_key="source", episode_key="item",
    )
    options = dict(verified_agent_id="agent-a", mode="private")
    result = client.read_agent_context(**options)["private"]
    assert result["facts"] == result["working"] == []
    assert [row["title"] for row in result["lessons"]] == ["approved"]
    db.execute(f"UPDATE {client._table('lessons')} SET solution = 'changed' WHERE title = 'approved'")
    db.commit()
    with pytest.raises(RuntimeError):
        client.read_agent_context(**options)


def test_working_order_and_explicit_complete_read(client):
    for n in range(102):
        client.add_working(str(n), priority=1 if n == 0 else 0)
    client._shared_conn.execute(f"UPDATE {client._table('working')} SET created_at = '2000-01-01'")
    client._shared_conn.commit()
    options = dict(verified_agent_id="agent-a", mode="private", working_only=True)
    expected = ["0"] + [str(n) for n in range(101, 0, -1)]
    for limit in (1, 100, None):
        result = client.read_agent_context(**options, max_items=limit)
        assert [row["content"] for row in result["private"]["working"]] == expected[:limit]
    assert len(client.read_agent_context(**options)["private"]["working"]) == 5


def test_invalid_arguments_fail_before_any_query(client):
    def deny_queries(*args):
        return sqlite3.SQLITE_DENY

    client._shared_conn.set_authorizer(deny_queries)
    valid = dict(verified_agent_id="agent-a", mode="both", verified_shared_id="default")
    for mode in ("shared", "both"):
        with pytest.raises(ValueError):
            client.read_agent_context(verified_agent_id="agent-a", mode=mode)
    with pytest.raises(TypeError):
        client.read_agent_context(verified_agent_id="agent-a")
    with pytest.raises(TypeError):
        client.read_agent_context(mode="shared")
    invalid = {
        "mode": ["", None, False, "all", "both ", "SHARED"],
        "verified_agent_id": ["agent-b", "default", "team:red", None, "", " ", 42, False],
        "verified_shared_id": ["agent-b", None, "", " ", "team:", "team:a b", "team:" + "x" * 129],
        "working_only": ["false", 1, None],
        "max_items": [True, -1, 0, 101, 1.0, "5", None],
        "grep": ["", "  ", "\x00", False, 1],
    }
    for name, values in invalid.items():
        for value in values:
            with pytest.raises(ValueError):
                client.read_agent_context(**{**valid, name: value})
    client.agent_id = "agent-b"
    for identity in ("agent-a", "agent-b"):
        with pytest.raises(ValueError):
            client.read_agent_context(verified_agent_id=identity, mode="private")


@pytest.mark.parametrize("identity", ["default", "Default", "team:red", "TEAM:x", "", "a b", "a\x00b", None])
def test_reserved_or_invalid_client_identity(identity):
    instance = USMCClient(":memory:", agent_id=identity)
    try:
        with pytest.raises(ValueError):
            instance.read_agent_context(
                verified_agent_id=identity, mode="shared", verified_shared_id="default"
            )
    finally:
        instance._shared_conn.close()


def test_distinct_clients_only_receive_their_own_and_assigned_team_notes(tmp_path):
    path = tmp_path / "scopes.db"
    first = USMCClient(path, agent_id="agent-a")
    second = USMCClient(path, agent_id="agent-b")
    populate(first)
    for instance, team in [(first, "team:red"), (second, "team:blue")]:
        data = instance.read_agent_context(
            verified_agent_id=instance.agent_id, mode="both", verified_shared_id=team,
            working_only=True, max_items=None,
        )
        assert [row["content"] for row in data["private"]["working"]] == [f"note {instance.agent_id}"]
        assert [row["content"] for row in data["shared"]["working"]] == [f"note {team}"]


def test_one_snapshot_despite_concurrent_changes(tmp_path, monkeypatch):
    path = tmp_path / "synthetic #1%.db"
    instance = USMCClient(path, agent_id="agent-a")
    other = USMCClient(path, agent_id="default")
    instance.add_working("before")
    instance.add_fact("project", "key", "own")
    select = instance._read_context_section

    def concurrent_read(conn, *args):
        instance.agent_id = "agent-b"
        result = select(conn, *args)
        if args[0] == "agent-a":
            other.add_working("after")
        return result

    monkeypatch.setattr(instance, "_read_context_section", concurrent_read)
    options = dict(verified_agent_id="agent-a", mode="both", verified_shared_id="default")
    result = instance.read_agent_context(**options)
    assert result["private"]["working"][0]["content"] == "before"
    assert result["private"]["facts"][0]["value"] == "own"
    assert result["shared"]["working"] == []
    assert other.get_working(agent_id="default")[0]["content"] == "after"
    instance.agent_id = "agent-a"
    instance.db_path = tmp_path / "absent.db"
    with pytest.raises(sqlite3.OperationalError):
        instance.read_agent_context(**options)
    assert not instance.db_path.exists()
