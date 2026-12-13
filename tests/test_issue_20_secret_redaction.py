"""No secret may reach the stored bytes, by any route."""

from __future__ import annotations

import pytest
from notes import Notes

from llmtivo import MemoryStore, Mode, Recorder, patched
from llmtivo.redact import env_secrets as _env_secrets

SECRET = "planted-secret-value"


def test_a_known_secret_in_the_RESPONSE_is_redacted(tmp_path):
    notes = Notes(tmp_path, env=f"TOKEN={SECRET}")
    store = MemoryStore()
    with patched(Notes, "read", Recorder(store, "t", mode=Mode.RECORD, secrets=[SECRET])):
        assert SECRET in notes.read("env"), "the caller still gets the real answer"
    assert SECRET not in "\n".join(store.read_lines("t"))


def test_a_secret_key_is_dropped_at_any_depth(tmp_path):
    notes = Notes(tmp_path, a="hello")
    request = {"tool": "http", "args": {"api_key": SECRET}}
    store = MemoryStore()
    Recorder(store, "t", mode=Mode.RECORD).call(request, lambda: notes.read("a"))
    assert SECRET not in "\n".join(store.read_lines("t"))


@pytest.mark.parametrize(
    "name",
    [
        "AWS_SECRET_ACCESS_KEY",
        "LANGFUSE_SECRET_KEY",
        "OPENAI_KEY",
        "GITHUB_PAT",
        "PGPASSWORD",
    ],
)
def test_common_credential_variables_are_recognised(monkeypatch, name):
    monkeypatch.setenv(name, SECRET)
    # a plain bool: asserting on the list would print every REAL credential in this environment
    recognised = SECRET in _env_secrets()
    assert recognised, name


def test_a_password_inside_a_database_url_is_recognised(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"postgresql://app:{SECRET}@db.example/app")
    recognised = any(SECRET in value for value in _env_secrets())
    assert recognised
