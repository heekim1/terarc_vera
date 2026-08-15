import pytest

from auth.auth_store import create_local_user, init_auth_db, list_users, count_users


@pytest.fixture
def auth_db(tmp_path, monkeypatch):
    db_path = str(tmp_path / "test_auth.sqlite")
    monkeypatch.setenv("AUTH_DB_PATH", db_path)
    init_auth_db()
    return db_path


def _create_user(email: str, name: str):
    from auth.auth_service import _hash_password

    return create_local_user(email, _hash_password("password123"), name)


def test_search_users_by_email_and_name(auth_db):
    alice = _create_user("alice@example.com", "Alice Admin")
    _create_user("bob@example.com", "Bob Builder")

    email_hits = list_users(search="alice@", limit=10)
    assert len(email_hits) == 1
    assert email_hits[0].id == alice.id

    name_hits = list_users(search="builder", limit=10)
    assert len(name_hits) == 1
    assert name_hits[0].email == "bob@example.com"

    assert count_users(search="alice@") == 1
    assert count_users() == 2
