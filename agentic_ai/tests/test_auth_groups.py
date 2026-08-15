"""Access groups and user membership."""

from __future__ import annotations

from auth.auth_store import (
    create_group,
    create_local_user,
    delete_group,
    get_group_by_name,
    init_auth_db,
    list_group_names_for_user,
    list_groups,
    set_user_groups,
    update_group,
)


def test_create_list_assign_groups(tmp_path, monkeypatch):
    db = tmp_path / "auth.sqlite"
    monkeypatch.setenv("AUTH_DB_PATH", str(db))
    init_auth_db()

    g1 = create_group("oncology", "Oncology", "Clinical oncology team")
    g2 = create_group("clinical-ops", display_name="Clinical Ops")
    assert g1.name == "oncology"
    assert get_group_by_name("Oncology") is not None  # lookup normalizes case
    assert get_group_by_name("oncology") is not None

    groups = list_groups()
    assert {g.name for g in groups} == {"oncology", "clinical-ops"}
    assert next(g for g in groups if g.name == "oncology").member_count == 0

    user = create_local_user("alice@example.com", "hash", "Alice")
    set_user_groups(user.id, [g1.id, g2.id])
    assert list_group_names_for_user(user.id) == ["clinical-ops", "oncology"]

    groups = list_groups()
    assert next(g for g in groups if g.name == "oncology").member_count == 1

    set_user_groups(user.id, [g2.id])
    assert list_group_names_for_user(user.id) == ["clinical-ops"]

    updated = update_group(g1.id, display_name="Oncology Team", description=None)
    assert updated is not None
    assert updated.display_name == "Oncology Team"
    assert updated.description is None

    assert delete_group(g1.id) is True
    assert get_group_by_name("oncology") is None
    # membership cascade
    assert list_group_names_for_user(user.id) == ["clinical-ops"]


def test_group_name_validation(tmp_path, monkeypatch):
    db = tmp_path / "auth.sqlite"
    monkeypatch.setenv("AUTH_DB_PATH", str(db))
    init_auth_db()
    try:
        create_group("Bad Name")
        assert False, "expected ValueError"
    except ValueError:
        pass
    try:
        create_group("1starts-digit")
        assert False, "expected ValueError"
    except ValueError:
        pass
