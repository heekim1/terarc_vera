import pytest

from auth.auth_store import create_local_user, init_auth_db, record_token_usage, usage_dashboard_data


@pytest.fixture
def auth_db(tmp_path, monkeypatch):
    db_path = str(tmp_path / "test_auth.sqlite")
    monkeypatch.setenv("AUTH_DB_PATH", db_path)
    init_auth_db()
    return db_path


def _create_user(email: str):
    from auth.auth_service import _hash_password

    return create_local_user(email, _hash_password("password123"), "Test User")


def test_usage_dashboard_by_model_and_user_models(auth_db):
    u1 = _create_user("alice@example.com")
    u2 = _create_user("bob@example.com")
    start = "2026-06-01T00:00:00Z"
    end = "2026-06-30T23:59:59Z"

    record_token_usage(
        u1.id,
        input_tokens=100,
        output_tokens=20,
        total_tokens=120,
        llm_calls=2,
        model="claude-sonnet-4-20250514",
        stack_id="anthropic-sonnet",
    )
    record_token_usage(
        u1.id,
        input_tokens=200,
        output_tokens=40,
        total_tokens=240,
        llm_calls=1,
        model="gpt-4.1",
        stack_id="openai-gpt41",
    )
    record_token_usage(
        u2.id,
        input_tokens=50,
        output_tokens=10,
        total_tokens=60,
        llm_calls=1,
        model="claude-sonnet-4-20250514",
        stack_id="anthropic-sonnet",
    )

    scoped = usage_dashboard_data(start_iso=start, end_iso=end, user_id=u1.id)
    assert len(scoped["by_model"]) == 2
    models = {row["model"] for row in scoped["by_model"]}
    assert models == {"claude-sonnet-4-20250514", "gpt-4.1"}
    assert scoped["totals"]["total_tokens"] == 360

    admin = usage_dashboard_data(start_iso=start, end_iso=end, include_by_user=True)
    assert admin["by_user"]["total"] == 2
    assert len(admin["by_user"]["items"]) == 2
    assert admin["by_user_models"]["total"] == 3
    assert len(admin["by_user_models"]["items"]) == 3
    user_model_pairs = {(r["user_id"], r["model"]) for r in admin["by_user_models"]["items"]}
    assert (u1.id, "claude-sonnet-4-20250514") in user_model_pairs
    assert (u1.id, "gpt-4.1") in user_model_pairs
    assert (u2.id, "claude-sonnet-4-20250514") in user_model_pairs


def test_new_model_appears_from_records(auth_db):
    user = _create_user("newmodel@example.com")
    start = "2026-06-01T00:00:00Z"
    end = "2026-06-30T23:59:59Z"

    record_token_usage(
        user.id,
        input_tokens=10,
        output_tokens=5,
        total_tokens=15,
        llm_calls=1,
        model="brand-new-model-v1",
        stack_id="custom-stack",
    )

    data = usage_dashboard_data(start_iso=start, end_iso=end, user_id=user.id)
    assert data["by_model"][0]["model"] == "brand-new-model-v1"
    assert data["by_model"][0]["stack_id"] == "custom-stack"


def test_usage_dashboard_by_user_pagination(auth_db):
    start = "2026-06-01T00:00:00Z"
    end = "2026-06-30T23:59:59Z"
    for idx in range(5):
        user = _create_user(f"user{idx}@example.com")
        record_token_usage(
            user.id,
            input_tokens=10 * (idx + 1),
            output_tokens=5,
            total_tokens=10 * (idx + 1) + 5,
            llm_calls=1,
            model="claude-sonnet-4-20250514",
        )

    page1 = usage_dashboard_data(
        start_iso=start,
        end_iso=end,
        include_by_user=True,
        by_user_limit=2,
        by_user_offset=0,
    )
    assert page1["by_user"]["total"] == 5
    assert len(page1["by_user"]["items"]) == 2
    assert page1["by_user"]["limit"] == 2

    page2 = usage_dashboard_data(
        start_iso=start,
        end_iso=end,
        include_by_user=True,
        by_user_limit=2,
        by_user_offset=2,
    )
    assert len(page2["by_user"]["items"]) == 2
    page1_ids = {row["user_id"] for row in page1["by_user"]["items"]}
    page2_ids = {row["user_id"] for row in page2["by_user"]["items"]}
    assert page1_ids.isdisjoint(page2_ids)
