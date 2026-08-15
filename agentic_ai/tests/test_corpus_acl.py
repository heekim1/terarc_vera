"""Corpus ACL filter construction (single Chroma where / SQL AND)."""

from __future__ import annotations

from corpus.corpus_acl import (
    CorpusAcl,
    CorpusScope,
    append_sql_acl,
    chroma_where_for_acl,
    metadata_allowed,
    merge_corpus_scopes,
    public_builtin_scopes,
    resolve_corpus_acl,
    sql_acl_clause,
)


def test_unrestricted_no_filter():
    acl = CorpusAcl(unrestricted=True)
    assert chroma_where_for_acl(acl) is None
    assert chroma_where_for_acl(acl, base={"content_type": "publication_pdf"}) == {
        "content_type": "publication_pdf"
    }
    assert sql_acl_clause(acl) is None
    assert append_sql_acl("SELECT * FROM catalog_documents", acl) == "SELECT * FROM catalog_documents"


def test_deny_all():
    acl = CorpusAcl(unrestricted=False, scopes=())
    assert acl.deny_all
    assert chroma_where_for_acl(acl) is None
    assert sql_acl_clause(acl) == "0"
    assert "WHERE 0" in append_sql_acl("SELECT * FROM catalog_documents", acl)


def test_publication_only_chroma_and_sql():
    acl = CorpusAcl(
        unrestricted=False,
        scopes=(CorpusScope(resource_type="Publication"),),
    )
    where = chroma_where_for_acl(acl)
    assert where is not None
    assert "$or" in where or "resource_type" in where
    # Publication whole-type should include resource_type $in
    flat = str(where)
    assert "Publication" in flat

    with_base = chroma_where_for_acl(acl, base={"source": {"$ne": ""}})
    assert with_base is not None
    assert with_base["$and"][0] == {"source": {"$ne": ""}}

    clause = sql_acl_clause(acl)
    assert clause is not None
    assert "Publication" in clause
    sql = append_sql_acl(
        "SELECT * FROM catalog_documents WHERE year = 2024 ORDER BY title LIMIT 10",
        acl,
    )
    assert "resource_type IN" in sql
    assert "ORDER BY title LIMIT 10" in sql
    assert sql.index("AND") < sql.index("ORDER BY")


def test_category_scope():
    acl = CorpusAcl(
        unrestricted=False,
        scopes=(CorpusScope(resource_type="Poster", category="AACR-2025"),),
    )
    where = chroma_where_for_acl(acl)
    assert where is not None
    assert metadata_allowed(
        {"resource_type": "Poster", "category": "AACR-2025"}, acl
    )
    assert not metadata_allowed(
        {"resource_type": "Poster", "category": "ASCO-2024"}, acl
    )
    assert not metadata_allowed({"resource_type": "Publication"}, acl)


def test_public_builtins(monkeypatch):
    monkeypatch.delenv("CORPUS_BUILTIN_RESOURCE_TYPES", raising=False)
    monkeypatch.delenv("CORPUS_PUBLIC_RESOURCE_TYPES", raising=False)
    scopes = public_builtin_scopes()
    assert {s.resource_type for s in scopes} == {"Flyer", "Poster", "Publication", "Document"}
    assert all(s.category is None for s in scopes)


def test_public_builtins_from_env(monkeypatch):
    monkeypatch.setenv("CORPUS_BUILTIN_RESOURCE_TYPES", "Report, Deck, Guideline")
    monkeypatch.delenv("CORPUS_PUBLIC_RESOURCE_TYPES", raising=False)
    scopes = public_builtin_scopes()
    assert [s.resource_type for s in scopes] == ["Report", "Deck", "Guideline"]


def test_resolve_no_groups_builtins_only(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTH_DB_PATH", str(tmp_path / "auth.sqlite"))
    monkeypatch.setenv("CORPUS_ACL_ENABLED", "true")
    monkeypatch.delenv("CORPUS_BUILTIN_RESOURCE_TYPES", raising=False)
    monkeypatch.delenv("CORPUS_PUBLIC_RESOURCE_TYPES", raising=False)
    from auth.auth_store import create_local_user, init_auth_db

    init_auth_db()
    user = create_local_user("acl@example.com", "hash", "A")
    acl = resolve_corpus_acl(user_id=user.id, is_superuser=False)
    assert not acl.unrestricted
    assert acl.whole_types() == {"Flyer", "Poster", "Publication", "Document"}
    assert not metadata_allowed({"resource_type": "Other"}, acl)
    assert metadata_allowed({"resource_type": "Flyer"}, acl)


def test_resolve_group_adds_to_builtins(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTH_DB_PATH", str(tmp_path / "auth.sqlite"))
    monkeypatch.setenv("CORPUS_ACL_ENABLED", "true")
    monkeypatch.delenv("CORPUS_BUILTIN_RESOURCE_TYPES", raising=False)
    monkeypatch.delenv("CORPUS_PUBLIC_RESOURCE_TYPES", raising=False)
    from auth.auth_store import (
        create_group,
        create_local_user,
        init_auth_db,
        set_group_corpus_scopes,
        set_user_groups,
    )

    init_auth_db()
    g = create_group("pubs-only", "Pubs")
    set_group_corpus_scopes(g.id, [{"resource_type": "Publication"}, {"resource_type": "Other"}])
    user = create_local_user("scoped@example.com", "hash", "S")
    set_user_groups(user.id, [g.id])

    acl = resolve_corpus_acl(user_id=user.id, is_superuser=False)
    assert not acl.unrestricted
    # Builtins always present even if group only listed Publication + Other
    assert acl.whole_types() == {"Flyer", "Poster", "Publication", "Document", "Other"}
    assert metadata_allowed({"resource_type": "Flyer"}, acl)
    assert metadata_allowed({"resource_type": "Other"}, acl)
    assert not metadata_allowed({"resource_type": "Guideline"}, acl)

    empty = create_group("empty", "Empty")
    set_user_groups(user.id, [empty.id])
    acl2 = resolve_corpus_acl(user_id=user.id, is_superuser=False)
    # Empty group scopes still leave public builtins
    assert not acl2.deny_all
    assert acl2.whole_types() == {"Flyer", "Poster", "Publication", "Document"}


def test_merge_scopes_dedupes():
    a = (CorpusScope(resource_type="Flyer"),)
    b = (CorpusScope(resource_type="Flyer"), CorpusScope(resource_type="Other"))
    merged = merge_corpus_scopes(a, b)
    assert len(merged) == 2
    assert {s.resource_type for s in merged} == {"Flyer", "Other"}


def test_acl_disabled(monkeypatch):
    monkeypatch.setenv("CORPUS_ACL_ENABLED", "false")
    acl = resolve_corpus_acl(user_id="anyone", is_superuser=False)
    assert acl.unrestricted


def test_superuser_unrestricted(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTH_DB_PATH", str(tmp_path / "auth.sqlite"))
    monkeypatch.setenv("CORPUS_ACL_ENABLED", "true")
    from auth.auth_store import create_local_user, init_auth_db

    init_auth_db()
    user = create_local_user("su@example.com", "hash", "SU")
    acl = resolve_corpus_acl(user_id=user.id, is_superuser=True)
    assert acl.unrestricted
