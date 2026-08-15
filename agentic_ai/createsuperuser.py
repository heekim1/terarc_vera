#!/usr/bin/env python3
"""
Create or promote a Django-style superuser for the admin UI.

Usage (from agentic_ai/):
  python createsuperuser.py
  python createsuperuser.py --email admin@example.com --no-input
"""

from __future__ import annotations

import argparse
import getpass
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR.parent / ".env", override=True)
load_dotenv(BASE_DIR / ".env", override=True)

from auth.auth_service import _hash_password  # noqa: E402
from auth.auth_store import auth_db_path, create_superuser_local, init_auth_db  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Create a Terarc Vera superuser account.")
    parser.add_argument("--email", help="Admin email (local login)")
    parser.add_argument("--display-name", default="Admin", help="Display name")
    parser.add_argument(
        "--no-input",
        action="store_true",
        help="Non-interactive; requires --email and ADMIN_PASSWORD env var",
    )
    args = parser.parse_args()

    init_auth_db()
    print(f"Auth database: {auth_db_path()}")

    email = (args.email or "").strip().lower()
    display_name = (args.display_name or "Admin").strip()

    if not email and not args.no_input:
        email = input("Email: ").strip().lower()
    if not email:
        print("Error: email is required.", file=sys.stderr)
        return 1

    if args.no_input:
        password = os.getenv("ADMIN_PASSWORD", "").strip()
        if not password:
            print("Error: set ADMIN_PASSWORD for --no-input mode.", file=sys.stderr)
            return 1
    else:
        password = getpass.getpass("Password: ")
        confirm = getpass.getpass("Password (again): ")
        if password != confirm:
            print("Error: passwords do not match.", file=sys.stderr)
            return 1
        if len(password) < 8:
            print("Error: password must be at least 8 characters.", file=sys.stderr)
            return 1

    user = create_superuser_local(email, _hash_password(password), display_name or None)
    print(f"Superuser ready: id={user.id} email={user.email} is_superuser={user.is_superuser}")
    print("Sign in at: http://localhost:5173/admin")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
