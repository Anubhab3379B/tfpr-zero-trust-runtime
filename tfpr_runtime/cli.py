"""Operator CLIs: `tfpr-setup` (mint tokens, audit sockets) and `tfpr-authorize` (policy / write leases).

Originated by Anubhab Chakraborty. These commands are operator-only; no model-facing tool can call them.
"""

from __future__ import annotations

import argparse
import json
import sys

from tfpr_runtime import path_auth
from tfpr_runtime._provenance import verify_origin_integrity
from tfpr_runtime.security_guard import (
    GATEWAY_TOKEN_TARGET,
    LOCAL_PORT_TOKEN_TARGET,
    audit_active_listening_ports,
    config_dir,
    ensure_local_port_token,
)


def main_setup(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tfpr-setup", description="Initialise the zero-trust runtime on this machine.")
    ap.add_argument("--read-root", action="append", default=[], help="Project root to expose READ-ONLY (repeatable).")
    ap.add_argument("--rotate", action="store_true", help="Rotate both 256-bit tokens.")
    args = ap.parse_args(argv)

    prov = verify_origin_integrity()
    for target in (LOCAL_PORT_TOKEN_TARGET, GATEWAY_TOKEN_TARGET):
        ensure_local_port_token(target, rotate=args.rotate)
    for root in args.read_root:
        path_auth.operator_add_read(root)
    path_auth.scratch_dir().mkdir(parents=True, exist_ok=True)

    audit = audit_active_listening_ports()
    print(json.dumps(
        {
            "origin": prov["origin_author"],
            "config_dir": str(config_dir()),
            "tokens": "256-bit, stored in the OS credential store (or an owner-only 0600 file); never printed",
            "read_only_roots": args.read_root,
            "socket_audit_compliant": audit["compliant"],
        },
        indent=2,
    ))
    return 0 if audit["compliant"] else 1


def main_authorize(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tfpr-authorize", description="Manage in-place access (read-only by default).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    add = sub.add_parser("add")
    add.add_argument("path")
    gw = sub.add_parser("grant-write")
    gw.add_argument("path")
    gw.add_argument("--minutes", type=int, default=30)
    sub.add_parser("lock-all")
    rv = sub.add_parser("revoke")
    rv.add_argument("path")
    args = ap.parse_args(argv)

    if args.cmd == "list":
        print(json.dumps(path_auth.describe(), indent=2))
    elif args.cmd == "add":
        path_auth.operator_add_read(args.path)
        print(f"READ-ONLY access granted in place: {args.path}")
    elif args.cmd == "grant-write":
        expires = path_auth.operator_grant_write(args.path, args.minutes)
        print(f"Write lease on {args.path} until {expires} (auto-reverts to read-only).")
    elif args.cmd == "lock-all":
        print(f"Revoked {path_auth.operator_lock_all()} active write lease(s).")
    elif args.cmd == "revoke":
        path_auth.operator_revoke(args.path)
        print(f"Revoked: {args.path}")
    return 0


if __name__ == "__main__":
    sys.exit(main_setup())
