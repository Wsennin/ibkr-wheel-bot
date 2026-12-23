"""
Guard: every status literal the code writes must exist in the DB constraint.

This guards against a one-word typo — `_sweep_expired_rows()` wrote 'COMPLETED' to
zero_dte_log, which is valid for `campaigns` but not for that table. Nothing
caught it until the sweep ran against a real database, and even then it
surfaced only as a CheckViolationError inside a try/except, aborting the sweep
and leaving the rows OPEN — the exact state that re-triggers the sweep on the
next startup. It fired on every restart and never settled.

The failure mode this pins is specifically that the same word is legal in one
table and illegal in another, so neither the literal nor the constraint looks
wrong in isolation.

LIMIT: static scan of literals only. `zero_dte_cc.py` assembles its SET clause
from a placeholder list and passes status as a bind parameter, so nothing here
can see what it writes. Covering that needs a real database.
"""
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SCHEMA_SQL = REPO / "db" / "schema.sql"

#: Tables whose status column carries a CHECK constraint we want enforced.
GUARDED_TABLES = ("zero_dte_log", "zero_dte_cc_log", "campaigns", "positions")


def _valid_statuses(table: str) -> set[str]:
    """Pull the CHECK (status IN (...)) allow-list for a table out of schema.sql.

    Two sources, in order of authority:

    1. `ALTER TABLE ... ADD CONSTRAINT <table>_status_check` — the schema
       widens constraints this way (FROZEN was added to both 0DTE tables), so
       a later one supersedes the CREATE TABLE definition. Last wins.
    2. The `status ... CHECK (status IN (...))` inside that table's own
       CREATE TABLE block.

    Deliberately NOT proximity-based. An earlier version of this helper took
    the nearest preceding `status IN (...)` within a character window and
    silently attributed zero_dte_log's allow-list to `campaigns`, because the
    two definitions sit near each other — which would have made this whole
    file report confident nonsense.
    """
    sql = SCHEMA_SQL.read_text()

    # 1. Named ALTER constraints for exactly this table.
    named = re.findall(
        rf"ADD\s+CONSTRAINT\s+{table}_status_check\s+CHECK\s*\(\s*status\s+IN\s*\(([^)]*)\)",
        sql, re.IGNORECASE,
    )
    if named:
        return set(re.findall(r"'([A-Z_]+)'", named[-1]))

    # 2. Fall back to this table's CREATE TABLE block, bounded to that block.
    block = re.search(
        rf"CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?{table}\s*\((.*?)\n\);",
        sql, re.IGNORECASE | re.DOTALL,
    )
    if not block:
        return set()
    inner = re.search(r"status\s+IN\s*\(([^)]*)\)", block.group(1), re.IGNORECASE)
    return set(re.findall(r"'([A-Z_]+)'", inner.group(1))) if inner else set()


def _literal_status_writes() -> list[tuple[Path, str, str]]:
    """Every `UPDATE <guarded table> SET status = 'LITERAL'` in the tree.

    Returns (path, table, status) triples.
    """
    found: list[tuple[Path, str, str]] = []
    for path in REPO.rglob("*.py"):
        if any(part in {".venv", "venv", "tests", "__pycache__"} for part in path.parts):
            continue
        text = path.read_text(errors="ignore")
        for table in GUARDED_TABLES:
            for m in re.finditer(
                rf"UPDATE\s+{table}\s+SET\s+status\s*=\s*'([A-Z_]+)'", text, re.IGNORECASE
            ):
                found.append((path, table, m.group(1)))
    return found


class TestStatusLiterals:
    def test_schema_parses(self):
        """If this fails the guard below is vacuous rather than passing."""
        zero_dte = _valid_statuses("zero_dte_log")
        assert {"OPEN", "EOD_CLOSED", "ASSIGNED"} <= zero_dte
        assert "COMPLETED" not in zero_dte
        # The collision: same word, different table.
        assert "COMPLETED" in _valid_statuses("campaigns")

    def test_scan_finds_something(self):
        """A regex that silently stops matching would pass every other test."""
        assert _literal_status_writes(), (
            "no literal status writes found anywhere — the scan has broken"
        )

    def test_every_literal_status_write_is_allowed(self):
        violations = [
            f"{path.relative_to(REPO)} writes '{status}' to {table} "
            f"(allowed: {sorted(_valid_statuses(table))})"
            for path, table, status in _literal_status_writes()
            if status not in _valid_statuses(table)
        ]
        assert not violations, "status literal rejected by its CHECK constraint:\n" + \
            "\n".join(violations)
