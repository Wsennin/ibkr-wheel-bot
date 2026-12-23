#!/bin/bash
set -euo pipefail

BACKUP_DIR="${BACKUP_DIR:-/backups}"
DB_HOST="${DB_HOST:-postgres-db}"
DB_PORT="${DB_PORT:-5432}"
DB_USER="${DB_USER:-wheel_admin}"
DB_NAME="${DB_NAME:-wheel_state}"
DB_PASSWORD="${DB_PASSWORD:?DB_PASSWORD must be set}"

export PGPASSWORD="$DB_PASSWORD"
PG_DUMP="pg_dump -h $DB_HOST -p $DB_PORT -U $DB_USER -d $DB_NAME --no-owner --no-acl"
RESTORE="psql -h $DB_HOST -p $DB_PORT -U $DB_USER"

# ── Retention tiers ────────────────────────────────────────────────────
DAILY_KEEP=7       # Keep all from last 7 days
WEEKLY_KEEP=4      # Keep 1 per Sunday for last 4 weeks
MONTHLY_KEEP=12    # Keep 1 per month (1st) for last 12 months
# Yearly (Jan 1st) — keep all, never pruned

# ── Helpers ─────────────────────────────────────────────────────────────

log() { echo "[backup] $(date '+%Y-%m-%d %H:%M:%S') $*"; }

is_sunday() { [ "$(date +%u)" = "7" ]; }
is_first_of_month() { [ "$(date +%d)" = "01" ]; }
is_first_of_year() { [ "$(date +%m%d)" = "0101" ]; }

do_dump() {
    mkdir -p "$BACKUP_DIR"
    local now_ts
    now_ts=$(date -u +%Y-%m-%d_%H%M%S)
    local fname="wheel_state_${now_ts}.sql.gz"
    local filepath="$BACKUP_DIR/$fname"
    local tmpfile="$BACKUP_DIR/.tmp_${now_ts}.sql"

    log "Starting dump → $fname"
    $PG_DUMP > "$tmpfile" 2>&1

    local size
    size=$(wc -c < "$tmpfile")
    if [ "$size" -lt 100 ]; then
        log "ERROR: dump suspiciously small (${size} bytes) — aborting."
        rm -f "$tmpfile"
        return 1
    fi

    gzip -f "$tmpfile" && mv "${tmpfile}.gz" "$filepath"
    log "Dump complete: $filepath ($(du -h "$filepath" | cut -f1))"
}

prune_daily() {
    # Delete daily dumps older than DAILY_KEEP days
    find "$BACKUP_DIR" -name 'wheel_state_*.sql.gz' -mtime +"$DAILY_KEEP" -delete 2>/dev/null || true
}

prune_weekly() {
    # Keep only Sunday dumps from the last WEEKLY_KEEP weeks.
    # Strategy: list weekly candidates, mark non-Sundays for deletion if older than DAILY_KEEP.
    local cutoff
    cutoff=$(date -d "-${DAILY_KEEP} days" +%Y-%m-%d)
    find "$BACKUP_DIR" -name 'wheel_state_*.sql.gz' | while read -r f; do
        local base fdate
        base=$(basename "$f")
        fdate=${base:12:10}  # extract YYYY-MM-DD from wheel_state_YYYY-MM-DD_HHMMSS.sql.gz
        if [[ "$fdate" < "$cutoff" ]]; then
            local dow
            dow=$(date -d "$fdate" +%u)
            if [ "$dow" != "7" ]; then
                rm -f "$f"
                log "Pruned (non-Sunday, >${DAILY_KEEP}d): $base"
            fi
        fi
    done

    # Now delete Sunday dumps older than WEEKLY_KEEP weeks
    local n=$((WEEKLY_KEEP * 7))
    find "$BACKUP_DIR" -name 'wheel_state_*.sql.gz' -mtime +"$n" -delete 2>/dev/null || true
}

prune_monthly() {
    # Delete monthly dumps (non-1st) older than DAILY_KEEP days
    local cutoff
    cutoff=$(date -d "-${DAILY_KEEP} days" +%Y-%m-%d)
    find "$BACKUP_DIR" -name 'wheel_state_*.sql.gz' | while read -r f; do
        local base fdate fday
        base=$(basename "$f")
        fdate=${base:12:10}
        fday=${fdate:8:2}
        if [[ "$fdate" < "$cutoff" ]] && [ "$fday" != "01" ]; then
            rm -f "$f"
            log "Pruned (non-1st, >${DAILY_KEEP}d): $base"
        fi
    done

    # Delete 1st-of-month dumps older than MONTHLY_KEEP months
    local mc
    mc=$(date -d "-${MONTHLY_KEEP} months" +%Y-%m-%d)
    find "$BACKUP_DIR" -name 'wheel_state_*.sql.gz' | while read -r f; do
        local base fdate
        base=$(basename "$f")
        fdate=${base:12:10}
        if [[ "$fdate" < "$mc" ]] && [ "${fdate:8:2}" = "01" ] && [ "${fdate:5:2}${fdate:8:2}" != "0101" ]; then
            rm -f "$f"
            log "Pruned (monthly >${MONTHLY_KEEP}mo): $base"
        fi
    done
}

prune_all() {
    log "Running retention cleanup …"
    prune_daily
    prune_weekly
    prune_monthly
    log "Retention cleanup complete."
}

# ── Commands ────────────────────────────────────────────────────────────

cmd_backup() {
    do_dump && prune_all
}

cmd_backup_now() {
    do_dump
    prune_all
}

cmd_restore() {
    local file="$1"
    if [ ! -f "$file" ]; then
        log "ERROR: backup file not found: $file"
        exit 1
    fi
    log "Restoring from $file …"

    # Terminate active connections before dropping
    psql -h "$DB_HOST" -p "$DB_PORT" -U "$DB_USER" -d postgres -c \
        "SELECT pg_terminate_backend(pg_stat_activity.pid)
         FROM pg_stat_activity
         WHERE pg_stat_activity.datname = '$DB_NAME' AND pid <> pg_backend_pid();" >/dev/null 2>&1 || true

    psql -h "$DB_HOST" -p "$DB_PORT" -U "$DB_USER" -d postgres -c "DROP DATABASE IF EXISTS \"$DB_NAME\";" >/dev/null 2>&1
    psql -h "$DB_HOST" -p "$DB_PORT" -U "$DB_USER" -d postgres -c "CREATE DATABASE \"$DB_NAME\" OWNER \"$DB_USER\";" >/dev/null 2>&1

    if [[ "$file" == *.gz ]]; then
        gunzip -c "$file" | $RESTORE -d "$DB_NAME" >/dev/null 2>&1
    else
        $RESTORE -d "$DB_NAME" < "$file" >/dev/null 2>&1
    fi

    log "Restore complete."
}

cmd_loop() {
    log "Backup daemon started — daily dump at 16:30 ET."
    local last_dump_date=""
    while true; do
        local now_min
        now_min=$(TZ=America/New_York date +%H%M)
        if [ "$now_min" = "1630" ]; then
            local today
            today=$(TZ=America/New_York date +%Y-%m-%d)
            if [ "$today" != "$last_dump_date" ]; then
                set +e
                do_dump && last_dump_date="$today"
                prune_all
                set -e
            fi
            sleep 120  # avoid re-triggering in the same minute
        fi
        sleep 30
    done
}

# ── Dispatch ────────────────────────────────────────────────────────────

case "${1:-}" in
    backup-now)    cmd_backup_now ;;
    backup)        cmd_backup ;;
    restore)       cmd_restore "${2:-}" ;;
    loop|"")       cmd_loop ;;
    *)             echo "Usage: $0 {backup|backup-now|restore <file>|loop}" && exit 1 ;;
esac
