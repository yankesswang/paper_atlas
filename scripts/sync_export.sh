#!/usr/bin/env bash
# 公司端：把 paper_pipeline 整個 dump 成單一 gzip archive，並同步筆記與圖片到 Google Drive。
# 需要：mongodump、rclone（已用 `rclone config` 建好名為 $SYNC_REMOTE 的 Google Drive remote）
set -euo pipefail

DB="${PAPER_PIPELINE_DB:-paper_pipeline}"
MONGO_URI="${PAPER_PIPELINE_MONGO_URI:-mongodb://localhost:27017}"
REMOTE="${SYNC_REMOTE:-gdrive:paper_atlas_sync}"
WORK="${SYNC_WORKDIR:-$HOME/.cache/paper_atlas_sync}"
RCLONE="${RCLONE:-$(command -v rclone || echo "$HOME/.local/bin/rclone")}"

PYTHON="${SYNC_PYTHON:-python3}"
SCRIPT_DIR="$(dirname "$(readlink -f "$0")")"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
MERGE="$SCRIPT_DIR/sync_merge.py"

NOTES_DIR="${PAPER_NOTES_DIR:-$REPO_ROOT/notes}"
VAULT_NOTES_DIR="${PAPER_VAULT_NOTES_DIR:-$HOME/Documents/arthurwang_DB/AI Knowledge/論文筆記}"
notes_failed=0
RCLONE_NOTES_OPTS=(--fast-list --transfers 8 --checkers 16 --exclude '.fig_fix_backup/**' --exclude '.DS_Store')

mkdir -p "$WORK/incoming"
# 避免手動執行與每小時排程重疊（尤其首次同步大量圖檔時）
exec 9>"$WORK/sync_export.lock"
if ! flock -n 9; then
  echo "[$(date '+%F %T')] sync_export already running, skip"
  exit 0
fi

tmp="$WORK/$DB.archive.gz.tmp"
out="$WORK/$DB.archive.gz"

# 先合併家裡上傳的修改（衝突：較新的優先；無時間戳時保留公司版本）
"$RCLONE" copy "$REMOTE/changes" "$WORK/incoming" --max-depth 1 --include '*.bson.gz' 2>/dev/null || true
for f in $(ls "$WORK/incoming"/*.bson.gz 2>/dev/null | sort); do
  name="$(basename "$f")"
  echo "[$(date '+%F %T')] merge $name: $("$PYTHON" "$MERGE" --uri "$MONGO_URI" apply --db "$DB" "$f")"
  "$RCLONE" moveto "$REMOTE/changes/$name" "$REMOTE/changes/applied/$name"
  rm -f "$f"
done

echo "[$(date '+%F %T')] dump $DB ..."
mongodump --uri="$MONGO_URI" --db="$DB" --gzip --archive="$tmp" --quiet
mv -f "$tmp" "$out"
date '+%F %T %z' > "$WORK/exported_at.txt"

echo "[$(date '+%F %T')] upload $(du -h "$out" | cut -f1) -> $REMOTE"
"$RCLONE" copyto "$out" "$REMOTE/$DB.archive.gz"
"$RCLONE" copyto "$WORK/exported_at.txt" "$REMOTE/exported_at.txt"

# 同步專案 notes/（含 figs/ 圖片）到 $REMOTE/transfer
if [[ -e "$NOTES_DIR" ]]; then
  NOTES_REAL="$(readlink -f "$NOTES_DIR")"
  echo "[$(date '+%F %T')] sync notes ($NOTES_REAL) -> $REMOTE/transfer"
  "$RCLONE" copy "$NOTES_REAL" "$REMOTE/transfer" "${RCLONE_NOTES_OPTS[@]}" || { echo "[$(date '+%F %T')] WARN: notes 同步有錯誤，繼續"; notes_failed=1; }
fi

# 同步 Obsidian Vault 論文筆記（含 figs/ 圖片）到 $REMOTE/vault_notes
if [[ -d "$VAULT_NOTES_DIR" ]]; then
  echo "[$(date '+%F %T')] sync vault notes ($VAULT_NOTES_DIR) -> $REMOTE/vault_notes"
  "$RCLONE" copy "$VAULT_NOTES_DIR" "$REMOTE/vault_notes" "${RCLONE_NOTES_OPTS[@]}" || { echo "[$(date '+%F %T')] WARN: vault notes 同步有錯誤"; notes_failed=1; }
fi

echo "AI Digest export ($REMOTE/digest)"
RCLONE="$RCLONE" SYNC_REMOTE="$REMOTE" "$PYTHON" "$SCRIPT_DIR/sync_digest.py" export || notes_failed=1

echo "[$(date '+%F %T')] done"
exit "${notes_failed:-0}"
