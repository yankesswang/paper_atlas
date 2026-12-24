#!/usr/bin/env bash
# 家裡端（雙向）：
#   1. 比對 base 快照與本機 DB，把家裡的修改打包成 changeset 上傳到 Drive 的 changes/
#   2. 抓公司最新的 archive，有更新就覆蓋本機 DB 與 base 快照
#   3. 把這次的 changeset 重新套回本機，避免公司還沒合併前家裡的修改暫時消失
# 公司端下次執行 sync_export.sh 時會合併 changes/ 裡的檔案（衝突：較新的優先）。
set -euo pipefail

DB="${PAPER_PIPELINE_DB:-paper_pipeline}"
BASE_DB="${DB}__sync_base"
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
RCLONE_NOTES_OPTS=(--fast-list --transfers 8 --checkers 16 --exclude '.fig_fix_backup/**' --exclude '.DS_Store')

mkdir -p "$WORK"
archive="$WORK/$DB.archive.gz"
stamp="$WORK/restored.md5"
log() { echo "[$(date '+%F %T')] $*"; }

# 1. 上傳家裡的修改（第一次執行還沒有 base，跳過）
changes=""
if [[ -f "$stamp" ]]; then
  changes="$WORK/home-$(date +%Y%m%dT%H%M%S)-$HOSTNAME.bson.gz"
  n="$("$PYTHON" "$MERGE" --uri "$MONGO_URI" diff --base-db "$BASE_DB" --live-db "$DB" --out "$changes")"
  if [[ "$n" -gt 0 ]]; then
    log "上傳 $n 筆家裡的修改"
    "$RCLONE" copyto "$changes" "$REMOTE/changes/$(basename "$changes")"
  else
    rm -f "$changes"; changes=""
  fi
fi

# 2. 抓公司最新版本
"$RCLONE" copyto "$REMOTE/$DB.archive.gz" "$archive"
"$RCLONE" copyto "$REMOTE/exported_at.txt" "$WORK/exported_at.txt" 2>/dev/null || true
exported="$(cat "$WORK/exported_at.txt" 2>/dev/null || echo '?')"
sum="$(md5sum "$archive" | cut -d' ' -f1)"

if [[ "${1:-}" != "--force" && -f "$stamp" && "$(cat "$stamp")" == "$sum" ]]; then
  log "公司端無新版本（匯出時間：${exported}）"
else
  log "還原公司版本（匯出時間：${exported}）"
  # jobs / runner_locks 是各機器自己的狀態，保留本機版本
  mongorestore --uri="$MONGO_URI" --gzip --archive="$archive" --nsInclude="$DB.*" \
    --nsExclude="$DB.jobs" --nsExclude="$DB.runner_locks" --drop --quiet
  mongorestore --uri="$MONGO_URI" --gzip --archive="$archive" --nsInclude="$DB.*" \
    --nsExclude="$DB.jobs" --nsExclude="$DB.runner_locks" \
    --nsFrom="$DB.*" --nsTo="$BASE_DB.*" --drop --quiet
  echo "$sum" > "$stamp"
  # 3. 公司可能還沒合併這次的修改 → 先套回本機
  if [[ -n "$changes" ]]; then
    log "重新套用本次修改：$("$PYTHON" "$MERGE" --uri "$MONGO_URI" apply --db "$DB" "$changes")"
  fi
fi
rm -f "${changes:-/nonexistent}"

# 4. 下載筆記與圖片（增量跳過已存在且未變更的檔案）
mkdir -p "$NOTES_DIR" "$VAULT_NOTES_DIR"
NOTES_REAL="$(readlink -f "$NOTES_DIR")"
log "同步專案 notes 與圖片 -> $NOTES_REAL"
"$RCLONE" copy "$REMOTE/transfer" "$NOTES_REAL" "${RCLONE_NOTES_OPTS[@]}" || { log "WARN: notes 下載有錯誤，繼續"; notes_failed=1; }
log "同步 Obsidian 論文筆記與圖片 -> $VAULT_NOTES_DIR"
"$RCLONE" copy "$REMOTE/vault_notes" "$VAULT_NOTES_DIR" "${RCLONE_NOTES_OPTS[@]}" || { log "WARN: vault notes 下載有錯誤"; notes_failed=1; }

echo "AI Digest import ($REMOTE/digest)"
RCLONE="$RCLONE" SYNC_REMOTE="$REMOTE" "$PYTHON" "$SCRIPT_DIR/sync_digest.py" import || notes_failed=1

log "done"
exit "${notes_failed:-0}"
