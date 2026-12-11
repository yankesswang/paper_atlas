#!/usr/bin/env bash
# 公司端：把 paper_pipeline 整個 dump 成單一 gzip archive，上傳到 Google Drive。
# 需要：mongodump、rclone（已用 `rclone config` 建好名為 $SYNC_REMOTE 的 Google Drive remote）
set -euo pipefail

DB="${PAPER_PIPELINE_DB:-paper_pipeline}"
MONGO_URI="${PAPER_PIPELINE_MONGO_URI:-mongodb://localhost:27017}"
REMOTE="${SYNC_REMOTE:-gdrive:paper_atlas_sync}"
WORK="${SYNC_WORKDIR:-$HOME/.cache/paper_atlas_sync}"
RCLONE="${RCLONE:-$(command -v rclone || echo "$HOME/.local/bin/rclone")}"

PYTHON="${SYNC_PYTHON:-python3}"
MERGE="$(dirname "$(readlink -f "$0")")/sync_merge.py"

mkdir -p "$WORK/incoming"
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
echo "[$(date '+%F %T')] done"
