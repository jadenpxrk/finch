#!/bin/bash
set -u
export PATH=/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin
export COPYFILE_DISABLE=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET="${TARGET:-$ROOT/target}"
REMOTE="${REMOTE:-${FINCH_ARCHIVE_REMOTE:-}}"
[ -n "$REMOTE" ] || { echo "archive-bench-runs: set REMOTE or FINCH_ARCHIVE_REMOTE" >&2; exit 2; }
AGE_DAYS="${AGE_DAYS:-7}"
ROOTS="${ROOTS:-bench-runs exp}"
STATE="${STATE:-${XDG_CACHE_HOME:-$HOME/.cache}/finch-bench-archive}"
LOCK=$STATE/lock

mkdir -p "$STATE"
mkdir "$LOCK" 2>/dev/null || { echo "$(date '+%F %T') another run holds $LOCK"; exit 0; }
trap 'rm -rf "$LOCK"' EXIT

log() { echo "$(date '+%F %T') $*"; }

archive_one() {
  local root=$1 name=$2 parent=$TARGET/$1 rdir=$REMOTE/$1
  local path=$parent/$name work=$STATE/work
  [ -e "$path" ] || return 0
  if [ -n "$(find "$path" -mtime -"$AGE_DAYS" -print -quit 2>/dev/null)" ]; then return 0; fi
  if lsof -Fn 2>/dev/null | awk -v p="n$path" '$0==p || index($0, p"/")==1{f=1} END{exit !f}'; then log "SKIP open $root/$name"; return 0; fi

  local rname=$name.tar
  if rclone lsf --tpslimit 2 "$rdir/$rname" 2>/dev/null | grep -q .; then rname=$name.$(date +%Y%m%d%H%M%S).tar; fi

  rm -rf "$work"; mkdir -p "$work"; mkfifo "$work/f1" "$work/f2"
  md5 -q < "$work/f1" > "$work/md5" &
  tar -tf - < "$work/f2" 2>/dev/null | wc -l | tr -d ' ' > "$work/tcount" &
  tar -cf - -C "$parent" "$name" 2>"$work/tar.err" | tee "$work/f1" "$work/f2" \
    | rclone rcat --tpslimit 2 --drive-chunk-size 64M "$rdir/$rname" 2>"$work/rclone.err"
  local st=("${PIPESTATUS[@]}")
  wait

  local fcount rmd5 lmd5 i
  fcount=$(find "$path" | wc -l | tr -d ' ')
  for i in 1 2 3 4 5; do
    rmd5=$(rclone md5sum --tpslimit 2 "$rdir/$rname" 2>/dev/null | awk '{print $1}')
    [ -n "$rmd5" ] && break; sleep 30
  done
  lmd5=$(cat "$work/md5")
  if [ "${st[0]}" = 0 ] && [ "${st[2]}" = 0 ] && [ -n "$lmd5" ] && [ "$lmd5" = "$rmd5" ] \
     && [ "$(cat "$work/tcount")" = "$fcount" ]; then
    rm -rf "$path"
    log "MOVED $root/$name -> $rdir/$rname md5=$lmd5 entries=$fcount"
  else
    log "FAIL $root/$name tar=${st[0]} rclone=${st[2]} entries=$(cat "$work/tcount")/$fcount md5=$lmd5/$rmd5 $(tail -c 200 "$work/rclone.err" | tr '\n' ' ')"
  fi
}

log "start age=${AGE_DAYS}d target=$TARGET"
for root in $ROOTS; do
  [ -d "$TARGET/$root" ] || continue
  if [ $# -gt 0 ]; then names=("$@"); else
    names=(); while IFS= read -r n; do names+=("$n"); done < <(ls -A "$TARGET/$root" | grep -vx '.DS_Store')
  fi
  [ ${#names[@]} -gt 0 ] || continue
  for n in "${names[@]}"; do archive_one "$root" "$n"; done
done
log "done; free: $(df -h / | awk 'NR==2{print $4}')"
