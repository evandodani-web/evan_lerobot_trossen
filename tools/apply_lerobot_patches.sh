#!/usr/bin/env bash
#
# Re-apply local patches to the installed `lerobot` package.
#
# WHY THIS EXISTS
#   `lerobot` is installed into `.venv` from git main (see pyproject.toml
#   [tool.uv.sources]). Several fixes/features live *inside* that installed
#   package, so any `uv sync` / reinstall / upgrade wipes them. This script
#   re-applies the patches in `patches/lerobot/*.patch` to the freshly
#   installed package. It is idempotent: already-applied patches are skipped.
#
# USAGE
#   ./tools/apply_lerobot_patches.sh            # apply (idempotent)
#   ./tools/apply_lerobot_patches.sh --check    # report status only, no writes
#   ./tools/apply_lerobot_patches.sh --revert   # undo the patches
#
# RUN THIS AFTER EVERY `uv sync` (or wire it into a post-sync step).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
PATCH_DIR="$REPO_ROOT/patches/lerobot"

MODE="apply"
case "${1:-}" in
  --check)  MODE="check" ;;
  --revert) MODE="revert" ;;
  "")       MODE="apply" ;;
  *) echo "unknown option: $1" >&2; exit 2 ;;
esac

# Locate the installed lerobot package via the project venv.
PY="${VIRTUAL_ENV:-$REPO_ROOT/.venv}/bin/python"
[ -x "$PY" ] || PY="$(command -v python3 || command -v python)"
LEROBOT_DIR="$("$PY" -c 'import lerobot, os; print(os.path.dirname(lerobot.__file__))')"

echo "lerobot package: $LEROBOT_DIR"
echo "patch dir:       $PATCH_DIR"
echo "mode:            $MODE"
echo

shopt -s nullglob
patches=("$PATCH_DIR"/*.patch)
if [ ${#patches[@]} -eq 0 ]; then
  echo "no patches found in $PATCH_DIR"; exit 0
fi

rc=0
for p in "${patches[@]}"; do
  name="$(basename "$p")"

  applied=false
  # If the reverse patch applies cleanly, the forward patch is already applied.
  if patch -p1 -d "$LEROBOT_DIR" -R --dry-run -sf < "$p" >/dev/null 2>&1; then
    applied=true
  fi

  case "$MODE" in
    check)
      if $applied; then echo "  [applied]  $name"; else echo "  [MISSING]  $name"; rc=1; fi
      ;;
    apply)
      if $applied; then
        echo "  [skip: already applied]  $name"
      elif patch -p1 -d "$LEROBOT_DIR" --dry-run -sf < "$p" >/dev/null 2>&1; then
        patch -p1 -d "$LEROBOT_DIR" -sf < "$p"
        echo "  [applied]  $name"
      else
        echo "  [FAILED: does not apply cleanly]  $name" >&2
        rc=1
      fi
      ;;
    revert)
      if $applied; then
        patch -p1 -d "$LEROBOT_DIR" -R -sf < "$p"
        echo "  [reverted]  $name"
      else
        echo "  [skip: not applied]  $name"
      fi
      ;;
  esac
done

echo
if [ "$MODE" = "check" ] && [ $rc -ne 0 ]; then
  echo "Some patches are NOT applied. Run: ./tools/apply_lerobot_patches.sh" >&2
fi
exit $rc
