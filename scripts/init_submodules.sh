#!/usr/bin/env bash
# Initialize / update diffusion-pipe submodules using a failover list of
# GitHub mirror sites.  Git itself has no native "try next URL" fallback for
# fetch, so this wrapper probes / retries mirrors in order.
#
# Usage:
#   bash scripts/init_submodules.sh                 # all submodules
#   bash scripts/init_submodules.sh submodules/ComfyUI
#   bash scripts/init_submodules.sh --probe         # connectivity check only
#   GITHUB_MIRRORS='https://my.proxy/{gh}.git https://github.com/{gh}.git' \
#       bash scripts/init_submodules.sh
set -uo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR" || exit 1

# {gh} is substituted with owner/repo (no .git suffix).
# Add/remove mirrors here or override with GITHUB_MIRRORS (space separated).
DEFAULT_MIRRORS=(
  "https://gh-proxy.org/https://github.com/{gh}.git"
  "https://ghproxy.net/https://github.com/{gh}.git"
  "https://githubfast.com/{gh}.git"
  "https://ghproxy.imciel.com/https://github.com/{gh}.git"
  "https://github.com/{gh}.git"
)
read -r -a MIRRORS <<< "${GITHUB_MIRRORS:-${DEFAULT_MIRRORS[*]}}"
PROBE_TIMEOUT="${PROBE_TIMEOUT:-20}"

log() { printf '[submodule] %s\n' "$*"; }
warn() { printf '[submodule] WARN: %s\n' "$*" >&2; }

if [[ $# -gt 0 && "$1" == "--probe" ]]; then
  shift
  DO_PROBE=1
else
  DO_PROBE=0
fi

# List all gitlink submodules: "<path> <github owner/repo>"
list_submodules() {
  local path key url slug
  while read -r key url; do
    path="${key#submodule.}"
    path="${path%.url}"
    # normalize upstream URL: strip any proxy prefix and github.com/
    slug="${url#https://}"      # host/...
    slug="${slug#*/https://}"   # proxy/https://...
    slug="${slug#*/http://}"
    slug="${slug#github.com/}"
    slug="${slug#*/github.com/}"
    slug="${slug%.git}"
    printf '%s %s\n' "$path" "$slug"
  done < <(git config -f .gitmodules --get-regexp '^submodule\..*\.url$')
}

SUBS=("$@")
if [[ ${#SUBS[@]} -eq 0 ]]; then
  mapfile -t SUBS < <(git config -f .gitmodules --get-regexp '^submodule\..*\.path$' | awk '{print $2}')
fi

probe_url() {
  # Returns 0 if git can talk to the repo; output is discarded.
  timeout "$PROBE_TIMEOUT" git ls-remote "$1" HEAD >/dev/null 2>&1
}

pick_mirror() {
  # picks first mirror that currently answers ls-remote
  local slug="$1" tmpl url
  for tmpl in "${MIRRORS[@]}"; do
    url="${tmpl//\{gh\}/$slug}"
    if probe_url "$url"; then
      printf '%s' "$url"
      return 0
    fi
  done
  return 1
}

if [[ "$DO_PROBE" == "1" ]]; then
  fail=0
  for entry in "${MIRRORS[@]}"; do
    probe_slug="tdrussell/diffusion-pipe"
    url="${entry//\{gh\}/$probe_slug}"
    if probe_url "$url"; then log "OK   $url"; else log "FAIL $url"; fail=$((fail + 1)); fi
  done
  exit "$fail"
fi

any_failed=0
for path in "${SUBS[@]}"; do
  [[ -n "$path" ]] || continue
  # find slug for this path
  slug=""
  while read -r p s; do
    if [[ "$p" == "$path" ]]; then slug="$s"; break; fi
  done < <(list_submodules)
  if [[ -z "$slug" ]]; then
    warn "not in .gitmodules: $path"; any_failed=1; continue
  fi
  sha="$(git ls-tree HEAD -- "$path" | awk '{print $3}')"
  if [[ -z "$sha" ]]; then
    warn "no gitlink in HEAD for: $path"; any_failed=1; continue
  fi

  # Skip when already checked out at the pinned commit.
  if git -C "$path" rev-parse --git-dir >/dev/null 2>&1; then
    cur="$(git -C "$path" rev-parse HEAD 2>/dev/null || true)"
    if [[ "$cur" == "$sha" ]]; then
      # Refresh local URLs only if they still point at direct github.com.
      for tmpl in "${MIRRORS[@]}"; do
        url="${tmpl//\{gh\}/$slug}"
        if probe_url "$url"; then
          local_url="$(git config "submodule.$path.url" 2>/dev/null || true)"
          if [[ "$local_url" == https://github.com/* ]]; then
            git config "submodule.$path.url" "$url"
            if [[ -f ".git/modules/$path/config" ]]; then
              git config -f ".git/modules/$path/config" remote.origin.url "$url"
            fi
            log "url     $path -> $url"
          fi
          break
        fi
      done
      log "ok      $path @ ${sha:0:12}"
      continue
    fi
  fi

  ok=0
  for tmpl in "${MIRRORS[@]}"; do
    url="${tmpl//\{gh\}/$slug}"
    if ! probe_url "$url"; then
      warn "mirror unreachable for $slug: $url"
      continue
    fi
    log "fetch   $path @ ${sha:0:12} <- $url"
    was_init=0
    if git -C "$path" rev-parse --git-dir >/dev/null 2>&1; then was_init=1; fi
    git config "submodule.$path.url" "$url"
    if [[ "$was_init" == "1" && -f ".git/modules/$path/config" ]]; then
      git config -f ".git/modules/$path/config" remote.origin.url "$url"
    fi
    if git submodule update --init --depth 1 -- "$path" >/dev/null 2>&1; then
      cur="$(git -C "$path" rev-parse HEAD 2>/dev/null || true)"
      if [[ "$cur" == "$sha" ]]; then
        ok=1
        log "done    $path @ ${sha:0:12}"
        break
      fi
      warn "checked out ${cur:0:12}, expected ${sha:0:12} ($url)"
    else
      warn "update failed via $url"
    fi
    # Clean partial state from a failed fresh init before trying the next mirror.
    if [[ "$was_init" == "0" ]]; then
      rm -rf ".git/modules/$path" "$path" 2>/dev/null || true
    fi
  done
  if [[ "$ok" != "1" ]]; then
    warn "all mirrors failed for $path ($slug)"
    any_failed=1
  fi
done

exit "$any_failed"
