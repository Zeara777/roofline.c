#!/usr/bin/env bash
# Dependency advisory audit across the repos on this machine.
#
# The March 2026 incident came from a package registry one over from these: a
# trojanized VS Code extension. Nothing here would have caught that one — it was
# malice, not a published CVE — so this is not a defence against a repeat. It
# covers the adjacent, duller exposure that is free to watch: dependencies with
# advisories already written about them.
#
#   dep-audit.sh run   [repo...]   do the audit (network); record the result
#   dep-audit.sh check [repo...]   read the record only; quiet unless owed
#   dep-audit.sh status            one line per repo, last result and age
#   dep-audit.sh ack   [repo...]   accept the current findings as known
#
# `check` is the cadence half. It asks whether the audit is STALE, FAILED, or
# last came back dirty — never whether packages changed. That keeps it offline,
# instant, and silent on the ordinary day. A check that talks every time is a
# check that gets muted.
#
# `ack` exists for the same reason the daily security check has --accept. These
# repos carry 11 standing transitive advisories in the Expo build toolchain that
# will clear on an upstream bump and not before. A guard that reports them at
# every session start becomes wallpaper, and the finding that actually matters
# arrives in the same grey block everyone has stopped reading. Acknowledging
# records the exact counts; if they CHANGE, the guard speaks up again.
#
# An audit that could not run is recorded as FAILED, never as clean. Reporting
# "0 vulnerabilities" for a scan that never happened is the one output worse
# than no audit at all, because it is indistinguishable from good news.
#
# Python severity: OSV's batch answer carries advisory ids and NO severity, so
# each unique id is fetched once (/v1/vulns/<id>) and rated by this rule:
#   1. database_specific.severity label: CRITICAL -> critical, HIGH -> high,
#      MODERATE / MEDIUM / LOW -> below high.
#   2. else a CVSS v3.x vector in `severity`, base score computed here (>= 9.0
#      critical, >= 7.0 high); a bare numeric score is used as given.
#   3. else UNKNOWN. A CVSS v4-only vector counts here: v4 scoring needs a lookup
#      table this script does not carry. Unknown is its own count, never "none".
# Ratings are cached for $ROOFLINE_OSV_CACHE_DAYS (7) in $STATE/osv-cache/. If
# any id cannot be fetched the whole audit is FAILED, not partly clean.
# $ROOFLINE_OSV_URL overrides the API host (default https://api.osv.dev).
#
# pnpm is looked up on PATH first, then $NVM_DIR/versions/node/*/bin, newest
# version first. None found: FAILED, "could not audit: pnpm not found".
#
# Which repos: $ROOFLINE_GUARD_REPOS (colon-separated), else the untracked
# scripts/guarded-repos.local.txt, else this checkout alone. The last case is
# never quiet: `check` reports the missing list as owed, the others say it on
# stderr. See guarded-repos.example.txt.
#
# Exit: run   -> 0 all audits ran, 2 one or more could not run.
#       check -> 0 nothing owed, 1 owed (a missing list is owed).
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STATE="${XDG_CACHE_HOME:-$HOME/.cache}/roofline-guards"
STALE_DAYS=${ROOFLINE_AUDIT_STALE_DAYS:-30}     # B5 cadence: monthly
OSV="${ROOFLINE_OSV_URL:-https://api.osv.dev}"
OSV_CACHE_DAYS=${ROOFLINE_OSV_CACHE_DAYS:-7}
mkdir -p "$STATE/osv-cache"

red() { printf '\033[31m%s\033[0m\n' "$*"; }
ylw() { printf '\033[33m%s\033[0m\n' "$*"; }
dim() { printf '\033[2m%s\033[0m\n' "$*"; }

# Which repos. Explicit list beats a filesystem sweep: a guard that discovers
# its own scope silently changes what it covers when a directory appears, and
# the day it stops covering something is the day nobody notices.
#
# The list is per machine and untracked (guarded-repos.example.txt says how to
# make it): absolute paths on one machine are not part of a public tree. A
# missing list must never read as "nothing to guard", so without one this
# checkout alone is covered and the caller is told; see no_list below.
LIST="$HERE/guarded-repos.local.txt"
LIST_FIX="cp scripts/guarded-repos.example.txt scripts/guarded-repos.local.txt, then list the repos in it"
list_missing() { [ -z "${ROOFLINE_GUARD_REPOS:-}" ] && [ ! -f "$LIST" ]; }

default_repos() {
  if [ -n "${ROOFLINE_GUARD_REPOS:-}" ]; then
    printf '%s\n' "$ROOFLINE_GUARD_REPOS" | tr ':' '\n'
  elif [ -f "$LIST" ]; then
    grep -vE '^[[:space:]]*(#|$)' "$LIST"
  else
    git -C "$HERE" rev-parse --show-toplevel 2>/dev/null
  fi
}

key_for() { printf '%s' "$1" | sed 's#/#_#g; s#^_##'; }

# --- node -------------------------------------------------------------------
# One lockfile format per tool, and they are not interchangeable: `npm audit`
# returns nothing at all in a pnpm repo, which is how another repository on this
# machine first came back "clean" while carrying two high advisories.
# pnpm lives only on one nvm toolchain here, so the shell default may not have
# it. Order: PATH, then nvm's versions folder newest first. Nothing is installed
# and no shell file is touched; the result is a path or a non-zero return.
find_pnpm() {
  local p d
  p=$(command -v pnpm 2>/dev/null) && { printf '%s\n' "$p"; return 0; }
  while IFS= read -r d; do
    [ -x "$d/bin/pnpm" ] && { printf '%s\n' "$d/bin/pnpm"; return 0; }
  done < <(printf '%s\n' "${NVM_DIR:-$HOME/.nvm}"/versions/node/*/ | sed 's#/$##' \
             | awk -F/ '{print $NF"\t"$0}' | sort -t "$(printf '\t')" -k1,1Vr | cut -f2)
  return 1
}

node_audit() { # repo -> json on stdout, or nothing
  local repo="$1" pn
  if   [ -f "$repo/pnpm-lock.yaml" ] && pn=$(find_pnpm); then
    # its own node first on PATH: pnpm's shebang is `env node`
    (cd "$repo" && PATH="$(dirname "$pn"):$PATH" "$pn" audit --json 2>/dev/null)
  elif [ -f "$repo/yarn.lock" ] && command -v yarn >/dev/null 2>&1; then
    (cd "$repo" && yarn npm audit --json 2>/dev/null)
  elif [ -f "$repo/package-lock.json" ]; then
    (cd "$repo" && npm audit --json 2>/dev/null)
  else
    (cd "$repo" && npm audit --json 2>/dev/null)
  fi
}

node_tool() { # repo -> the tool name, for the record
  local repo="$1"
  if   [ -f "$repo/pnpm-lock.yaml" ]; then echo pnpm
  elif [ -f "$repo/yarn.lock" ];      then echo yarn
  else                                     echo npm; fi
}

# --- python -----------------------------------------------------------------
# OSV's batch endpoint rather than pip-audit: pip-audit builds a throwaway
# virtualenv to resolve `-r`, and ensurepip aborts under uv's standalone
# Python on this machine. It is not needed here anyway — requirements.txt is
# pinned exactly (that was last session's supply-chain work), and an exact
# version is precisely what OSV wants. The pinning pays for itself twice.
pypi_audit() { # repo -> json on stdout, or nothing
  local repo="$1" q
  [ -f "$repo/requirements.txt" ] || return 1
  q=$(jq -n --rawfile r "$repo/requirements.txt" '
        { queries: ($r | split("\n")
            | map(select(test("^[A-Za-z0-9_.-]+==")))
            | map(sub("\\s*#.*$";"") | split("==")
                  | {package:{name:.[0], ecosystem:"PyPI"}, version:.[1]})) }' 2>/dev/null) || return 1
  [ "$(printf '%s' "$q" | jq '.queries|length')" -gt 0 ] || return 1
  curl -sf --max-time 60 -X POST -H 'Content-Type: application/json' \
       -d "$q" "$OSV/v1/querybatch" 2>/dev/null
}

# Rate one advisory document (stdin) -> "<class> <rule>", class one of
# critical | high | other | unknown. See the rule in the header.
osv_rate() {
  jq -r '
    def roundup: (. * 100000 | round) as $i
      | if ($i % 10000) == 0 then $i / 100000 else (($i / 10000 | floor) + 1) / 10 end;
    def v3score:
      (split("/")[1:] | map(split(":") | {(.[0]): .[1]}) | add) as $m
      | ({N:0.85,A:0.62,L:0.55,P:0.2}[$m.AV]) as $av
      | ({L:0.77,H:0.44}[$m.AC]) as $ac
      | ($m.S == "C") as $ch
      | ({N:0.85, L:(if $ch then 0.68 else 0.62 end), H:(if $ch then 0.5 else 0.27 end)}[$m.PR]) as $pr
      | ({N:0.85,R:0.62}[$m.UI]) as $ui
      | {H:0.56,L:0.22,N:0} as $w
      | (1 - ((1-$w[$m.C]) * (1-$w[$m.I]) * (1-$w[$m.A]))) as $iss
      | (if $ch then 7.52*($iss-0.029) - 3.25*pow($iss-0.02;15) else 6.42*$iss end) as $imp
      | (8.22 * $av * $ac * $pr * $ui) as $ex
      | if $imp <= 0 then 0
        else ([(if $ch then 1.08 else 1 end) * ($imp+$ex), 10] | min | roundup) end;
    def cls: if . >= 9 then "critical" elif . >= 7 then "high" else "other" end;
    ((.database_specific.severity // "") | ascii_upcase) as $lab
    | if   $lab == "CRITICAL" then "critical label"
      elif $lab == "HIGH"     then "high label"
      elif ($lab == "MODERATE" or $lab == "MEDIUM" or $lab == "LOW") then "other label"
      else
        ([.severity[]? | select(.type == "CVSS_V3" or .type == "CVSS_V31" or .type == "CVSS_V30")
            | .score | try (if test("^CVSS:3") then v3score
                            elif test("^[0-9.]+$") then tonumber else empty end) catch empty]
         | first) as $sc
        | if $sc != null then "\($sc | cls) cvss3" else "unknown none" end
      end' 2>/dev/null
}

# One advisory's rating, from the cache or the API. Returns 1 when it could not
# be got (offline, server error): the caller must then say FAILED. A 404 means
# OSV does not know the id; that is rated unknown, and not cached.
osv_class() { # id -> "<class> <rule>"
  local id="$1" c="$STATE/osv-cache/$1" tmp code r
  if [ -f "$c" ] && [ "$(age_days "$c")" -lt "$OSV_CACHE_DAYS" ]; then
    cat "$c"; return 0
  fi
  tmp=$(mktemp "$STATE/osv-cache/.tmp.XXXXXX") || return 1
  code=$(curl -s --max-time 30 -o "$tmp" -w '%{http_code}' "$OSV/v1/vulns/$id" 2>/dev/null)
  case "$code" in
    200) r=$(osv_rate < "$tmp"); rm -f "$tmp"
         [ -n "$r" ] || return 1
         printf '%s\n' "$r" > "$c"; printf '%s\n' "$r"; return 0 ;;
    404) rm -f "$tmp"; echo "unknown not-found"; return 0 ;;
    *)   rm -f "$tmp"; return 1 ;;
  esac
}

# Rate every id; echoes "crit high other unknown <unknown ids json>" or fails.
rate_ids() { # ids-json
  local id r cls n_c=0 n_h=0 n_o=0 n_u=0 unl=()
  while IFS= read -r id; do
    [ -n "$id" ] || continue
    r=$(osv_class "$id") || return 1
    cls=${r%% *}
    case "$cls" in
      critical) n_c=$((n_c+1)) ;;
      high)     n_h=$((n_h+1)) ;;
      other)    n_o=$((n_o+1)) ;;
      *)        n_u=$((n_u+1)); unl+=("$id") ;;
    esac
  done < <(printf '%s' "$1" | jq -r '.[]')
  printf '%s %s %s %s %s\n' "$n_c" "$n_h" "$n_o" "$n_u" \
    "$( [ ${#unl[@]} -gt 0 ] && printf '%s\n' "${unl[@]}" | jq -R . | jq -sc . || echo '[]')"
}

audit_one() { # repo -> writes state json; echoes "status crit high total"
  local repo="$1" key eco="none" tool="" status="none" crit=0 high=0 total=0
  local sev_known=true note="" ids="[]" unk=0 unk_ids="[]"
  key="$(key_for "$repo")"

  if [ -f "$repo/package.json" ]; then
    eco="node"; tool="$(node_tool "$repo")"
    local j
    if [ -f "$repo/pnpm-lock.yaml" ] && ! find_pnpm >/dev/null; then
      j=""   # never fall through to `npm audit`: it reads nothing in a pnpm repo
      note="could not audit: pnpm not found (PATH, then ${NVM_DIR:-$HOME/.nvm}/versions/node/*/bin)"
    else
      j=$(node_audit "$repo")
    fi
    if printf '%s' "$j" | jq -e '.metadata.vulnerabilities' >/dev/null 2>&1; then
      status=ok
      crit=$(printf '%s' "$j" | jq -r '.metadata.vulnerabilities.critical // 0')
      high=$(printf '%s' "$j" | jq -r '.metadata.vulnerabilities.high // 0')
      total=$(printf '%s' "$j" | jq -r '[.metadata.vulnerabilities[]] | add // 0')
    else
      status=failed
      [ -n "$note" ] || note="$tool audit returned no parsable report (offline, or no lockfile)"
    fi

  elif [ -f "$repo/requirements.txt" ]; then
    eco="pypi"; tool="osv"
    local j; j=$(pypi_audit "$repo")
    if printf '%s' "$j" | jq -e '.results' >/dev/null 2>&1; then
      ids=$(printf '%s' "$j" | jq -c '[.results[].vulns // [] | .[].id] | unique')
      total=$(printf '%s' "$ids" | jq 'length')
      local rated
      if rated=$(rate_ids "$ids"); then
        status=ok
        read -r crit high _other unk _rest <<<"$rated"
        unk_ids=$(printf '%s' "$rated" | cut -d' ' -f5-)
        [ "$unk" -eq 0 ] || sev_known=false
        [ "$unk" -eq 0 ] || note="$unk of $total advisories could not be rated (no label, no CVSS v3): read them"
      else
        status=failed; ids="[]"; total=0
        note="could not check: OSV advisory lookup failed (offline?); no severity, so no verdict"
      fi
    else
      status=failed
      note="OSV query failed (offline?) or requirements.txt has no exact pins"
    fi

  else
    status=none; note="no package.json or requirements.txt"
  fi

  # An acknowledgement has to survive the next audit, or acknowledging anything
  # is pointless. It is carried forward verbatim; `check` compares it against
  # the FRESH counts, so a re-run that finds something new un-acknowledges
  # itself without anyone having to remember to clear it.
  local prev_ack="" prev_at=""
  if [ -f "$STATE/$key.json" ]; then
    prev_ack=$(jq -r '.acked // ""'    "$STATE/$key.json" 2>/dev/null)
    prev_at=$( jq -r '.acked_at // ""' "$STATE/$key.json" 2>/dev/null)
  fi

  jq -n --arg r "$repo" --arg e "$eco" --arg tl "$tool" --arg st "$status" \
        --arg n "$note" --argjson c "$crit" --argjson h "$high" --argjson t "$total" \
        --argjson sk "$sev_known" --argjson ids "$ids" \
        --argjson u "$unk" --argjson uids "$unk_ids" \
        --arg ack "$prev_ack" --arg ackat "$prev_at" \
        --arg ts "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
    '{repo:$r, ecosystem:$e, tool:$tl, status:$st, critical:$c, high:$h,
      total:$t, unknown:$u, unknown_ids:$uids, severity_known:$sk,
      severity_rule:"label, else CVSS v3 score, else unknown",
      ids:$ids, note:$n, ran:$ts,
      acked:$ack, acked_at:$ackat}' \
    > "$STATE/$key.json.new" && mv "$STATE/$key.json.new" "$STATE/$key.json"
  echo "$status $crit $high $total $unk"
}

# A finding signature (unknown joins only when non-zero, so older acks hold), so an acknowledgement covers exactly what was seen and
# nothing more. Any change in the numbers invalidates it.
sig_of() { jq -r '"\(.critical):\(.high):\(.total)" + (if (.unknown // 0) > 0 then ":\(.unknown)" else "" end)' "$1" 2>/dev/null || echo "?"; }

cmd_ack() {
  local repo key f sig n=0
  for repo in "$@"; do
    key="$(key_for "$repo")"; f="$STATE/$key.json"
    [ -f "$f" ] || { ylw "  $repo: never audited — nothing to acknowledge"; continue; }
    sig="$(sig_of "$f")"
    jq --arg s "$sig" --arg ts "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
       '.acked = $s | .acked_at = $ts' "$f" > "$f.tmp" && mv "$f.tmp" "$f"
    dim "  $repo: acknowledged at $sig (crit:high:total[:unknown])"
    n=$((n+1))
  done
  [ "$n" -gt 0 ] && dim "  A change in those numbers un-acknowledges it automatically."
  return 0
}

age_days() {
  local f="$1"; [ -f "$f" ] || { echo 99999; return; }
  local now mt; now=$(date +%s)
  mt=$(stat -f %m "$f" 2>/dev/null || stat -c %Y "$f" 2>/dev/null || echo 0)
  echo $(( (now - mt) / 86400 ))
}

cmd_run() {
  local broke=0 repo st c h t u f
  for repo in "$@"; do
    [ -d "$repo" ] || { ylw "audit: $repo does not exist — skipped"; continue; }
    printf '\033[2m>>\033[0m %s\n' "$repo"
    read -r st c h t u < <(audit_one "$repo")
    f="$STATE/$(key_for "$repo").json"
    local note tool; note=$(jq -r '.note' "$f"); tool=$(jq -r '.tool' "$f")
    case "$st" in
      ok)
        if [ "$c" -gt 0 ] || [ "$h" -gt 0 ]; then
          red "   $c critical, $h high, $u unknown, $t total   ($tool)"
        elif [ "$u" -gt 0 ]; then
          red "   $u of $t advisories UNRATED, none rated high or critical   ($tool)"
        elif [ "$t" -gt 0 ]; then
          ylw "   $t advisories, none high or critical   ($tool)"
        else
          dim "   no advisories   ($tool)"
        fi
        [ -n "$note" ] && dim "   $note" ;;
      failed)
        red "   AUDIT DID NOT RUN — $note"; broke=1 ;;
      none)
        dim "   $note — nothing to audit" ;;
    esac
  done
  return $broke
}

cmd_check() {
  local repo key f age c h t u st sk
  local msgs; msgs=()
  for repo in "$@"; do
    [ -d "$repo" ] || continue
    key="$(key_for "$repo")"; f="$STATE/$key.json"
    if [ ! -f "$f" ]; then msgs+=("$repo: never audited"); continue; fi
    age=$(age_days "$f")
    st=$(jq -r '.status' "$f")
    case "$st" in
      failed) msgs+=("$repo: last audit FAILED to run — $(jq -r '.note' "$f")"); continue ;;
      none)   continue ;;
    esac
    if [ "$age" -ge "$STALE_DAYS" ]; then
      msgs+=("$repo: last audited ${age}d ago (cadence is ${STALE_DAYS}d)"); continue
    fi
    c=$(jq -r '.critical' "$f"); h=$(jq -r '.high' "$f")
    t=$(jq -r '.total' "$f");    sk=$(jq -r '.severity_known' "$f")
    # Acknowledged and unchanged since: stay quiet. Changed: fall through.
    [ "$(jq -r '.acked // ""' "$f")" = "$(sig_of "$f")" ] && continue
    u=$(jq -r '.unknown // 0' "$f")
    if [ "$c" -gt 0 ] || [ "$h" -gt 0 ]; then
      msgs+=("$repo: $c critical / $h high / $u unrated open (audited ${age}d ago) — accept with: scripts/dep-audit.sh ack $repo")
    elif [ "$sk" = false ] && [ "$u" -gt 0 ]; then
      msgs+=("$repo: $u of $t advisories unrated (audited ${age}d ago) — accept with: scripts/dep-audit.sh ack $repo")
    elif [ "$sk" = false ] && [ "$t" -gt 0 ]; then
      msgs+=("$repo: $t advisories, severity unrated (audited ${age}d ago) — accept with: scripts/dep-audit.sh ack $repo")
    fi
  done
  [ ${#msgs[@]} -eq 0 ] && [ "$no_list" = 0 ] && return 0
  if [ "$no_list" = 1 ]; then
    ylw "guarded-repos list missing:"
    printf '  scripts/guarded-repos.local.txt does not exist: only this checkout is covered\n'
    printf '  fix: %s\n' "$LIST_FIX"
  fi
  if [ ${#msgs[@]} -gt 0 ]; then
    ylw "dependency audit owed:"
    printf '  %s\n' "${msgs[@]}"
    printf '  run: make audit\n'
  fi
  return 1
}

cmd_status() {
  local repo key f
  for repo in "$@"; do
    key="$(key_for "$repo")"; f="$STATE/$key.json"
    if [ -f "$f" ]; then
      jq -r '"\(.repo)\t\(.tool // "-")\t\(.status)\tcrit=\(.critical) high=\(.high) unknown=\(.unknown // 0) total=\(.total)\t\(.ran)"' "$f"
    else
      printf '%s\t-\tnever\t-\t-\n' "$repo"
    fi
  done | column -t -s $'\t'
}

sub="${1:-check}"; shift || true
# bash 3.2 (what macOS ships) has neither mapfile nor readarray.
repos=(); no_list=0
if [ $# -eq 0 ]; then
  list_missing && no_list=1
  while IFS= read -r _r; do [ -n "$_r" ] && repos+=("$_r"); done < <(default_repos)
else
  repos=("$@")
fi
[ ${#repos[@]} -eq 0 ] && { echo "dep-audit: no repos configured (scripts/guarded-repos.local.txt names none)" >&2; exit 2; }
# `check` folds the missing list into what it reports as owed; the rest say it
# here, on stderr, so that a narrower scope is never a silent one.
if [ "$no_list" = 1 ] && [ "$sub" != check ]; then
  ylw "dep-audit: scripts/guarded-repos.local.txt is missing: covering this checkout only" >&2
  dim "  fix: $LIST_FIX" >&2
fi

case "$sub" in
  run)    cmd_run    "${repos[@]}"; exit $(( $? ? 2 : 0 )) ;;
  check)  cmd_check  "${repos[@]}" ;;
  status) cmd_status "${repos[@]}" ;;
  ack)    cmd_ack    "${repos[@]}" ;;
  *) echo "usage: dep-audit.sh {run|check|status|ack} [repo...]" >&2; exit 2 ;;
esac
