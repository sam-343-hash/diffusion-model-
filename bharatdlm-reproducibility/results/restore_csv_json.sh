#!/usr/bin/env bash
set -euo pipefail
PACKAGE_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PACKAGE_ROOT"
command -v zstd >/dev/null
while IFS= read -r stored; do
  relative="${stored#results/csv-json/}"
  destination="project/${relative%.zst}"
  mkdir -p "$(dirname "$destination")"
  temporary="${destination}.restore.tmp"
  zstd -q -d -c "$stored" > "$temporary"
  if [ -e "$destination" ]; then
    if ! cmp -s "$temporary" "$destination"; then
      rm -f "$temporary"
      printf 'Refusing to replace different existing file: %s\n' "$destination" >&2
      exit 1
    fi
    rm -f "$temporary"
  else
    mv "$temporary" "$destination"
  fi
done < <(find results/csv-json/outputs -type f -name '*.csv.zst' | sort)
while IFS= read -r stored; do
  relative="${stored#results/csv-json/}"
  destination="project/${relative}"
  mkdir -p "$(dirname "$destination")"
  if [ -e "$destination" ]; then
    if ! cmp -s "$stored" "$destination"; then
      printf 'Refusing to replace different existing file: %s\n' "$destination" >&2
      exit 1
    fi
  else
    cp "$stored" "$destination"
  fi
done < <(find results/csv-json/outputs -type f -name '*.json' | sort)
parts=(results/csv-json/outputs/v3_mask_robustness/results/all_test_position_results.csv.zst.part-*)
joined="$(mktemp)"
restored="$(mktemp)"
cat "${parts[@]}" > "$joined"
zstd -q -d -c "$joined" > "$restored"
rm -f "$joined"
destination="project/outputs/v3_mask_robustness/results/all_test_position_results.csv"
mkdir -p "$(dirname "$destination")"
if [ "$(wc -c < "$restored" | tr -d ' ')" != 3512156559 ]; then
  rm -f "$restored"
  printf 'Restored aggregate CSV has an unexpected byte count\n' >&2
  exit 1
fi
if [ -e "$destination" ]; then
  if ! cmp -s "$restored" "$destination"; then
    rm -f "$restored"
    printf 'Refusing to replace different existing file: %s\n' "$destination" >&2
    exit 1
  fi
  rm -f "$restored"
else
  mv "$restored" "$destination"
fi
printf 'Restored v2/v3 CSV and JSON outputs under project/outputs.\n'
