#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 2 ]]; then echo "usage: $0 SPLIT_OFF_DIR SPLIT_ON_DIR" >&2; exit 2; fi
left=$1 right=$2
shopt -s nullglob
files=("$left"/rank*/layer*_*.bin)
if ((${#files[@]} == 0)); then echo "no diagnostic files under $left" >&2; exit 2; fi
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
first=''
for f in "${files[@]}"; do
  rel=${f#"$left"/}; g=$right/$rel; name=${rel##*/}
  if [[ ! -f $g ]]; then printf 'MISSING split-on %s\n' "$rel"; [[ -z $first ]] && first=$rel; continue; fi
  if [[ $name == *_i8.bin || $name == *_u16.bin ]]; then
    if cmp -s "$f" "$g"; then printf 'MATCH %s (bytes)\n' "$rel"; else printf 'DIFF %s (quantized bytes)\n' "$rel"; [[ -z $first ]] && first=$rel; fi
  elif [[ $name == *_f32.bin ]]; then
    od -An -v -t f4 "$f" > "$tmp/a"; od -An -v -t f4 "$g" > "$tmp/b"
    read -r na nb max rms < <(paste "$tmp/a" "$tmp/b" | awk '{for(i=1;i<=NF/2;i++){x=$(i);y=$(i+NF/2);d=x-y;if(d<0)d=-d;if(d>m)m=d;s+=d*d;n++}} END{printf "%d %d %.9g %.9g\n",n,n,m,sqrt(s/n)}')
    if [[ $na != "$nb" || $na == 0 ]]; then printf 'DIFF %s (empty or unequal float vectors)\n' "$rel"; [[ -z $first ]] && first=$rel; continue; fi
    printf 'FLOAT %s max_abs=%s rms=%s\n' "$rel" "$max" "$rms"
    if awk -v m="$max" 'BEGIN{exit !(m>1e-4)}'; then [[ -z $first ]] && first=$rel; fi
  else
    if cmp -s "$f" "$g"; then printf 'MATCH %s\n' "$rel"; else printf 'DIFF %s\n' "$rel"; [[ -z $first ]] && first=$rel; fi
  fi
done
if [[ -n $first ]]; then echo "FIRST_DIVERGENCE=$first"; else echo 'No divergence above 1e-4; quantized byte files matched.'; fi
