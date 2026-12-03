#!/bin/bash
# Download Fox (featurecat/go-dataset, GPL-3.0) archives for selected ranks, join split volumes, extract.
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/external/fox"
mkdir -p "$OUT"
for r in "$@"; do
  mkdir -p "$OUT/$r"; cd "$OUT/$r"
  curl -s https://api.github.com/repos/featurecat/go-dataset/contents/$r \
    | python -c "import json,sys; [print(x['name'],x['size']) for x in json.load(sys.stdin)]" > list.txt
  while read n s; do
    if [ ! -f "$n" ] || [ "$(stat -c %s "$n")" != "$s" ]; then
      echo "$(date +%T) get $r/$n $s"
      curl -sL --retry 5 -o "$n" "https://github.com/featurecat/go-dataset/raw/master/$r/$n"
    fi
  done < list.txt
  # join split volumes into whole archives
  for base in $(cut -d' ' -f1 list.txt | sed -E 's/\.7z(\.[0-9]+)?$//' | sort -u); do
    if ls $base.7z.0* >/dev/null 2>&1; then cat $(ls $base.7z.0* | sort) > $base.joined.7z; A=$base.joined.7z; else A=$base.7z; fi
    echo "$(date +%T) extract $r/$A"
    python -I -c "import py7zr,sys; py7zr.SevenZipFile(sys.argv[1]).extractall('x')" "$A" && rm -f $base.joined.7z
  done
  echo "$(date +%T) done $r $(find x -name '*.sgf' | wc -l) sgf"
done
