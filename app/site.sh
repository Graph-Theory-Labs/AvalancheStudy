#!/usr/bin/env bash
# Build the hosted copy, served at /avalanche/, into site/: the same build as dist/, plus a <base href="/avalanche/"> so
# the page also works at /avalanche with no slash (its paths are relative), and without the source map.
# After a deploy, check it with checks/site.mjs.
set -euo pipefail
cd "$(dirname "$0")"
./build.sh
rm -rf site
mkdir -p site
cp -r dist/. site/
rm -f site/main.js.map
sed -i '/^\/\/# sourceMappingURL=main\.js\.map$/d' site/main.js
sed -i 's|<meta charset="utf-8">|<meta charset="utf-8">\n<base href="/avalanche/">|' site/index.html
grep -q '<base href="/avalanche/">' site/index.html
if grep -q sourceMappingURL site/main.js; then echo "site.sh: main.js still names its source map" >&2; exit 1; fi
echo "built site/ ($(du -sh site | cut -f1), $(find site -type f | wc -l) files) for /avalanche/"
