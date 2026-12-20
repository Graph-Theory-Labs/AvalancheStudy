#!/usr/bin/env bash
# Build the page into dist/: type-check, bundle src/main.ts with its WGSL as text, copy public/.
# Uses the esbuild and TypeScript that `npm install` puts in node_modules/.
set -euo pipefail
cd "$(dirname "$0")"
NM=node_modules
if [ ! -x "$NM/.bin/esbuild" ] || [ ! -x "$NM/.bin/tsc" ]; then echo "build.sh: run npm install first" >&2; exit 1; fi
"$NM/.bin/tsc" -p tsconfig.json
rm -rf dist
mkdir -p dist
cp -r public/. dist/
"$NM/.bin/esbuild" src/main.ts --bundle --format=esm --target=es2022 --loader:.wgsl=text --minify --sourcemap --outfile=dist/main.js --log-level=warning
# a version on the script and the style sheet, so a rebuild reaches browsers that cached the last one
v=$(cat dist/main.js dist/style.css | sha1sum | cut -c1-10)
sed -i "s|src=\"main.js\"|src=\"main.js?v=$v\"|; s|href=\"style.css\"|href=\"style.css?v=$v\"|" dist/index.html
echo "built dist/ ($(du -sh dist | cut -f1)), version $v"
