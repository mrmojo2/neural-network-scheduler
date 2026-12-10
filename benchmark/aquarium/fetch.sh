#!/usr/bin/env bash
# Download the WebGL Aquarium demo (Google / WebGLSamples, BSD licence) into
# site/, pinned to one commit so every run renders exactly the same scene.
# Only the aquarium and the three script folders it loads are fetched (~70 MB).
set -euo pipefail
cd "$(dirname "$0")"
REPO=https://github.com/WebGLSamples/WebGLSamples.github.io.git
COMMIT=9e850daf93e3276c618ae4cda9daa38b1ff8d147

if [[ -f site/aquarium/aquarium.html ]]; then
	echo "site/ already present"
	exit 0
fi
rm -rf site
git clone -q --filter=blob:none --no-checkout "$REPO" site
git -C site sparse-checkout set aquarium jquery-ui-1.8.2.custom khronos tdl
git -C site checkout -q "$COMMIT"
echo "aquarium at $COMMIT in $(pwd)/site"
