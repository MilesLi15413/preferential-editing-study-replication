#!/usr/bin/env bash
# Install the exact CLI versions used in the paper into ~/.local/share (macOS arm64).
# Nothing is installed globally and your own CLI installs are not touched.
#   Claude Code 2.1.330   -> ~/.local/share/claude-pinned/npm-2.1.330/ex/package/claude
#   Codex CLI   0.163.0   -> ~/.local/share/codex-pinned/npm-0.163.0/ex/package/vendor/aarch64-apple-darwin/bin/codex
#   Gemini CLI  0.65.0    -> ~/.local/share/gemini-pinned/npm-0.65.0/node_modules/.bin/gemini
# Each package is checked against the npm registry's integrity hash. The Claude binary is also
# compared with the SHA-256 recorded in the run plans (results/raw/*/plan.json).
set -euo pipefail
[ "$(uname -s)-$(uname -m)" = "Darwin-arm64" ] || { echo "This script targets macOS arm64; see README for other platforms."; exit 1; }

verify() { # tarball pkg@version
  local want got
  want=$(npm view "$2" dist.integrity 2>/dev/null)
  got="sha512-$(openssl dgst -sha512 -binary "$1" | base64)"
  [ "$want" = "$got" ] || { echo "Integrity mismatch for $2"; exit 1; }
  echo "ok  $2"
}

D="$HOME/.local/share/claude-pinned/npm-2.1.330"; mkdir -p "$D/ex" "$HOME/.local/share/claude-pinned/review-cwd"
( cd "$D" && npm pack @anthropic-ai/claude-code-darwin-arm64@2.1.330 --silent >/dev/null && verify ./*.tgz @anthropic-ai/claude-code-darwin-arm64@2.1.330 && tar -xzf ./*.tgz -C ex )
[ "$(shasum -a 256 "$D/ex/package/claude" | cut -d' ' -f1)" = "f7c5093b9dd6560d08af28bc27b123fb55091deae3180ac39df199522da86815" ] || { echo "Claude binary hash differs from the paper's"; exit 1; }
"$D/ex/package/claude" --version

D="$HOME/.local/share/codex-pinned/npm-0.163.0"; mkdir -p "$D/ex"
( cd "$D" && npm pack @openai/codex@0.163.0-darwin-arm64 --silent >/dev/null && verify ./*.tgz @openai/codex@0.163.0-darwin-arm64 && tar -xzf ./*.tgz -C ex )
"$D/ex/package/vendor/aarch64-apple-darwin/bin/codex" --version

D="$HOME/.local/share/gemini-pinned/npm-0.65.0"; mkdir -p "$D"
( cd "$D" && npm install --silent --no-audit --no-fund --prefix . @google/gemini-cli@0.65.0 )
"$D/node_modules/.bin/gemini" --version
