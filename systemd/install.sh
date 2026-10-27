#!/usr/bin/env bash
# Install the user units, keep them running across logout/reboot, and start them.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
dest="$HOME/.config/systemd/user"
mkdir -p "$dest" "$HOME/.config/qwen-asr"
ln -sf "$here/qwen-asr.service" "$here/qwen-asr-web.service" "$dest/"
[ -f "$HOME/.config/qwen-asr/env" ] || install -m 600 /dev/null "$HOME/.config/qwen-asr/env"
# Without linger the user manager only runs while you are logged in.
loginctl enable-linger "$USER"
systemctl --user daemon-reload
systemctl --user enable --now qwen-asr.service qwen-asr-web.service
systemctl --user --no-pager status qwen-asr.service qwen-asr-web.service | head -20
