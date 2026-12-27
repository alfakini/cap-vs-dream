#!/usr/bin/env bash
# SAM 3.1, the vision perception's detector, as a local service (phd_cap.vision.sam3_service): its environment and
# its process, on the instance or on this Mac.
#
#   scripts/sam3.sh setup [--local]    build its environment: Meta's sam3 code (pinned), its own PyTorch, the checkpoint
#   scripts/sam3.sh start [--local]    start the service and wait until it answers (port 8310)
#   scripts/sam3.sh status [--local]   whether it answers
#   scripts/sam3.sh stop [--local]
#
# On the instance (BREV_INSTANCE, the cloud one for vision) it lives in ~/sam3 (the code), ~/sam3-venv (Python 3.12,
# PyTorch from SAM3_TORCH_INDEX, CUDA 12.6 by default: the cloud instance's driver stops at 12.7) and ~/sam3.1 (the
# checkpoint, 3.5 GB), and the service is the detached job "sam3" (scripts/remote-run.sh sam3 --tail). With --local
# the same goes in ~/.local/share/phd-cap/ on this Mac, PyTorch from PyPI on Apple's GPU: about 14 s an image there,
# against 0.1 s on the L40S, so it is for development. The checkpoint is gated on Hugging Face: setup downloads it with
# HUGGINGFACE_API_KEY from this repository's .env, copied to the instance's ~/.env (file to file, never printed). The
# service needs this repository synced (scripts/sync.sh), since it runs src/phd_cap/vision/sam3_service.py.
# Settings: BREV_INSTANCE, SAM3_TORCH_INDEX.
set -euo pipefail

. "$(dirname "$0")/lib.sh"

SAM3_REPO=https://github.com/facebookresearch/sam3.git
SAM3_COMMIT=31cb7e624e4fe95301b1be1d4e809111593d2e45  # the code SAM 3.1 was checked with
SAM3_TORCH_INDEX=${SAM3_TORCH_INDEX:-https://download.pytorch.org/whl/cu126}
SAM3_PORT=8310
DEPS='"setuptools<81" einops pycocotools psutil pillow opencv-python-headless "numpy<2"'  # what sam3 needs and leaves out
KEY_LINE='^[[:space:]]*(export )?HUGGINGFACE_API_KEY='

ACTION="" LOCAL=0
while [ $# -gt 0 ]; do
  case "$1" in
    --local) LOCAL=1 ;;
    -h|--help) usage; exit 0 ;;
    setup|start|status|stop) [ -z "$ACTION" ] || die "One action only (try --help)"; ACTION=$1 ;;
    *) die "Unknown argument: $1 (try --help)" ;;
  esac
  shift
done
[ -n "$ACTION" ] || die "Give an action: setup, start, status or stop (try --help)"
need uv

# The steps, as one shell text with its home directory ($H) and PyTorch index ($T), run here or on the instance.
setup_text() {
  cat <<EOF
set -e
export PATH=\$HOME/.local/bin:\$PATH
if [ ! -d "\$H/sam3/.git" ]; then rm -rf "\$H/sam3"; git clone -q $SAM3_REPO "\$H/sam3"; fi
git -C "\$H/sam3" fetch -q --depth 1 origin $SAM3_COMMIT && git -C "\$H/sam3" checkout -q $SAM3_COMMIT
[ -x "\$H/sam3-venv/bin/python" ] || uv venv -q --python 3.12 "\$H/sam3-venv"
if [ -n "\$T" ]; then uv pip install -q --python "\$H/sam3-venv/bin/python" torch torchvision --index-url "\$T";
else uv pip install -q --python "\$H/sam3-venv/bin/python" torch torchvision; fi
uv pip install -q --python "\$H/sam3-venv/bin/python" -e "\$H/sam3" $DEPS
if [ ! -s "\$H/sam3.1/sam3.1_multiplex.pt" ]; then
  HF_TOKEN="\$(sed -nE 's/$KEY_LINE//p' "\$ENV_FILE" | head -1 | tr -d "\"'")" HF_HUB_DISABLE_PROGRESS_BARS=1 \\
    "\$H/sam3-venv/bin/hf" download facebook/sam3.1 sam3.1_multiplex.pt config.json --local-dir "\$H/sam3.1" >/dev/null
fi
"\$H/sam3-venv/bin/python" -c "import torch; print('PyTorch', torch.__version__, 'CUDA' if torch.cuda.is_available() else 'MPS' if torch.backends.mps.is_available() else 'CPU')"
ls -l "\$H/sam3.1/sam3.1_multiplex.pt"
EOF
}

SERVICE_ARGS="src/phd_cap/vision/sam3_service.py --checkpoint \$H/sam3.1/sam3.1_multiplex.pt --port $SAM3_PORT"
# The health check: curl's answer has no final newline, which lib.sh's remote needs to read the exit status after it.
HEALTH="curl -sf --max-time 3 http://127.0.0.1:$SAM3_PORT/health && echo"
healthy_here() { curl -sf --max-time 3 "http://127.0.0.1:$SAM3_PORT/health"; }

if [ "$LOCAL" = 1 ]; then
  H="$HOME/.local/share/phd-cap"
  PIDFILE="$H/sam3.pid" LOG="$H/sam3.log"
  case "$ACTION" in
    setup)
      title "SAM 3.1 on this Mac" "$H"
      mkdir -p "$H"
      grep -Eq "$KEY_LINE" "$ROOT/.env" 2>/dev/null || die "No HUGGINGFACE_API_KEY in $ROOT/.env: the checkpoint is gated"
      H="$H" T="" ENV_FILE="$ROOT/.env" bash -c "$(setup_text)"
      ok "SAM 3.1 set up in $H" ;;
    start)
      if healthy_here >/dev/null 2>&1; then ok "Already serving on 127.0.0.1:$SAM3_PORT"; exit 0; fi
      [ -x "$H/sam3-venv/bin/python" ] || die "Not set up: scripts/sam3.sh setup --local"
      (cd "$ROOT" && PYTORCH_ENABLE_MPS_FALLBACK=1 nohup "$H/sam3-venv/bin/python" -I \
        ${SERVICE_ARGS//\$H/$H} >"$LOG" 2>&1 & echo $! >"$PIDFILE")
      for _ in $(seq 1 60); do healthy_here >/dev/null 2>&1 && break; sleep 2; done
      healthy_here >/dev/null 2>&1 || die "It did not answer within 2 minutes: tail $LOG"
      ok "SAM 3.1 serving on 127.0.0.1:$SAM3_PORT (log: $LOG)" ;;
    status) if healthy_here 2>/dev/null; then echo; else info "Not running"; fi ;;
    stop)
      if [ -f "$PIDFILE" ] && kill "$(cat "$PIDFILE")" 2>/dev/null; then ok "Stopped"; else info "Not running"; fi
      rm -f "$PIDFILE" ;;
  esac
  exit 0
fi

need ssh rsync
ensure_running >/dev/null
case "$ACTION" in
  setup)
    title "SAM 3.1 on $BREV_INSTANCE" "sam3, sam3-venv and sam3.1 in its home"
    if ! remote_retry "grep -Eq '$KEY_LINE' ~/.env 2>/dev/null"; then
      grep -Eq "$KEY_LINE" "$ROOT/.env" 2>/dev/null || die "No HUGGINGFACE_API_KEY in $ROOT/.env: the checkpoint is gated"
      grep -E "$KEY_LINE" "$ROOT/.env" | head -1 | ssh $SSH_OPTS "$BREV_INSTANCE" 'umask 077; cat >> ~/.env' \
        || die "Couldn't copy the key to the instance's ~/.env"
      ok "Copied HUGGINGFACE_API_KEY to the instance's ~/.env"
    fi
    RR="$(dirname "$0")/remote-run.sh"
    "$RR" sam3-setup --force --sh "H=\$HOME T=$SAM3_TORCH_INDEX ENV_FILE=\$HOME/.env; $(setup_text)"
    "$RR" sam3-setup --wait --timeout 3600 --tail 4 || die "Setup failed: scripts/remote-run.sh sam3-setup --tail 60"
    ok "SAM 3.1 set up on $BREV_INSTANCE" ;;
  start)
    if remote_retry "$HEALTH" >/dev/null 2>&1; then ok "Already serving on $BREV_INSTANCE:$SAM3_PORT"; exit 0; fi
    remote_test "[ -x \$HOME/sam3-venv/bin/python ]" || die "Not set up there: scripts/sam3.sh setup"
    "$(dirname "$0")/sync.sh" >/dev/null
    "$(dirname "$0")/remote-run.sh" sam3 --force --cd "\$HOME/$REMOTE_REPO" \
      --sh "H=\$HOME; exec \$H/sam3-venv/bin/python -I $SERVICE_ARGS"
    for _ in $(seq 1 60); do remote_retry "$HEALTH" >/dev/null 2>&1 && break; sleep 3; done
    remote_retry "$HEALTH" >/dev/null 2>&1 || die "It did not answer within 3 minutes: scripts/remote-run.sh sam3 --tail 40"
    ok "SAM 3.1 serving on $BREV_INSTANCE, 127.0.0.1:$SAM3_PORT (scripts/remote-run.sh sam3 --tail)" ;;
  status) if remote_retry "$HEALTH" 2>/dev/null; then echo; else info "Not running on $BREV_INSTANCE"; fi ;;
  stop) "$(dirname "$0")/remote-run.sh" sam3 --kill ;;
esac
