#!/bin/bash
# One-time setup for the phone camera receiver. Safe to run again.
# Does NOT change app.py, fall_runtime.py or any of your existing files.
set -e
cd ~/app

echo "== 1/4 Installing packages"
./venv311/bin/pip install -q fastapi uvicorn websockets segno

echo "== 2/4 Finding your Caddyfile"
CF=$(ls ~/Caddyfile ~/app/Caddyfile /etc/caddy/Caddyfile 2>/dev/null | head -1 || true)
if [ -z "$CF" ]; then CF=$(find ~ -maxdepth 3 -name Caddyfile 2>/dev/null | head -1 || true); fi
if [ -z "$CF" ]; then echo "ERROR: Caddyfile not found. Tell Claude."; exit 1; fi
echo "Caddyfile: $CF"
HOST=$(grep -m1 '{' "$CF" | sed 's/[[:space:]]*{.*//' | xargs)
if [ -z "$HOST" ]; then echo "ERROR: cannot read your https name from $CF"; exit 1; fi
echo "Your https name: $HOST"

if grep -q "ws/camera" "$CF"; then
  echo "Caddyfile already updated. Skipping."
else
  cp "$CF" "$CF.bak"
  cat > "$CF" <<EOF
$HOST {
    @recv path /phone /live /live/* /ws/camera /api/live/* /health
    handle @recv {
        reverse_proxy localhost:8000
    }
    handle {
        reverse_proxy localhost:8501
    }
}
EOF
  echo "Caddyfile updated (backup: $CF.bak)"
fi

echo "== 3/4 Reloading Caddy"
if sudo caddy reload --config "$CF" --adapter caddyfile 2>/dev/null; then
  echo "Caddy reloaded."
else
  echo "Reload failed, restarting Caddy..."
  sudo pkill caddy || true
  sleep 1
  (cd "$(dirname "$CF")" && sudo nohup caddy run --config "$CF" --adapter caddyfile > caddy.log 2>&1 &)
  sleep 3
fi

echo "== 4/4 Starting the receiver"
pkill -f "uvicorn receiver:app" 2>/dev/null || true
sleep 1
set -a; [ -f .env ] && . ./.env; set +a
nohup ./venv311/bin/python -m uvicorn receiver:app --host 127.0.0.1 --port 8000 > receiver.log 2>&1 &
for i in $(seq 1 40); do
  if curl -s localhost:8000/health | grep -q ok; then
    echo ""
    echo "RECEIVER IS RUNNING."
    echo "Live viewer (laptop):  https://$HOST/live"
    echo "Phone page:            https://$HOST/phone"
    echo "Main app (unchanged):  https://$HOST/"
    exit 0
  fi
  sleep 1
done
echo "Receiver did not start in 40 s. Last log lines:"
tail -20 receiver.log
exit 1
