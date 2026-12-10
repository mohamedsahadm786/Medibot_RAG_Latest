#!/usr/bin/env bash
# =====================================================================
# MediBot v2 — keep the app pointed at this server's CURRENT public IP.
#
# Without an Elastic IP the server gets a new public address every time it
# is started. The chat app itself works on any address; this script runs at
# every boot (systemd unit medibot-public-ip.service) and:
#   - saves the new address in .env (PUBLIC_HOST, used for Grafana's links)
#     and deploy/aws.env (PUBLIC_IP, used by later server_deploy.sh runs)
#   - recreates Grafana with it
#
# Install once (also runs it right away):
#   sudo bash /opt/medibot/deploy/refresh_public_ip.sh --install
# Check the last run:
#   sudo journalctl -u medibot-public-ip --no-pager | tail -20
# =====================================================================
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UNIT="medibot-public-ip"

[ "$(id -u)" -eq 0 ] || { echo "Run with sudo: sudo bash $0 $*"; exit 1; }

if [ "${1:-}" = "--install" ]; then
  cat > "/etc/systemd/system/${UNIT}.service" <<EOF
[Unit]
Description=MediBot: point the app at this server's current public IP
After=docker.service network-online.target
Wants=docker.service network-online.target

[Service]
Type=oneshot
ExecStart=/bin/bash ${APP_DIR}/deploy/refresh_public_ip.sh
RemainAfterExit=yes
TimeoutStartSec=300

[Install]
WantedBy=multi-user.target
EOF
  systemctl daemon-reload
  systemctl enable "${UNIT}.service" >/dev/null 2>&1
  echo "✓ installed: runs at every boot"
fi

public_ip() {
  local token ip
  for _ in $(seq 1 24); do
    token="$(curl -fsS -m 3 -X PUT http://169.254.169.254/latest/api/token \
               -H 'X-aws-ec2-metadata-token-ttl-seconds: 60' 2>/dev/null || true)"
    ip="$(curl -fsS -m 3 -H "X-aws-ec2-metadata-token: $token" \
               http://169.254.169.254/latest/meta-data/public-ipv4 2>/dev/null || true)"
    if [[ "$ip" =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]]; then echo "$ip"; return 0; fi
    sleep 5
  done
  return 1
}

set_kv() {  # set_kv FILE KEY VALUE
  if grep -q "^$2=" "$1" 2>/dev/null; then
    sed -i "s|^$2=.*|$2=$3|" "$1"
  else
    printf '%s=%s\n' "$2" "$3" >> "$1"
  fi
}

cd "$APP_DIR"
if [ ! -f .env ]; then
  echo "No .env yet (app not deployed): nothing to do."
  exit 0
fi

IP="$(public_ip)" || {
  echo "ERROR: this server has no public IPv4 address."
  echo "Fix: EC2 -> Instances -> this server -> Networking tab -> network interface ->"
  echo "     Actions -> Manage IP addresses -> enable Auto-assign public IP -> Save, then Stop + Start."
  exit 1
}

OLD="$(grep '^PUBLIC_HOST=' .env | cut -d= -f2- || true)"
[ -f deploy/aws.env ] && set_kv deploy/aws.env PUBLIC_IP "$IP"

if [ "$OLD" != "$IP" ]; then
  set_kv .env PUBLIC_HOST "$IP"
  echo "Address changed: ${OLD:-none} -> $IP; recreating Grafana"
  COMPOSE_BAKE=false docker compose --env-file "$APP_DIR/.env" -f "$APP_DIR/docker/docker-compose.yml" \
    up -d --no-build grafana >/dev/null 2>&1 || true
else
  echo "Address unchanged: $IP"
fi

echo "MediBot is at: http://$IP/"
