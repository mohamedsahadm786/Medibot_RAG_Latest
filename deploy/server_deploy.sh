#!/usr/bin/env bash
# =====================================================================
# MediBot v2 — SERVER DEPLOY. Run on the EC2 instance made by aws_setup.sh:
#
#   sudo bash /opt/medibot/deploy/server_deploy.sh
#
# What it does (safe to re-run; finished steps are skipped or refreshed):
#   1. Writes .env (asks for your AI key, Pinecone key, optional LangSmith key)
#   2. Gets the knowledge-base files (medical PDF, chunk database dump, BM25
#      encoder) from S3, or from Google Drive the first time (then backs them up)
#   3. Builds and starts all containers (API, worker, Postgres, Redis, nginx,
#      React app, Prometheus, Grafana)
#   4. Creates the tables and restores the 700-page book's chunks into Postgres
#   5. Checks Pinecone matches those chunks; rebuilds the vectors if not
#   6. Asks the bot a test question end to end
#
# Options:
#   --update           git pull this branch first, then rebuild and restart
#   --update-keys      ask for the API keys again (keeps everything else)
#   --rebuild-vectors  re-upload every vector to Pinecone even if it looks fine
#   --skip-checks      skip the test question
# =====================================================================
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$APP_DIR"

# Google Drive files (folder shared as "Anyone with the link")
PDF_DRIVE_ID="${PDF_DRIVE_ID:-1l7DuaNEuVbSiMpMoDd3tzezhmNQ-enpb}"
BM25_DRIVE_ID="${BM25_DRIVE_ID:-1hko_mUVaN3eG8mIp452Nkfnjx5_E8bOX}"
DUMP_DRIVE_ID="${DUMP_DRIVE_ID:-1pHabdHuczL1tpaaBkEOXb56OUDL1Dym2}"
KB_S3_PREFIX="knowledge-base"
PDF_FILE="data/Medical_book.pdf"
BM25_FILE="data/bm25_encoder.json"
DUMP_FILE="data/document_chunks.dump"

UPDATE=false; UPDATE_KEYS=false; REBUILD_VECTORS=false; SKIP_CHECKS=false
for arg in "$@"; do
  case "$arg" in
    --update) UPDATE=true ;;
    --update-keys) UPDATE_KEYS=true ;;
    --rebuild-vectors) REBUILD_VECTORS=true ;;
    --skip-checks) SKIP_CHECKS=true ;;
    *) echo "Unknown option: $arg"; exit 1 ;;
  esac
done

say()  { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }
ok()   { printf '    \033[32m✓\033[0m %s\n' "$*"; }
warn() { printf '    \033[33m!\033[0m %s\n' "$*"; }
die()  { printf '\n\033[31mERROR: %s\033[0m\n' "$*" >&2; exit 1; }

[ "$(id -u)" -eq 0 ] || die "Please run with sudo:  sudo bash $0"

if [ ! -f /var/log/medibot-bootstrap.done ]; then
  die "First-boot setup hasn't finished yet. Wait a minute and try again.
   Progress:  sudo tail -f /var/log/medibot-bootstrap.log"
fi
[ -f deploy/aws.env ] || die "deploy/aws.env is missing (it is written by the instance's first-boot setup)."
# shellcheck source=/dev/null
source deploy/aws.env
: "${REGION:?}" "${DOCS_BUCKET:?}" "${PUBLIC_IP:?}"
export AWS_DEFAULT_REGION="$REGION" AWS_REGION="$REGION" AWS_PAGER=""
docker compose version >/dev/null 2>&1 || die "Docker Compose is not installed. See /var/log/medibot-bootstrap.log"

# COMPOSE_BAKE=false: the API and the worker share one image; building it twice in
# parallel with buildx bake fails ("failed to execute bake: read |0: file already closed")
dc() { COMPOSE_BAKE=false docker compose --env-file "$APP_DIR/.env" -f "$APP_DIR/docker/docker-compose.yml" "$@"; }
psql_q() { docker exec -i medibot-postgres psql -q -t -A -U medibot -d medibot_v2 "$@"; }

if $UPDATE; then
  say "Updating the code (git pull)"
  git pull --ff-only
  ok "now at $(git log -1 --format='%h %s')"
fi

# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------
ask_secret() {
  local __var="$1" __prompt="$2" __required="${3:-}" __val=""
  while true; do
    read -r -s -p "    $__prompt: " __val; echo
    if [ -n "$__val" ] || [ -z "$__required" ]; then break; fi
    echo "    (required)"
  done
  printf -v "$__var" '%s' "$__val"
}

set_env() {
  local key="$1" value="$2"
  if grep -q "^${key}=" .env 2>/dev/null; then
    local tmp; tmp="$(mktemp)"
    awk -v k="$key" -v v="$value" 'BEGIN{FS=OFS="="} $1==k {print k "=" v; next} {print}' .env > "$tmp"
    cat "$tmp" > .env; rm -f "$tmp"
  else
    printf '%s=%s\n' "$key" "$value" >> .env
  fi
}

clean_key() { printf '%s' "$1" | tr -d '[:space:]'; }

# Ask for the OpenRouter/OpenAI key and test both models the bot uses
ask_ai_key() {
  local base primary aux code body m
  while true; do
    ask_secret AI_KEY "AI key — OpenRouter (sk-or-...) or OpenAI (sk-...)" required
    AI_KEY="$(clean_key "$AI_KEY")"
    if [[ ! "$AI_KEY" =~ ^[A-Za-z0-9_-]+$ ]]; then warn "unexpected characters; paste it again"; continue; fi
    echo "    received ${#AI_KEY} characters, starting with ${AI_KEY:0:8}..."
    if [[ "$AI_KEY" == sk-or-* ]]; then
      base="https://openrouter.ai/api/v1"; primary="openai/gpt-4o"; aux="openai/gpt-4o-mini"
    else
      base="https://api.openai.com/v1"; primary="gpt-4o"; aux="gpt-4o-mini"
    fi
    local all_ok=true
    for m in "$aux" "$primary"; do
      body="$(curl -s -w '\n%{http_code}' "$base/chat/completions" \
        -H "Authorization: Bearer ${AI_KEY}" -H "Content-Type: application/json" \
        -d "{\"model\":\"${m}\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with OK\"}],\"max_tokens\":5}" || echo 000)"
      code="${body##*$'\n'}"
      if [ "$code" = "200" ]; then ok "test call to ${m} succeeded"
      else
        all_ok=false
        warn "test call to ${m} failed (HTTP $code): $(printf '%s' "${body%$'\n'*}" | head -c 200)"
        [ "$code" = "402" ] && warn "HTTP 402 usually means the account has no credit left."
        [ "$code" = "401" ] && warn "HTTP 401 means the key was not accepted."
      fi
    done
    $all_ok && return 0
    read -r -p "    Try a different key? (Y/n) " again
    [[ "$again" =~ ^[Nn]$ ]] && { warn "continuing with this key"; return 0; }
  done
}

ask_pinecone_key() {
  local body code
  while true; do
    ask_secret PINECONE_KEY "Pinecone API key (pcsk_...)" required
    PINECONE_KEY="$(clean_key "$PINECONE_KEY")"
    echo "    received ${#PINECONE_KEY} characters, starting with ${PINECONE_KEY:0:6}..."
    body="$(curl -s -w '\n%{http_code}' https://api.pinecone.io/indexes \
      -H "Api-Key: ${PINECONE_KEY}" -H "X-Pinecone-API-Version: 2025-04" || echo 000)"
    code="${body##*$'\n'}"
    if [ "$code" = "200" ]; then
      ok "Pinecone accepted the key"
      if printf '%s' "${body%$'\n'*}" | grep -q '"name":"medibot-v2"'; then
        ok "index 'medibot-v2' already exists (it will be checked, not recreated)"
      else
        ok "no 'medibot-v2' index yet — it will be created and filled (about 10-15 minutes)"
      fi
      return 0
    fi
    warn "Pinecone rejected the key (HTTP $code)."
    read -r -p "    Try a different key? (Y/n) " again
    [[ "$again" =~ ^[Nn]$ ]] && return 0
  done
}

fetch_from_drive() {  # fetch_from_drive <drive-file-id> <dest>
  local id="$1" dest="$2"
  docker run --rm -v "$APP_DIR/data:/out" python:3.11-slim sh -c \
    "pip install -q --root-user-action=ignore gdown==5.2.0 && python -c \"import gdown,sys; sys.exit(0 if gdown.download(id='$id', output='/out/$(basename "$dest")', quiet=False) else 1)\""
}

# ---------------------------------------------------------------------
# 1. .env
# ---------------------------------------------------------------------
say "1/6  Settings (.env)"
if [ ! -f .env ]; then
  echo "    Paste/type below. Nothing is shown while you type keys — that's expected."
  echo
  ask_ai_key
  echo
  ask_pinecone_key
  echo
  echo "    Optional: a LangSmith API key to trace every pipeline step. Press Enter to skip."
  ask_secret LS_KEY "LangSmith API key (optional)"
  LS_KEY="$(clean_key "$LS_KEY")"

  umask 077
  cat > .env <<EOF
# Written by deploy/server_deploy.sh on $(date -u +%Y-%m-%dT%H:%MZ). Keep private.
APP_ENV=production
PUBLIC_HOST=${PUBLIC_IP}

# LLMs: gpt-4o writes answers, gpt-4o-mini does the helper steps.
# An OpenRouter key (sk-or-...) is routed to OpenRouter automatically.
OPENAI_API_KEY=${AI_KEY}
OPENAI_MODEL_PRIMARY=gpt-4o
OPENAI_MODEL_AUX=gpt-4o-mini

PINECONE_API_KEY=${PINECONE_KEY}
PINECONE_INDEX_NAME=medibot-v2
PINECONE_NAMESPACE=medibot

LANGCHAIN_TRACING_V2=$([ -n "$LS_KEY" ] && echo true || echo false)
LANGCHAIN_API_KEY=${LS_KEY}
LANGCHAIN_PROJECT=medibot-v2

RATE_LIMIT_PER_MINUTE=10
SEMANTIC_CACHE_THRESHOLD=0.95
MAX_CRAG_RETRIES=1
MEMORY_WINDOW=3

POSTGRES_PASSWORD=$(openssl rand -hex 24)
# Grafana (/grafana) login: admin / this password
MONITOR_PASSWORD=$(openssl rand -hex 12)
EOF
  umask 022
  ok ".env written (readable by root only)"
else
  ok "using the existing .env"
  if $UPDATE_KEYS; then
    ask_ai_key; set_env OPENAI_API_KEY "$AI_KEY"
    ask_pinecone_key; set_env PINECONE_API_KEY "$PINECONE_KEY"
    ok "keys updated"
  fi
fi
chmod 600 .env

# ---------------------------------------------------------------------
# 2. Knowledge-base files
# ---------------------------------------------------------------------
say "2/6  Knowledge-base files (medical book, chunk dump, BM25 encoder)"
mkdir -p data
need=()
for f in "$PDF_FILE" "$BM25_FILE" "$DUMP_FILE"; do [ -s "$f" ] || need+=("$f"); done
if [ "${#need[@]}" -gt 0 ] && aws s3 ls "s3://${DOCS_BUCKET}/${KB_S3_PREFIX}/" >/dev/null 2>&1; then
  echo "    copying from s3://${DOCS_BUCKET}/${KB_S3_PREFIX}/ ..."
  aws s3 sync "s3://${DOCS_BUCKET}/${KB_S3_PREFIX}/" data/ --only-show-errors || warn "S3 copy had errors"
fi
downloaded=false
[ -s "$BM25_FILE" ] || { echo "    downloading the BM25 encoder from Google Drive..."; fetch_from_drive "$BM25_DRIVE_ID" "$BM25_FILE" || true; downloaded=true; }
[ -s "$DUMP_FILE" ] || { echo "    downloading the chunk database dump from Google Drive..."; fetch_from_drive "$DUMP_DRIVE_ID" "$DUMP_FILE" || true; downloaded=true; }
[ -s "$PDF_FILE" ]  || { echo "    downloading the medical book PDF from Google Drive..."; fetch_from_drive "$PDF_DRIVE_ID" "$PDF_FILE" || true; downloaded=true; }
[ -s "$BM25_FILE" ] || die "Could not get $BM25_FILE. Check that the Google Drive folder is shared as 'Anyone with the link'."
[ -s "$DUMP_FILE" ] || [ -s "$PDF_FILE" ] || die "Could not get the chunk dump or the PDF from Google Drive."
if $downloaded; then
  if aws s3 sync data/ "s3://${DOCS_BUCKET}/${KB_S3_PREFIX}/" --only-show-errors; then
    ok "backed up to s3://${DOCS_BUCKET}/${KB_S3_PREFIX}/ (future deploys won't need Google Drive)"
  else
    warn "S3 backup failed (not critical)"
  fi
fi
du -h data/* | sed 's/^/    /'
chmod -R a+rwX data

# ---------------------------------------------------------------------
# 3. Build + start
# ---------------------------------------------------------------------
say "3/6  Building the images and starting the containers"
echo "    First build takes ~10-15 minutes (PyTorch, PubMedBERT, React). Later builds are quick."
# Build the shared backend image once (the Celery worker reuses it), then the React app
dc build fastapi-backend
dc build react-frontend
dc up -d --no-build --remove-orphans
echo "    waiting for the API to report healthy..."
healthy=false
for _ in $(seq 1 60); do
  if [ "$(docker inspect -f '{{.State.Health.Status}}' medibot-backend 2>/dev/null)" = "healthy" ]; then
    healthy=true; break
  fi
  sleep 5
done
if ! $healthy; then
  dc ps
  dc logs --tail 80 fastapi-backend
  die "The API didn't become healthy. The logs above usually say why."
fi
ok "API healthy"
# Restart nginx so it picks up any recreated containers and config changes
dc up -d --no-build nginx-proxy >/dev/null 2>&1 || true
docker restart medibot-nginx >/dev/null 2>&1 || true

# ---------------------------------------------------------------------
# 4. Database: tables + book chunks
# ---------------------------------------------------------------------
say "4/6  Database tables and the medical book's chunks"
docker exec medibot-backend alembic -c alembic/alembic.ini upgrade head 2>&1 | grep -vE "^INFO  \[alembic.runtime" || true
ok "tables are up to date"

chunks="$(psql_q -c 'SELECT count(*) FROM document_chunks;' 2>/dev/null || echo 0)"
if [ "${chunks:-0}" -gt 0 ]; then
  ok "already has ${chunks} chunks"
elif [ -s "$DUMP_FILE" ]; then
  echo "    restoring chunks from ${DUMP_FILE} ..."
  if head -c 5 "$DUMP_FILE" | grep -q PGDMP; then
    # Custom-format dump: convert to SQL with a recent pg_restore (reads dumps from any version)
    docker run --rm -v "$APP_DIR/data:/data:ro" postgres:18-alpine \
      pg_restore --data-only --disable-triggers --no-owner --no-privileges \
      --table=document_chunks -f - /data/document_chunks.dump > /tmp/medibot_chunks.sql
  else
    cp "$DUMP_FILE" /tmp/medibot_chunks.sql
  fi
  psql_q < /tmp/medibot_chunks.sql > /tmp/medibot_restore.log 2>&1 || true
  rm -f /tmp/medibot_chunks.sql
  chunks="$(psql_q -c 'SELECT count(*) FROM document_chunks;' 2>/dev/null || echo 0)"
  if [ "${chunks:-0}" -gt 0 ]; then
    ok "restored ${chunks} chunks"
  else
    warn "restore didn't load any rows; details in /tmp/medibot_restore.log"
  fi
fi
if [ "${chunks:-0}" -eq 0 ]; then
  [ -s "$PDF_FILE" ] || die "No chunks and no PDF to rebuild them from."
  echo "    rebuilding the knowledge base from the PDF (slow on CPU: about 30-60 minutes)..."
  docker exec medibot-backend python run_ingestion.py --pdf "$PDF_FILE"
  chunks="$(psql_q -c 'SELECT count(*) FROM document_chunks;' 2>/dev/null || echo 0)"
  [ "${chunks:-0}" -gt 0 ] || die "Ingestion didn't produce any chunks."
  ok "ingested ${chunks} chunks"
fi
psql_q -c "SELECT '    ' || chunk_type || ': ' || count(*) FROM document_chunks GROUP BY chunk_type ORDER BY 1;"

# ---------------------------------------------------------------------
# 5. Pinecone
# ---------------------------------------------------------------------
say "5/6  Pinecone vectors"
if $REBUILD_VECTORS; then
  docker exec medibot-backend python scripts/restore_knowledge_base.py --force
else
  docker exec medibot-backend python scripts/restore_knowledge_base.py
fi || die "Pinecone is not in sync (see above). Re-run this script to retry."
ok "Pinecone matches the database"
# Clear any cached answers from an older index
docker exec medibot-redis redis-cli -n 0 FLUSHDB >/dev/null 2>&1 || true

# ---------------------------------------------------------------------
# 6. End-to-end check
# ---------------------------------------------------------------------
if ! $SKIP_CHECKS; then
  say "6/6  Asking MediBot a test question (takes ~10-30 s)"
  resp="$(curl -s -m 180 -X POST http://127.0.0.1/api/chat -H 'Content-Type: application/json' \
    -d '{"session_id":"deploy-check","query":"What are the symptoms of bronchitis?"}' || true)"
  if printf '%s' "$resp" | python3 -c '
import json, sys
d = json.load(sys.stdin)
ans = d.get("answer", "")
src = d.get("sources", [])
print("    Answer:", ans[:350].replace("\n", " ") + ("..." if len(ans) > 350 else ""))
print("    Sources:", ", ".join("p." + str(s.get("page_number")) for s in src[:6]) or "none")
sys.exit(0 if ans and src else 1)
' 2>/dev/null; then
    ok "retrieval + generation work end to end"
  else
    warn "the test question didn't return an answer with sources. Response: $(printf '%s' "$resp" | head -c 300)"
    warn "logs:  sudo docker compose --env-file ${APP_DIR}/.env -f ${APP_DIR}/docker/docker-compose.yml logs --tail 100 fastapi-backend"
  fi
fi

if curl -fsS -o /dev/null "http://127.0.0.1/"; then ok "website responds on port 80"
else warn "website did not respond on port 80"; fi

cat <<EOF

=====================================================================
 MediBot v2 is deployed.
=====================================================================
 Chat         : http://${PUBLIC_IP}/
 API health   : http://${PUBLIC_IP}/api/health
 API docs     : http://${PUBLIC_IP}/docs
 Grafana      : http://${PUBLIC_IP}/grafana/   (user: admin)
   Grafana password:  sudo grep MONITOR_PASSWORD ${APP_DIR}/.env

 Logs         : cd ${APP_DIR} && sudo docker compose --env-file .env -f docker/docker-compose.yml logs -f fastapi-backend
 Update code  : sudo bash ${APP_DIR}/deploy/server_deploy.sh --update
=====================================================================
EOF
