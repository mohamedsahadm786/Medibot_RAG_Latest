# Deploying MediBot v2 on AWS (free plan)

One EC2 server runs the whole stack in Docker Compose: nginx (port 80), the
React app, FastAPI, the Celery worker (RAGAS evaluation), PostgreSQL, Redis,
Prometheus and Grafana. Vectors live in your Pinecone account (serverless,
`aws/us-east-1`), and the LLM calls go to OpenAI or OpenRouter.

| Piece | Where |
|---|---|
| Website, API, worker, databases, monitoring | EC2 `m7i-flex.large` (2 vCPU, 8 GB + 4 GB swap), Amazon Linux 2023, 30 GB |
| Knowledge-base backup (PDF, chunk dump, BM25 encoder) | private S3 bucket `medibot-data-<account-id>` |
| Hybrid vectors (PubMedBERT dense + BM25 sparse) | Pinecone index `medibot-v2`, namespace `medibot` |
| Answers / helper steps / RAGAS | `gpt-4o` / `gpt-4o-mini` / `text-embedding-3-small` (OpenRouter or OpenAI) |

## Steps

1. **AWS CloudShell** (region selector top right, e.g. Europe (Stockholm)):

   ```bash
   curl -fsSL https://raw.githubusercontent.com/mohamedsahadm786/Medibot_RAG_Latest/aws-redeploy/deploy/aws_setup.sh -o aws_setup.sh && bash aws_setup.sh
   ```

   Creates the S3 bucket, IAM role, security group (port 80), Elastic IP and the
   EC2 instance (`medibot-server`). Accounts on AWS's "projects" sign-up are
   locked to one region; the default is `eu-north-1`. Use `REGION=... bash aws_setup.sh` otherwise.

2. Wait ~3 minutes, then **EC2 → Instances → medibot-server → Connect →
   EC2 Instance Connect → Connect**, and run:

   ```bash
   sudo bash /opt/medibot/deploy/server_deploy.sh
   ```

   It asks for an AI key (OpenRouter `sk-or-...` or OpenAI `sk-...`), your
   Pinecone API key and, optionally, a LangSmith key. Then it:
   - downloads `Medical_book.pdf`, `document_chunks.dump` and `bm25_encoder.json`
     from the project's Google Drive (first deploy only; they are backed up to S3)
   - builds and starts the containers (~15 minutes the first time)
   - creates the tables and restores the book's parent/child chunks from the dump
   - checks Pinecone holds exactly those chunks; if the index is missing or stale
     it re-embeds them with PubMedBERT + the saved BM25 encoder and upserts them
     (same ids, so PostgreSQL and Pinecone line up)
   - asks a test question end to end

3. Open `http://<elastic-ip>/`. API docs: `/docs`. Grafana: `/grafana/`
   (user `admin`, password from `sudo grep MONITOR_PASSWORD /opt/medibot/.env`).

## Day-to-day

| Task | Command (on the server) |
|---|---|
| Logs | `cd /opt/medibot && sudo docker compose --env-file .env -f docker/docker-compose.yml logs -f fastapi-backend` |
| Pull new code + redeploy | `sudo bash /opt/medibot/deploy/server_deploy.sh --update` |
| Change the keys | `sudo bash /opt/medibot/deploy/server_deploy.sh --update-keys` |
| Re-upload all vectors | `sudo bash /opt/medibot/deploy/server_deploy.sh --rebuild-vectors` |

Stop the instance from the EC2 console when you're not demoing; Start brings
everything back after ~2 minutes.

**No fixed IP:** the Elastic IP was released to save credits, so the server gets
a **new public address on every Start**. After Start, copy it from EC2 →
Instances → select `medibot-server` → **Public IPv4 address**, and open
`http://<that address>/`. A boot-time service (`deploy/refresh_public_ip.sh`,
installed once with `sudo bash /opt/medibot/deploy/refresh_public_ip.sh --install`)
saves the new address for Grafana's links and later deploy runs.

**Delete everything** (Pinecone is not touched):

```bash
curl -fsSL https://raw.githubusercontent.com/mohamedsahadm786/Medibot_RAG_Latest/aws-redeploy/deploy/aws_teardown.sh -o aws_teardown.sh && bash aws_teardown.sh
```

## Dependency versions

`requirements.lock.txt` pins every package to what was current when the code
was written (April 2026), tested with the suite in `tests/`. Install it with
`pip install -r requirements.lock.txt` after a CPU build of `torch==2.11.0`.
