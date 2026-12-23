#!/usr/bin/env bash
# Deploy LexLegatum to Google Cloud Run from this folder.
#
#   bash scripts/deploy_cloud_run.sh <project-id> [region]
#
# Optional settings (environment variables):
#   LIVE_AI_ENABLED=false   true lets visitors make paid Gemini calls; needs GEMINI_SECRET (default false)
#   GEMINI_SECRET=<name>    Secret Manager secret holding the Gemini key
#   GEMINI_DAILY_TOKEN_BUDGET=150000  Tokens per UTC day for all visitors together; 0 = unlimited
#   LIVE_AGENT_RUNS_PER_SESSION=2     Live agent runs per browser session
#   LIVE_CALLS_PER_SESSION=5          Other live requests per browser session
#   UPSTASH_REDIS_REST_URL=<https address> and REDIS_TOKEN_SECRET=<name>
#                           Keep the daily count in Redis, so a restart does not reset it (default: in memory)
#   DEMO_MODE=true          Start in Demo mode; visitors can leave it only if live AI is on (default true)
#   MIN_INSTANCES=0         1 avoids the cold start but costs more
#   DRY_RUN=1               Check and print the command without deploying
set -euo pipefail

PROJECT_ID="${1:-}"
REGION="${2:-asia-south1}"
SERVICE="lexlegatum"
DEMO_MODE="${DEMO_MODE:-true}"
MIN_INSTANCES="${MIN_INSTANCES:-0}"
GEMINI_SECRET="${GEMINI_SECRET:-}"
LIVE_AI_ENABLED="${LIVE_AI_ENABLED:-false}"
GEMINI_DAILY_TOKEN_BUDGET="${GEMINI_DAILY_TOKEN_BUDGET:-150000}"
LIVE_AGENT_RUNS_PER_SESSION="${LIVE_AGENT_RUNS_PER_SESSION:-2}"
LIVE_CALLS_PER_SESSION="${LIVE_CALLS_PER_SESSION:-5}"
UPSTASH_REDIS_REST_URL="${UPSTASH_REDIS_REST_URL:-}"
REDIS_TOKEN_SECRET="${REDIS_TOKEN_SECRET:-}"
DRY_RUN="${DRY_RUN:-}"

fail() { echo "ERROR: $*" >&2; exit 1; }

[[ -n "$PROJECT_ID" ]] || fail "Usage: bash scripts/deploy_cloud_run.sh <project-id> [region]"
[[ "$LIVE_AI_ENABLED" == "true" || "$LIVE_AI_ENABLED" == "false" ]] || fail "LIVE_AI_ENABLED must be true or false."
for name in GEMINI_DAILY_TOKEN_BUDGET LIVE_AGENT_RUNS_PER_SESSION LIVE_CALLS_PER_SESSION; do
  [[ "${!name}" =~ ^[0-9]+$ ]] || fail "$name must be a whole number."
done
if [[ "$LIVE_AI_ENABLED" == "true" ]]; then
  [[ -n "$GEMINI_SECRET" ]] || fail "Live AI needs GEMINI_SECRET=<secret name>."
elif [[ -n "$GEMINI_SECRET" ]]; then
  fail "GEMINI_SECRET is set but live AI is off. Add LIVE_AI_ENABLED=true, or leave the key out."
fi
if [[ -n "$UPSTASH_REDIS_REST_URL$REDIS_TOKEN_SECRET" ]]; then
  [[ "$UPSTASH_REDIS_REST_URL" =~ ^https://[A-Za-z0-9./-]+$ && -n "$REDIS_TOKEN_SECRET" ]] ||
    fail "Redis needs both UPSTASH_REDIS_REST_URL=https://... and REDIS_TOKEN_SECRET=<secret name>."
fi
command -v gcloud >/dev/null || fail "gcloud is not installed."
cd "$(dirname "$0")/.."
for file in Dockerfile .dockerignore .gcloudignore app.py requirements-lock.txt; do
  [[ -f "$file" ]] || fail "$file is missing."
done

echo "Files to upload:"
FILES="$(gcloud meta list-files-for-upload .)"
echo "$FILES"
if grep -qE '(^|/)(\.env|notes/|logs/|secrets\.toml)' <<<"$FILES"; then
  fail "A private file would be uploaded. Check .gcloudignore."
fi

[[ -n "$(gcloud auth list --filter=status:ACTIVE --format='value(account)')" ]] || fail "Run: gcloud auth login"
if [[ "$(gcloud billing projects describe "$PROJECT_ID" --format='value(billingEnabled)')" != "True" ]]; then
  fail "Billing is off for this project. Turn it on at https://console.cloud.google.com/billing"
fi

ENV_VARS="DEMO_MODE=${DEMO_MODE},GEMINI_MODEL=gemini-3.8-flash,GEMINI_FALLBACK_MODEL=gemini-3.6-flash,LOG_LEVEL=INFO"
ENV_VARS+=",LIVE_AI_ENABLED=${LIVE_AI_ENABLED},GEMINI_DAILY_TOKEN_BUDGET=${GEMINI_DAILY_TOKEN_BUDGET}"
ENV_VARS+=",LIVE_AGENT_RUNS_PER_SESSION=${LIVE_AGENT_RUNS_PER_SESSION},LIVE_CALLS_PER_SESSION=${LIVE_CALLS_PER_SESSION}"
SECRETS=""
[[ -z "$GEMINI_SECRET" ]] || SECRETS="GEMINI_API_KEY=${GEMINI_SECRET}:latest"
if [[ -n "$REDIS_TOKEN_SECRET" ]]; then
  ENV_VARS+=",UPSTASH_REDIS_REST_URL=${UPSTASH_REDIS_REST_URL}"
  SECRETS+="${SECRETS:+,}UPSTASH_REDIS_REST_TOKEN=${REDIS_TOKEN_SECRET}:latest"
fi

# Do not lower --concurrency: every open Streamlit tab holds one connection, so 80 means about 80 open tabs.
# Keep --max-instances 1: without Redis each instance would count its own daily budget.
ARGS=(run deploy "$SERVICE" --source . --project "$PROJECT_ID" --region "$REGION"
  --allow-unauthenticated --port 8080 --memory 1Gi --cpu 1
  --min-instances "$MIN_INSTANCES" --max-instances 1 --concurrency 80
  --timeout 3600 --session-affinity --quiet
  --set-env-vars "$ENV_VARS")
# --clear-secrets removes a key left by an earlier live deployment.
if [[ -n "$SECRETS" ]]; then ARGS+=(--set-secrets "$SECRETS"); else ARGS+=(--clear-secrets); fi

if [[ -n "$DRY_RUN" ]]; then
  echo "Dry run. Would enable the Cloud Run, Cloud Build and Artifact Registry APIs, then run:"
  printf 'gcloud'; printf ' %q' "${ARGS[@]}"; echo
  exit 0
fi

gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com --project "$PROJECT_ID"
gcloud "${ARGS[@]}" || fail "Deployment failed. If the message mentions permissions for the build service account, \
grant it the 'Cloud Run Builder' role in IAM and run this again."

URL="$(gcloud run services describe "$SERVICE" --project "$PROJECT_ID" --region "$REGION" --format='value(status.url)')"
echo "Live at: $URL"
curl -fsS -m 60 "$URL/_stcore/health" && echo " - health check passed"
