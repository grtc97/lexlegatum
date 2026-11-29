#!/usr/bin/env bash
# Deploy LexLegatum to Google Cloud Run from this folder.
#
#   bash scripts/deploy_cloud_run.sh <project-id> [region]
#
# Optional settings (environment variables):
#   DEMO_MODE=true          Start in Demo mode (default true)
#   GEMINI_SECRET=<name>    Secret Manager secret holding the Gemini key (default: no key, Demo mode only)
#   MIN_INSTANCES=0         1 avoids the cold start but costs more
#   DRY_RUN=1               Check and print the command without deploying
set -euo pipefail

PROJECT_ID="${1:-}"
REGION="${2:-asia-south1}"
SERVICE="lexlegatum"
DEMO_MODE="${DEMO_MODE:-true}"
MIN_INSTANCES="${MIN_INSTANCES:-0}"
GEMINI_SECRET="${GEMINI_SECRET:-}"
DRY_RUN="${DRY_RUN:-}"

fail() { echo "ERROR: $*" >&2; exit 1; }

[[ -n "$PROJECT_ID" ]] || fail "Usage: bash scripts/deploy_cloud_run.sh <project-id> [region]"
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

ARGS=(run deploy "$SERVICE" --source . --project "$PROJECT_ID" --region "$REGION"
  --allow-unauthenticated --port 8080 --memory 1Gi --cpu 1
  --min-instances "$MIN_INSTANCES" --max-instances 1 --concurrency 80
  --timeout 3600 --session-affinity --quiet
  --set-env-vars "DEMO_MODE=${DEMO_MODE},BANK_RATE=5.75,GEMINI_MODEL=gemini-3.8-flash,GEMINI_FALLBACK_MODEL=gemini-3.6-flash,LOG_LEVEL=INFO")
[[ -z "$GEMINI_SECRET" ]] || ARGS+=(--set-secrets "GEMINI_API_KEY=${GEMINI_SECRET}:latest")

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
