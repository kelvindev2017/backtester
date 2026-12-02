#!/bin/sh
# Starts Streamlit inside the container.
#
# Streamlit reads its secrets from .streamlit/secrets.toml, so this writes that file from the environment:
#   STREAMLIT_SECRETS_TOML  the whole secrets.toml text (same text as the Streamlit Cloud "Secrets" box), or
#   APP_PASSWORD            just the app password, when STREAMLIT_SECRETS_TOML is not set.
# Values never land in the image; Cloudflare passes them in at start-up from the Worker's secrets.
set -e

mkdir -p .streamlit
if [ -n "$STREAMLIT_SECRETS_TOML" ]; then
    printf '%s\n' "$STREAMLIT_SECRETS_TOML" > .streamlit/secrets.toml
elif [ -n "$APP_PASSWORD" ]; then
    python - <<'PY'
import json, os
with open(".streamlit/secrets.toml", "w") as f:
    f.write("password = " + json.dumps(os.environ["APP_PASSWORD"]) + "\n")
PY
fi
[ -f .streamlit/secrets.toml ] && chmod 600 .streamlit/secrets.toml

exec streamlit run App.py \
    --server.port="${PORT:-8080}" \
    --server.address=0.0.0.0 \
    --server.headless=true \
    --browser.gatherUsageStats=false \
    --client.toolbarMode=minimal
