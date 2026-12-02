# Hosting the app on Cloudflare (private)

The app runs as a **Cloudflare Container** (the Docker image from `../Dockerfile`) behind a small Worker
(`src/index.ts`). **Cloudflare Access** asks for a one-time code sent to an allowed e-mail address before anyone
reaches the app; the app's own password stays as a second lock.

- One container instance, shared by every browser tab (so Streamlit's caches are shared).
- It sleeps after 15 minutes without traffic (`SLEEP_AFTER` in `wrangler.jsonc`) and starts again on the next
  visit. A cold start shows the password box after roughly 5-10 seconds; the first tab then loads its data as usual.
- Disk is wiped when it sleeps. That is fine: the app keeps nothing on disk (guidance/foreign-results logs come
  from the `data-log` branch, saved settings from their own store).
- Instance type `standard-2` (1 vCPU, 6 GiB). `standard-1` (1/2 vCPU, 4 GiB) is cheaper but makes the optimizer slower.

## Cost (Cloudflare list prices, Nov 2026)

Workers Paid plan **$5/month**, which includes 25 GiB-hours memory, 375 vCPU-minutes and 200 GB-hours disk.
Beyond that: $0.0000025 per GiB-second, $0.000020 per vCPU-second (active use only), $0.00000007 per GB-second.

| Use | Awake hours/month | Estimate |
|---|---|---|
| ~2 h a day (sleeps when idle) | ~60 | about **$8-9/month** in total |
| ~5 h a day | ~150 | about $14-16/month |
| Never sleeps (24/7) | 730 | about $45-50/month |

Cloudflare Access (Zero Trust Free plan, up to 50 users) costs nothing. A custom domain is optional
(~$10/year); the free `*.workers.dev` address works with Access.

## One-time setup

1. **Cloudflare account** at https://dash.cloudflare.com, then **Workers & Pages > Plans > Workers Paid** ($5/month;
   Containers need it).
2. **Zero Trust**: open **Zero Trust** in the dashboard, choose a team name, pick the **Free** plan.
   Under **Settings > Authentication**, make sure **One-time PIN** is listed as a login method.
3. **API token for GitHub deploys**: **My Profile > API Tokens > Create Token > "Edit Cloudflare Workers"**
   template. Copy the token. Copy your **Account ID** (dashboard home, right side).
4. **GitHub secrets** (repository **Settings > Secrets and variables > Actions**):
   `CLOUDFLARE_API_TOKEN` and `CLOUDFLARE_ACCOUNT_ID`. From then on, every push to `main` deploys
   (`.github/workflows/deploy_cloudflare.yml`); run the workflow once by hand from the **Actions** tab.
5. **App secrets** (once, from a computer with Node.js, in this folder):
   ```bash
   npm ci
   npx wrangler login
   npx wrangler secret put STREAMLIT_SECRETS_TOML < ../.streamlit/secrets.toml
   ```
   This stores the whole `secrets.toml` (the same text as the Streamlit Cloud **Secrets** box: `password`,
   `SEC_USER_AGENT`, and any later keys such as the saved-settings GitHub token) as an encrypted Worker secret.
   Alternatively paste it in the dashboard: **Workers & Pages > backtester > Settings > Variables and Secrets >
   Add > Secret**, name `STREAMLIT_SECRETS_TOML`. With only a password, a secret named `APP_PASSWORD` is enough.
   After changing a secret, redeploy (re-run the workflow) so the container restarts with it.
6. **Make it private**: **Workers & Pages > backtester > Settings > Domains & Routes**, on the `workers.dev` row
   turn on **Cloudflare Access**. Then in **Zero Trust > Access > Applications** open the new application and
   set its policy to **Allow**, **Include > Emails** = your e-mail address(es). Open the URL in a private window to
   check that it asks for an e-mail code first.

The app is then at `https://backtester.<your-subdomain>.workers.dev`. Streamlit Community Cloud keeps working
until you delete the app there.

## Running the image anywhere else

```bash
docker build -t backtester .
docker run -p 8080:8080 -e APP_PASSWORD=... backtester   # or -e STREAMLIT_SECRETS_TOML="$(cat .streamlit/secrets.toml)"
```
