// Cloudflare Worker that runs the Streamlit app in a Cloudflare Container.
//
// Every request (pages, and the WebSocket Streamlit keeps open) goes to ONE container instance, so all browser
// tabs share the same Streamlit caches. The container sleeps after SLEEP_AFTER without traffic and starts again on
// the next visit (cold start: the container plus Streamlit's start-up, roughly 10-30 seconds).
//
// Privacy: Cloudflare Access (set up in the dashboard, see README.md) stops anyone who is not on the allowed e-mail
// list before a request reaches this Worker. The app's own password stays as a second lock.
import { Container } from "@cloudflare/containers";

interface Env {
  APP: DurableObjectNamespace<App>;
  // Secrets (wrangler secret put ...). Either the whole secrets.toml text, or only the password.
  STREAMLIT_SECRETS_TOML?: string;
  APP_PASSWORD?: string;
  // Plain variable from wrangler.jsonc.
  SLEEP_AFTER?: string;
}

export class App extends Container<Env> {
  defaultPort = 8080;
  sleepAfter = "15m";

  constructor(ctx: DurableObjectState<{}>, env: Env) {
    super(ctx, env);
    if (env.SLEEP_AFTER) this.sleepAfter = env.SLEEP_AFTER;
    const vars: Record<string, string> = { PORT: "8080" };
    if (env.STREAMLIT_SECRETS_TOML) vars.STREAMLIT_SECRETS_TOML = env.STREAMLIT_SECRETS_TOML;
    if (env.APP_PASSWORD) vars.APP_PASSWORD = env.APP_PASSWORD;
    this.envVars = vars;
  }
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    return env.APP.getByName("main").fetch(request);
  },
} satisfies ExportedHandler<Env>;
