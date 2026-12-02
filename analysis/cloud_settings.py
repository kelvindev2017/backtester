"""Keep the app's saved settings in a private GitHub repository, so every device gets the same ones.

Each change of settings is one commit to a file in that repository, so its history is also the way back to older
settings. Set it up in the app's Secrets (see README, "Saved settings"):

    [settings_github]
    token = "github_pat_..."                    # fine-grained token: Contents read & write, that repository only
    repo = "kelvindev2017/backtester-settings"  # a PRIVATE repository (the app's own repository is public)
    branch = "main"                             # optional
    path = "settings/latest.txt"                # optional

What is stored is the same packed text the browser keeps (analysis/settings_store.py).
"""

import base64
import json
from datetime import datetime, timezone
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

API = "https://api.github.com"
DEFAULT_BRANCH = "main"
DEFAULT_PATH = "settings/latest.txt"
KEEP_DAYS = 60  # days offered to go back to


class CloudSettings:
    def __init__(self, token, repo, branch=DEFAULT_BRANCH, path=DEFAULT_PATH, opener=None):
        self.token, self.repo, self.branch, self.path = token, repo, branch or DEFAULT_BRANCH, path or DEFAULT_PATH
        self._open = opener
        self._sha = None  # the file's blob sha as last read or written; GitHub needs it to replace the file
        self.last_commit = None

    @classmethod
    def from_secrets(cls, secrets):
        """A store from the app's ``[settings_github]`` secrets, or None when they are not filled in."""

        try:
            section = dict(secrets.get("settings_github", {}) or {})
        except Exception:
            return None
        token, repo = str(section.get("token", "")).strip(), str(section.get("repo", "")).strip()
        if not token or "/" not in repo:
            return None
        return cls(token, repo, str(section.get("branch", "")).strip(), str(section.get("path", "")).strip())

    def _call(self, method, url, body=None):
        request = Request(url if url.startswith("http") else API + url, method=method,
                          data=None if body is None else json.dumps(body).encode("utf-8"),
                          headers={"Authorization": f"Bearer {self.token}", "Accept": "application/vnd.github+json",
                                   "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "backtester-settings"})
        with (self._open or urlopen)(request, timeout=15) as answer:
            return json.loads(answer.read().decode("utf-8") or "null")

    def _contents_url(self, ref=None):
        return f"/repos/{self.repo}/contents/{quote(self.path)}?ref={quote(ref or self.branch)}"

    def load(self, ref=None):
        """(text, saved at as UTC datetime or None) of the saved settings; ("", None) when nothing is saved yet."""

        try:
            answer = self._call("GET", self._contents_url(ref))
        except HTTPError as error:
            if error.code == 404:
                return "", None
            raise
        if ref is None:
            self._sha = answer.get("sha")
        return base64.b64decode(answer.get("content", "")).decode("ascii"), None

    def save(self, text, now=None):
        """Commit the settings to the file. Returns the UTC time saved."""

        now = now or datetime.now(timezone.utc)
        body = {"message": f"Settings saved {now:%Y-%m-%d %H:%M} UTC", "branch": self.branch,
                "content": base64.b64encode(text.encode("ascii")).decode("ascii")}
        if self._sha is None:
            self.load()
        if self._sha:
            body["sha"] = self._sha
        try:
            answer = self._call("PUT", f"/repos/{self.repo}/contents/{quote(self.path)}", body)
        except HTTPError as error:
            if error.code not in (409, 422):
                raise
            # Saved from another device meanwhile: take the file's current sha and write over it.
            self.load()
            body["sha"] = self._sha
            answer = self._call("PUT", f"/repos/{self.repo}/contents/{quote(self.path)}", body)
        self._sha = (answer.get("content") or {}).get("sha")
        self.last_commit = (answer.get("commit") or {}).get("sha")
        return now

    def daily_copies(self):
        """[(day YYYY-MM-DD, commit sha)] newest first: the last save of each day, for the last KEEP_DAYS days."""

        commits = []
        for page in range(1, 6):
            batch = self._call("GET", f"/repos/{self.repo}/commits?sha={quote(self.branch)}&path={quote(self.path)}"
                                      f"&per_page=100&page={page}") or []
            commits += batch
            if len(batch) < 100:
                break
        days = {}
        for commit in commits:
            day = str(commit["commit"]["committer"]["date"])[:10]
            days.setdefault(day, commit["sha"])  # newest first, so the first one seen is the day's last save
        return sorted(days.items(), reverse=True)[:KEEP_DAYS]

    def load_daily(self, sha):
        return self.load(ref=sha)
