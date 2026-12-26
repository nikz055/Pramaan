"""Save results to a private Hugging Face dataset while a run is going.

A Kaggle session can stop without warning, and its files go with it. With
HF_WRITE_TOKEN set, the run uploads results/ every so often and fetches it
back at the start of the next run, so a stopped session costs minutes of work,
not hours.

The dataset is CHECKPOINT_REPO if set, else <your user>/pramaan-results,
created private. Without HF_WRITE_TOKEN nothing here does anything. Every
failure is printed and ignored: saving progress must never stop the run.
"""
from __future__ import annotations

import os
import shutil
import time
from pathlib import Path

SUFFIXES = {".jsonl", ".json", ".txt"}
PATTERNS = [f"*{s}" for s in sorted(SUFFIXES)]


def _say(message: str) -> None:
    print(f"checkpoint: {message}"[:300], flush=True)


class Checkpoint:
    def __init__(self, folder: Path | str = "results", every: int = 25, max_seconds: float = 600,
                 token: str | None = None, api=None, clock=time.monotonic):
        self.folder = Path(folder)
        self.every = every
        self.max_seconds = max_seconds
        self.token = token if token is not None else (os.environ.get("HF_WRITE_TOKEN") or None)
        self.enabled = bool(self.token)
        self.clock = clock
        self._api = api
        self._repo: str | None = None
        self._since = 0
        self._last = clock()

    def _connect(self):
        if self._api is None:
            from huggingface_hub import HfApi
            self._api = HfApi()
        if self._repo is None:
            self._repo = os.environ.get("CHECKPOINT_REPO") or \
                f"{self._api.whoami(token=self.token)['name']}/pramaan-results"
            try:
                self._api.create_repo(self._repo, repo_type="dataset", private=True, exist_ok=True,
                                      token=self.token)
            except Exception as exc:  # a token scoped to one repo may not be allowed to create
                _say(f"could not create {self._repo} ({type(exc).__name__}), using it as it is")
        return self._api, self._repo

    def pull(self) -> list[str]:
        """Copy saved files into the folder, except ones already there and non-empty."""
        if not self.enabled:
            return []
        fetched = []
        try:
            api, repo = self._connect()
            names = [n for n in api.list_repo_files(repo, repo_type="dataset", token=self.token)
                     if "/" not in n and Path(n).suffix in SUFFIXES]
            self.folder.mkdir(parents=True, exist_ok=True)
            for name in names:
                local = self.folder / name
                if local.exists() and local.stat().st_size > 0:
                    continue
                cached = api.hf_hub_download(repo, name, repo_type="dataset", token=self.token)
                shutil.copyfile(cached, local)
                fetched.append(name)
            _say(f"fetched {len(fetched)} file(s) from {repo}: {', '.join(fetched) or 'none needed'}")
        except Exception as exc:
            _say(f"fetch failed ({type(exc).__name__}: {exc})")
        return fetched

    def push(self, message: str = "checkpoint") -> bool:
        """Upload every result file in the folder as one commit."""
        self._since, self._last = 0, self.clock()
        if not self.enabled or not self.folder.exists():
            return False
        try:
            api, repo = self._connect()
            api.upload_folder(folder_path=str(self.folder), repo_id=repo, repo_type="dataset",
                              allow_patterns=PATTERNS, commit_message=message, token=self.token)
            return True
        except Exception as exc:
            _say(f"upload failed ({type(exc).__name__}: {exc})")
            return False

    def tick(self, n: int = 1, message: str = "checkpoint") -> bool:
        """Count finished items; upload after `every` of them or `max_seconds`."""
        self._since += n
        if self._since >= self.every or self.clock() - self._last >= self.max_seconds:
            return self.push(message)
        return False
