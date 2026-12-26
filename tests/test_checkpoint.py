from pathlib import Path

from pramaan.checkpoint import Checkpoint


class FakeApi:
    def __init__(self, remote: dict[str, str] | None = None, fail_upload: bool = False):
        self.remote = remote or {}
        self.uploads = []
        self.fail_upload = fail_upload
        self.created = []

    def whoami(self, token=None):
        return {"name": "someone"}

    def create_repo(self, repo_id, **kw):
        self.created.append((repo_id, kw["private"]))

    def list_repo_files(self, repo_id, **kw):
        return list(self.remote) + ["README.md", "sub/x.jsonl"]

    def hf_hub_download(self, repo_id, name, **kw):
        return self._cache_dir / name

    def upload_folder(self, **kw):
        if self.fail_upload:
            raise RuntimeError("network down")
        self.uploads.append(kw)


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_disabled_without_token(tmp_path, monkeypatch):
    monkeypatch.delenv("HF_WRITE_TOKEN", raising=False)
    cp = Checkpoint(tmp_path, api=FakeApi())
    assert not cp.enabled
    assert cp.pull() == []
    assert cp.push() is False
    assert cp.tick(100) is False


def test_tick_uploads_every_n_items_and_after_a_quiet_spell(tmp_path):
    api, clock = FakeApi(), Clock()
    cp = Checkpoint(tmp_path, every=3, max_seconds=60, token="t", api=api, clock=clock)
    assert [cp.tick() for _ in range(6)] == [False, False, True, False, False, True]
    clock.t = 61
    assert cp.tick() is True
    assert len(api.uploads) == 3
    assert api.uploads[0]["repo_id"] == "someone/pramaan-results"
    assert api.uploads[0]["repo_type"] == "dataset"
    assert api.created == [("someone/pramaan-results", True)]


def test_upload_failure_is_reported_not_raised(tmp_path, capsys):
    cp = Checkpoint(tmp_path, token="t", api=FakeApi(fail_upload=True))
    assert cp.push("x") is False
    assert "upload failed" in capsys.readouterr().out


def test_pull_keeps_local_files_and_skips_other_kinds(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "cards.jsonl").write_text("remote\n")
    (cache / "answers.jsonl").write_text("remote\n")
    api = FakeApi({"cards.jsonl": "", "answers.jsonl": ""})
    api._cache_dir = cache
    results = tmp_path / "results"
    results.mkdir()
    (results / "answers.jsonl").write_text("local\n")
    monkeypatch.setenv("CHECKPOINT_REPO", "me/elsewhere")
    cp = Checkpoint(results, token="t", api=api)
    assert cp.pull() == ["cards.jsonl"]
    assert (results / "cards.jsonl").read_text() == "remote\n"
    assert (results / "answers.jsonl").read_text() == "local\n"
    assert not (results / "README.md").exists()
    assert api.created == [("me/elsewhere", True)]
