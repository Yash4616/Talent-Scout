"""Settings loading."""

from talent_scout.config import Settings


def test_blank_env_lines_keep_defaults(tmp_path, monkeypatch):
    # .env.example ships `PRIMARY_MODEL=` blank; copying it must not erase the default model
    env = tmp_path / ".env"
    env.write_text("PRIMARY_MODEL=\nEXTRACTION_MODEL=\nGROQ_API_KEY=x\n", encoding="utf-8")
    monkeypatch.delenv("PRIMARY_MODEL", raising=False)
    monkeypatch.delenv("EXTRACTION_MODEL", raising=False)
    s = Settings(_env_file=env)
    defaults = Settings(_env_file=None)
    assert s.primary_model == defaults.primary_model != ""
    assert s.extraction_model == defaults.extraction_model != ""
    assert s.groq_api_key == "x"
