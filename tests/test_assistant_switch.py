"""ASSISTANT_ENABLED switch: with 0 the tool runs without the assistant (no chat, no call to a model); with the assistant on but
unreachable the state is "offline", not "disabled"."""
import pytest


@pytest.fixture()
def client():
    from web_ui import app as webapp
    webapp.app.config["TESTING"] = True
    return webapp.app.test_client()


@pytest.mark.parametrize("value", ["0", "false", "OFF", "no", "none"])
def test_values_that_switch_it_off(monkeypatch, value):
    from assistant import client as c
    monkeypatch.setenv("ASSISTANT_ENABLED", value)
    assert c.assistant_enabled() is False
    st = c.get_status()
    assert st["mode"] == "disabled" and st["enabled"] is False
    assert c.make_client() is None


def test_backend_none_switches_off(monkeypatch):
    from assistant import client as c
    monkeypatch.delenv("ASSISTANT_ENABLED", raising=False)
    monkeypatch.setenv("ASSISTANT_BACKEND", "none")
    assert c.get_status()["mode"] == "disabled"


def test_on_but_unreachable_is_offline_not_disabled(monkeypatch):
    from assistant import client as c
    monkeypatch.delenv("ASSISTANT_ENABLED", raising=False)
    monkeypatch.setenv("ASSISTANT_BACKEND", "ollama")
    monkeypatch.setenv("OLLAMA_HOST_URL", "http://127.0.0.1:9")     # no server
    st = c.get_status()
    assert st["mode"] == "offline" and st["enabled"] is True
    assert "unreachable" in st["reason"]


def test_chat_off_calls_no_model(client, monkeypatch):
    monkeypatch.setenv("ASSISTANT_ENABLED", "0")
    r = client.post("/api/assistant/chat?stream=0", json={"message": "hello"})
    ev = r.get_json()["events"]
    assert any(e["type"] == "offline" and "switched off" in e["text"] for e in ev)
    assert not any(e["type"] in ("text", "tool_call") for e in ev)


def test_pages_without_chat_and_menu_entries(client, monkeypatch):
    monkeypatch.setenv("ASSISTANT_ENABLED", "0")
    for path in ("/", "/guided", "/catalog", "/control", "/evidence", "/machines"):
        r = client.get(path)
        assert r.status_code == 200, path
        html = r.get_data(as_text=True)
        assert "aside.assistant, .ai-only" in html, path       # style that hides the chats
        assert '<a class="sn-link" href="/copilot"' not in html, path
    r = client.get("/copilot")
    assert r.status_code == 200 and "switched off" in r.get_data(as_text=True)


def test_with_assistant_on_the_chats_are_there(client, monkeypatch):
    monkeypatch.delenv("ASSISTANT_ENABLED", raising=False)
    html = client.get("/guided").get_data(as_text=True)
    assert '<a class="sn-link" href="/copilot"' in html
    assert "aside.assistant, .ai-only" not in html


def test_off_state_does_not_break_the_recommender(client, monkeypatch):
    monkeypatch.setenv("ASSISTANT_ENABLED", "0")
    r = client.get("/api/modalities")
    assert r.status_code == 200
    assert client.get("/api/assistant/status").get_json()["mode"] == "disabled"
