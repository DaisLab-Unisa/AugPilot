"""Interface sections (/copilot, /guided, /control, /catalog), home, shared navigation and /api/catalog_info."""
import json

import pytest

# web_ui.app is imported inside the fixtures, not at collection time: it registers the real blueprints and
# would alter the global state seen by the assistant tests that run earlier.


@pytest.fixture()
def client():
    from web_ui import app as webapp
    webapp.app.config["TESTING"] = True
    return webapp.app.test_client()


@pytest.fixture()
def pages_bp():
    from web_ui import pages_bp as mod
    return mod


def test_tour_si_mostra_una_sola_volta_per_copia(client, tmp_path, monkeypatch):
    from web_ui import app as webapp
    monkeypatch.setattr(webapp, "TOUR_FLAG", tmp_path / ".tour_seen")
    assert client.get("/api/tour").get_json() == {"seen": False}      # new copy: the tour starts
    assert client.post("/api/tour").get_json() == {"seen": True}      # written on the first start
    assert (tmp_path / ".tour_seen").exists()
    assert client.get("/api/tour").get_json() == {"seen": True}       # later openings: already skipped


@pytest.mark.parametrize("path", ["/", "/copilot", "/guided", "/control", "/catalog", "/machines"])
def test_pagine_rispondono_200_con_navigazione(client, path):
    r = client.get(path)
    assert r.status_code == 200
    html = r.get_data(as_text=True)
    assert 'class="sitenav"' in html
    for href in ("/copilot", "/guided", "/catalog", "/evidence", "/control"):
        assert f'href="{href}"' in html
    for href in ("/machines", "/classic", "/assistant", "/challenge"):      # no menu entry (Machines is inside the Control room)
        assert f'class="sn-link" href="{href}"' not in html


def test_barra_ha_pulsante_tema_e_guida(client):
    html = client.get("/").get_data(as_text=True)
    assert "site/theme.js" in html and "site/tour.js" in html


def test_challenge_rimossa(client):
    assert client.get("/challenge").status_code == 404
    assert client.get("/api/challenge/datasets").status_code == 404


@pytest.mark.parametrize("path", ["/copilot", "/guided", "/control", "/catalog"])
def test_pagina_corrente_evidenziata(client, path):
    html = client.get(path).get_data(as_text=True)
    assert f'href="{path}" aria-current="page"' in html


def test_home_ha_due_percorsi_contenuto_e_stato(client):
    html = client.get("/").get_data(as_text=True)
    for testo in ("Two ways to begin", "AI assistant", "Guided path", "What the tool contains", "Status"):
        assert testo in html
    for tolto in ("I just want to explore", "Overview", "Classic dashboard", "Challenge"):
        assert tolto not in html


def test_vecchi_indirizzi_rimandano(client):
    for n, dest in {1: "/copilot", 2: "/guided", 4: "/control", 5: "/catalog"}.items():
        r = client.get(f"/design/{n}")
        assert r.status_code == 302 and r.headers["Location"].endswith(dest)
    assert client.get("/design/3").status_code == 404


def test_catalog_info_modalita_sconosciuta(client):
    assert client.get("/api/catalog_info/xyz").status_code == 404


def test_catalog_info_file_mancanti_non_da_errore(client, pages_bp, tmp_path, monkeypatch):
    monkeypatch.setattr(pages_bp, "CATALOG_INFO_DIR", tmp_path / "does_not_exist")
    for mod in ("tabular", "ts", "graph"):
        r = client.get(f"/api/catalog_info/{mod}")
        assert r.status_code == 200
        assert r.get_json() == {"algorithms": {}, "datasets": {}}


def test_catalog_info_legge_e_tollera_incompleti(client, pages_bp, tmp_path, monkeypatch):
    monkeypatch.setattr(pages_bp, "CATALOG_INFO_DIR", tmp_path)
    (tmp_path / "algorithms_ts.json").write_text(json.dumps({"timegan": {"what": "x", "verified": False}, "broken": 5}), encoding="utf-8")
    (tmp_path / "datasets_ts.json").write_text("{not json", encoding="utf-8")
    j = client.get("/api/catalog_info/ts").get_json()
    assert j["algorithms"] == {"timegan": {"what": "x", "verified": False}}
    assert j["datasets"] == {}
    assert j["warnings"]


@pytest.mark.parametrize("path,target", [("/classic", "/"), ("/assistant", "/copilot")])
def test_removed_pages_redirect(client, path, target):
    r = client.get(path)
    assert r.status_code == 302 and r.headers["Location"].endswith(target)
