"""Unit tests for GUI model switcher (/api/profiles and /switch-model)."""
import http.client
import json
import tempfile
import threading
import unittest
from pathlib import Path

from serve import server


class FakeEngine:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


class FakeTokenizer:
    def encode(self, s, **_kw):
        return [1]

    def decode(self, ids):
        return ""


class FakeTemplate:
    def render(self, *a, **kw):
        return ""


class TestModelSwitchHelpers(unittest.TestCase):
    def test_list_and_resolve_profiles(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "gyro-l-256k.json").write_text(json.dumps({"exe": "strata", "args": [], "model_name": "gyro-l"}))
            (root / "gyro-m-256k.json").write_text(json.dumps({"exe": "strata", "args": [], "model_name": "gyro-m"}))
            (root / "gyro-m-256k.tune.json").write_text(json.dumps({"exe": "strata", "args": []}))
            (root / "not-a-config.json").write_text(json.dumps({"foo": "bar"}))
            (root / "broken.json").write_text("{bad json")

            active = root / "gyro-l-256k.json"
            profs = server.list_launch_profiles(active)
            self.assertEqual([p["name"] for p in profs], ["gyro-l-256k", "gyro-m-256k"])
            self.assertTrue(profs[0]["active"])
            self.assertFalse(profs[1]["active"])
            self.assertEqual(profs[1]["model"], "gyro-m")

            self.assertEqual(server.resolve_launch_profile(active, "gyro-m-256k"), (root / "gyro-m-256k.json").resolve())
            self.assertIsNone(server.resolve_launch_profile(active, "gyro-m-256k.tune"))
            self.assertIsNone(server.resolve_launch_profile(active, "../etc/passwd"))
            self.assertIsNone(server.resolve_launch_profile(active, "sub/dir"))
            self.assertIsNone(server.resolve_launch_profile(active, "not-a-config"))
            self.assertIsNone(server.resolve_launch_profile(active, "missing"))

    def test_argv_with_config(self):
        self.assertEqual(
            server.argv_with_config(["--engine", "strata", "--config", "/a.json", "--port", "18931"], "/b.json"),
            ["--engine", "strata", "--config", "/b.json", "--port", "18931"],
        )
        self.assertEqual(
            server.argv_with_config(["--engine", "strata", "--config=/a.json"], "/b.json"),
            ["--engine", "strata", "--config=/b.json"],
        )
        self.assertEqual(
            server.argv_with_config(["--engine", "strata"], "/b.json"),
            ["--engine", "strata", "--config", "/b.json"],
        )


class TestModelSwitchHTTP(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.root = Path(self.td.name)
        self.cfg_l = self.root / "gyro-l-256k.json"
        self.cfg_m = self.root / "gyro-m-256k.json"
        self.cfg_l.write_text(json.dumps({"exe": "strata", "args": [], "model_name": "gyro-l"}))
        self.cfg_m.write_text(json.dumps({"exe": "strata", "args": [], "model_name": "gyro-m"}))

        self.svc = server.Service(FakeEngine(), FakeTokenizer(), FakeTemplate(), model_name="gyro-l")
        self.svc.config_path = self.cfg_l
        self.svc.api_key = "secret-key"
        self.unload_result = "unloaded"
        self.svc.unload = lambda: self.unload_result

        self.httpd = server.ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(self.svc))
        self.port = self.httpd.server_address[1]
        self.thr = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thr.start()

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.td.cleanup()

    def _req(self, method, path, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        h = dict(headers or {})
        if body is not None:
            h.setdefault("Content-Type", "application/json")
        conn.request(method, path, body=body, headers=h)
        resp = conn.getresponse()
        raw = resp.read()
        conn.close()
        return resp.status, json.loads(raw.decode("utf-8"))

    def test_profiles_and_switch_flow(self):
        auth = {"Authorization": "Bearer secret-key"}
        own = {**auth, "Origin": f"http://127.0.0.1:{self.port}", "Host": f"127.0.0.1:{self.port}"}

        # Unauthorized rejected
        st, _ = self._req("GET", "/api/profiles")
        self.assertEqual(st, 401)

        # Authorized GET /api/profiles
        st, data = self._req("GET", "/api/profiles", headers=auth)
        self.assertEqual(st, 200)
        self.assertEqual(data["active"], "gyro-l-256k")
        self.assertEqual([p["name"] for p in data["profiles"]], ["gyro-l-256k", "gyro-m-256k"])

        # Foreign origin rejected
        st, _ = self._req("POST", "/switch-model", body=json.dumps({"profile": "gyro-m-256k"}),
                          headers={**auth, "Origin": "https://evil.example"})
        self.assertEqual(st, 403)

        # Unknown profile -> 404
        st, _ = self._req("POST", "/switch-model", body=json.dumps({"profile": "nope"}), headers=own)
        self.assertEqual(st, 404)

        # Unchanged profile -> 200 unchanged, does not trigger switch
        st, data = self._req("POST", "/switch-model", body=json.dumps({"profile": "gyro-l-256k"}), headers=own)
        self.assertEqual(st, 200)
        self.assertEqual(data["status"], "unchanged")
        self.assertIsNone(self.svc.switch_target)

        # Busy -> 409
        self.unload_result = "busy"
        st, data = self._req("POST", "/switch-model", body=json.dumps({"profile": "gyro-m-256k"}), headers=own)
        self.assertEqual(st, 409)
        self.assertEqual(data["status"], "busy")
        self.assertIsNone(self.svc.switch_target)

        # Success -> 200 switching & sets switch_target + _switch_ev
        self.unload_result = "unloaded"
        st, data = self._req("POST", "/switch-model", body=json.dumps({"profile": "gyro-m-256k"}), headers=own)
        self.assertEqual(st, 200)
        self.assertEqual(data["status"], "switching")
        self.assertEqual(self.svc.switch_target, self.cfg_m.resolve())
        self.assertTrue(self.svc._switch_ev.is_set())


if __name__ == "__main__":
    unittest.main()
