"""Check a disposable Compose project with its own PostgreSQL volume."""
import json
import os
import secrets
import subprocess
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
PROJECT = "leaf-check-" + secrets.token_hex(6)
ENV = dict(os.environ, API_PORT="0", ADMIN_USERNAME="test", ADMIN_PASSWORD=secrets.token_urlsafe(),
           JWT_SECRET=secrets.token_urlsafe(), POSTGRES_PASSWORD=secrets.token_urlsafe(),
           POSTGRES_DB="test", POSTGRES_USER="tester")


def compose(*args, capture=False):
    return subprocess.run(
        ["docker", "compose", "-f", "compose.yaml", "-p", PROJECT, *args],
        cwd=ROOT, env=ENV, check=True, text=True, stdout=subprocess.PIPE if capture else None,
    ).stdout


def start():
    compose("up", "-d", "--wait")
    address = compose("port", "api", "8000", capture=True).strip()
    return f"http://{address}"


def call(base, path, method="GET", token=None, body=None, expected=200):
    req = Request(base + path, method=method)
    if token:
        req.add_header("Authorization", "Bearer " + token)
    if body:
        req.add_header("Content-Type", "application/json")
        req.data = json.dumps(body).encode()
    try:
        with urlopen(req, timeout=15) as response:
            status, data = response.status, json.load(response)
    except HTTPError as exc:
        status, data = exc.code, json.load(exc)
    if status != expected:
        raise AssertionError(f"{method} {path}: HTTP {status}, ожидали {expected}")
    return data


def photo(base):
    output = subprocess.check_output(
        ["curl", "-fsS", "--max-time", "20", "-F", "file=@examples/leaf.jpg", base + "/forward"],
        cwd=ROOT,
    )
    row = json.loads(output)
    assert row["condition"] == "Apple scab" and abs(row["confidence"] - 0.6899441) < 1e-4
    return row


def check():
    compose("build", "--quiet", "api")
    base = start()
    assert compose("exec", "-T", "api", "id", "-u", capture=True).strip() != "0"
    compose("exec", "-T", "api", "alembic", "check")
    login = {"username": ENV["ADMIN_USERNAME"], "password": ENV["ADMIN_PASSWORD"]}
    token = call(base, "/auth/login", "POST", body=login)["access_token"]
    assert call(base, "/history", token=token) == []
    rows = [photo(base) for _ in range(4)]
    url = "/history?plant=Apple&limit=2&offset="
    pages = call(base, url + "0", token=token) + call(base, url + "2", token=token)
    assert pages == rows[::-1]
    path = f"/history/{rows[0]['id']}"
    call(base, path, "DELETE", expected=401)
    call(base, "/history", "DELETE", token="invalid", expected=401)
    assert call(base, "/history", token=token) == rows[::-1]
    assert call(base, path, "DELETE", token=token) == {"deleted": 1}
    compose("down")
    base = start()
    call(base, path, token=token, expected=404)
    assert call(base, "/history", token=token) == list(reversed(rows[1:]))
    print("OK. После пересоздания контейнеров три записи остались, удаленная не вернулась.")


if __name__ == "__main__":
    try:
        check()
    finally:
        # Only the randomly named project above owns these resources.
        compose("down", "--volumes", "--rmi", "local")
