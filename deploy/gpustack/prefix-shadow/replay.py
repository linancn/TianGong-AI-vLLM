"""Loopback-only synthetic integration test, inside the pinned GPUStack image."""

import collections
import glob
import http.client
import http.server
import json
import pathlib
import socket
import statistics
import subprocess
import threading
import time
import urllib.request

ROOT = pathlib.Path("/lab")
TYPE = "type.googleapis.com/"
ROUTE = "ai-route-route-shadow.internal"
NAMES = ["mock-" + letter for letter in "abcde"]
LARGE_SAMPLES = 12


def wasm(name, file, config):
    if not file.startswith("/"):
        (file,) = glob.glob(
            "/usr/local/lib/python*/dist-packages/gpustack_higress_plugins/plugins/"
            + file
            + "/*/plugin.wasm"
        )
    return {
        "name": name,
        "typed_config": {
            "@type": TYPE + "envoy.extensions.filters.http.wasm.v3.Wasm",
            "config": {
                "name": name,
                "root_id": name,
                "vm_config": {
                    "vm_id": name,
                    "runtime": "envoy.wasm.runtime.v8",
                    "code": {"local": {"filename": file}},
                },
                "configuration": {
                    "@type": TYPE + "google.protobuf.StringValue",
                    "value": json.dumps(config),
                },
            },
        },
    }


def addr(port):
    return {"socket_address": {"address": "127.0.0.1", "port_value": port}}


def bootstrap(rows, shadow, shared=False):
    candidates = [
        {"cluster": name, "targetId": str(i + 1), "kind": "instance"}
        for i, name in enumerate(NAMES)
    ]
    mappers = {x["targetId"]: {"*": x["cluster"]} for x in candidates}
    filters = [
        wasm(
            "publisher",
            "gpustack-lb",
            {"mode": "context", "candidates": candidates, "modelMappers": mappers},
        ),
        wasm(
            "session",
            "gpustack-lb-session-affinity",
            {"weight": 1, "sessionKeys": [{"header": "session-id"}]},
        ),
        wasm("load", "gpustack-lb-least-load", {"enabled": True, "weight": 1.5}),
        wasm("finisher", "gpustack-lb", {"mode": "finisher"}),
    ]
    if rows is not None:
        filters.insert(1, wasm("fixture", "/lab/replay-only.wasm", rows))
    if shadow:
        filters.append(
            wasm(
                "shadow",
                "/lab/shadow.wasm",
                {"route": ROUTE, "gap": 3, "ceiling": 14, "shared": shared},
            )
        )
    filters.append(
        {
            "name": "envoy.filters.http.router",
            "typed_config": {"@type": TYPE + "envoy.extensions.filters.http.router.v3.Router"},
        }
    )
    route = {
        "name": ROUTE,
        "match": {"prefix": "/"},
        "route": {"cluster_header": "x-higress-target-cluster"},
    }
    hcm = {
        "name": "envoy.filters.network.http_connection_manager",
        "typed_config": {
            "@type": TYPE
            + "envoy.extensions.filters.network.http_connection_manager.v3.HttpConnectionManager",
            "stat_prefix": "lab",
            "route_config": {
                "name": "lab",
                "virtual_hosts": [{"name": "lab", "domains": ["*"], "routes": [route]}],
            },
            "http_filters": filters,
        },
    }
    clusters = []
    for i, name in enumerate(NAMES):
        backend = {"lb_endpoints": [{"endpoint": {"address": addr(19000 + i)}}]}
        clusters.append(
            {
                "name": name,
                "connect_timeout": "1s",
                "type": "STATIC",
                "load_assignment": {"cluster_name": name, "endpoints": [backend]},
            }
        )
    return {
        "admin": {"address": addr(19010)},
        "static_resources": {
            "clusters": clusters,
            "listeners": [
                {"name": "lab", "address": addr(19011), "filter_chains": [{"filters": [hcm]}]}
            ],
        },
    }


class Mock(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        if self.headers.get("transfer-encoding", "").lower() == "chunked":
            chunks = []
            while n := int(self.rfile.readline().strip(), 16):
                chunks.append(self.rfile.read(n))
                self.rfile.read(2)
            self.rfile.readline()
            body = b"".join(chunks)
        else:
            body = self.rfile.read(int(self.headers["content-length"]))
        parsed = json.loads(body)
        self.server.seen.append((self.path, parsed, self.headers.get("session-id")))
        fail = self.headers.get("x-test-failure") == "yes"
        sse = parsed.get("stream")
        self.send_response(500 if fail else 200)
        self.send_header("content-type", "text/event-stream" if sse else "application/json")
        self.end_headers()
        self.wfile.write(b"data: {}\n\ndata: [DONE]\n\n" if sse else b"{}")


def fixtures(trace):
    # Unique minima first. The third turn must spill even with a matching prefix.
    for api, path in [
        ("messages", "/v1/chat/completions"),
        ("input", "/model/proxy/9/v1/responses"),
        ("messages", "/v1/messages"),
        ("input", "/v1/responses"),
    ]:
        history = [{"role": "user", "content": path + "A" * 3000}]
        for i, loads in enumerate([[3, 4, 4, 4, 4], [4, 3, 4, 4, 4], [4, 8, 3, 4, 4]]):
            yield loads, path, {"model": "lab", api: history.copy(), "stream": i == 1}, {}
            history.extend(
                [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "next"}]
            )
    req = {"model": "lab", "messages": [{"role": "user", "content": "B" * 4096}]}
    for h in [{"session-id": "fixed-test"}, {"x-test-failure": "yes"}, {}]:
        yield [3, 4, 4, 4, 4], "/v1/chat/completions", req, h
    yield [2, 1, 2, 1, 2], "/v1/chat/completions", {
        "model": "lab",
        "messages": [{"role": "user", "content": [{"type": "image_url"}]}],
    }, {}
    # Exercise an actual large buffered body, oversized bypass and chunked tool traffic.
    for i, size in enumerate([1 << 20] * LARGE_SAMPLES + [(4 << 20) + 1]):
        yield [3, 4, 4, 4, 4], "/v1/chat/completions", {
            "model": "lab",
            "messages": [{"role": "user", "content": str(i) + "L" * size}],
        }, {}
    base = [{"role": "user", "content": "tool" * 800}]
    for i in range(2):
        yield [4, 3, 4, 4, 4], "/v1/chat/completions", {"model": "lab", "messages": base.copy()}, {
            "x-test-chunked": "yes"
        }
        base.extend(
            [
                {"role": "assistant", "tool_calls": [{"id": "call"}], "content": None},
                {"role": "tool", "content": "ok", "tool_call_id": "call"},
            ]
        )
    # Interleave independent tasks sharing a long system message. Keep request
    # counts and engine measurements separate: one row drives one decision.
    histories = {}
    for i, loads in enumerate(trace):
        task = i % 12
        api, path = [
            ("messages", "/v1/chat/completions"),
            ("input", "/model/proxy/9/v1/responses"),
        ][task % 2]
        history = histories.setdefault(
            task,
            [
                {"role": "system", "content": "shared " * 1024},
                {"role": "user", "content": f"task-{task} " + "x" * 8192},
            ],
        )
        yield loads, path, {"model": "lab", api: history.copy(), "stream": bool(i % 3)}, {}
        history.extend(
            [
                {"role": "assistant", "content": "reply"},
                {"role": "user", "content": "continue " * 128},
            ]
        )


def stats():
    data = (
        urllib.request.urlopen("http://127.0.0.1:19010/stats?filter=tg_", timeout=3).read().decode()
    )
    return {
        k[k.index("tg_") :]: int(v)
        for k, v in (line.split(": ") for line in data.splitlines() if "tg_" in line)
    }


def run(servers, cases, shadow, trace_size):
    config = bootstrap([case[0] for case in cases], shadow)
    pathlib.Path("/tmp/lab.json").write_text(json.dumps(config))
    proc = subprocess.Popen(
        [
            "envoy",
            "-c",
            "/tmp/lab.json",
            "--concurrency",
            "1",
            "--disable-hot-restart",
            "-l",
            "error",
        ]
    )
    selected = []
    try:
        for _ in range(300):
            if proc.poll() is not None:
                raise RuntimeError("Envoy exited")
            try:
                with urllib.request.urlopen("http://127.0.0.1:19010/ready", timeout=0.5) as r:
                    if r.status == 200:
                        break
            except OSError:
                pass
            time.sleep(0.05)
        else:
            raise RuntimeError("Envoy failed readiness")
        conn = http.client.HTTPConnection("127.0.0.1", 19011, timeout=8)
        latency = []
        large = []
        for i, (row, path, req, extra) in enumerate(cases):
            # Only synthetic identity values are supplied to the isolated listener.
            headers = {
                "content-type": "application/json",
                "x-mse-consumer": "synthetic",
                "x-higress-llm-model": "lab",
                **extra,
            }
            body = json.dumps(req).encode()
            start = time.monotonic()
            if "x-test-chunked" in extra:
                conn.request("POST", path, [body[:42], body[42:]], headers, encode_chunked=True)
            else:
                conn.request("POST", path, body, headers)
            response = conn.getresponse()
            data = response.read()
            elapsed = (time.monotonic() - start) * 1000
            if i >= len(cases) - trace_size:
                latency.append(elapsed)
            if 1 << 20 <= len(body) < 2 << 20:
                large.append(elapsed)
            assert response.status == (500 if "x-test-failure" in extra else 200), (
                i,
                response.status,
            )
            assert data == (b"data: {}\n\ndata: [DONE]\n\n" if req.get("stream") else b"{}")
            (target,) = [j for j, srv in enumerate(servers) if srv.seen]
            if "session-id" not in extra:
                assert row[target] == min(row), (i, row, target)
            actual = servers[target].seen.pop()
            assert actual == (path, {**req, "model": NAMES[target]}, extra.get("session-id")), (
                i,
                target,
            )
            selected.append(target)
            if i + 1 == len(cases) - trace_size:
                time.sleep(0.1)
                controls = stats()
        conn.close()
        time.sleep(0.1)
        final = stats()
        assert len(large) == LARGE_SAMPLES
        print("1 MiB loopback median ms", round(statistics.median(large), 2))
        print(
            "trace loopback p50/p95 ms",
            round(statistics.median(latency), 2),
            round(sorted(latency)[int(0.95 * len(latency))], 2),
        )
        print("shadow" if shadow else "baseline", json.dumps(final, sort_keys=True), flush=True)
        assert final["tg_replay_applied"] == len(cases)
        if shadow:
            for name, n in {
                "disagree": 4,
                "spill": 4,
                "session": 1,
                "failed": 1,
                "unsupported": 1,
                "oversize": 1,
                "agree": 1,
                "cold": 7 + LARGE_SAMPLES,
            }.items():
                assert controls.get("tg_prefix_shadow_" + name, 0) == n, controls
            assert final["tg_prefix_shadow_seen"] == len(cases)
            assert final["tg_prefix_shadow_learned"] == len(cases) - 4
        return selected, controls, final
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def main():
    assert socket.if_nameindex() == [(1, "lo")]
    rows = json.loads((ROOT / "loads.json").read_text())
    assert 1 <= len(rows) <= 1000 and all(
        len(row) == 5 and all(type(x) is int and 0 <= x <= 1000 for x in row) for row in rows
    )
    cases = list(fixtures(rows))
    servers = []
    for i in range(5):
        srv = http.server.HTTPServer(("127.0.0.1", 19000 + i), Mock)
        srv.seen = []
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        servers.append(srv)
    base, _, _ = run(servers, cases, False, len(rows))
    observed, controls, total = run(servers, cases, True, len(rows))
    for i, (row, _, _, extra) in enumerate(cases):
        if row.count(min(row)) == 1 or "session-id" in extra:
            assert base[i] == observed[i]
    delta = collections.Counter(total) - collections.Counter(controls)
    assert sum(
        delta["tg_prefix_shadow_" + k] for k in ("cold", "agree", "disagree", "spill", "shared")
    ) == len(rows)
    print("trace only", json.dumps(delta, sort_keys=True))
    print("PASS", len(cases), "per arm", len(rows), "load samples")


if __name__ == "__main__":
    main()
