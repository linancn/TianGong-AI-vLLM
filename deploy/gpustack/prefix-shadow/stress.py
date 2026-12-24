"""No external traffic. Exercise the actual Wasm chain in one Envoy process."""

import collections
import concurrent.futures
import http.client
import http.server
import json
import math
import os
import pathlib
import socket
import statistics
import subprocess
import threading
import time
import urllib.request

from replay import NAMES, bootstrap, stats

WORKERS = 4
PREFIX = "tg_prefix_shadow_"
HOST = "127.0.0.1"
HEADERS = {
    "content-type": "application/json",
    "x-mse-consumer": "synthetic",
    "x-higress-llm-model": "lab",
}
SSE = b"data: {}\n\ndata: [DONE]\n\n"


class Backend(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True

    def log_message(self, *args):
        pass

    def do_POST(self):
        # Check model rewrite, body length and tail without decoding large JSON in Python.
        length = 0
        head = b""
        tail = b""
        chunked = self.headers.get("transfer-encoding", "").lower() == "chunked"
        while True:
            n = (
                int(self.rfile.readline().strip(), 16)
                if chunked
                else int(self.headers["content-length"])
            )
            if n == 0:
                self.rfile.readline()
                break
            while n:
                block = self.rfile.read(min(n, 65536))
                if not block:
                    raise EOFError
                length += len(block)
                head += block[: 64 - len(head)]
                tail = (tail + block[-32:])[-32:]
                n -= len(block)
            if not chunked:
                break
            self.rfile.read(2)
        name = NAMES[self.server.server_port - 19000]
        expected = int(self.headers["x-lab-bytes"]) + len(name) - len("lab")
        ok = length == expected and f'"model":"{name}"'.encode() in head and tail.endswith(b'"}]}')
        answer = SSE if self.path.endswith("responses") else b"{}"
        self.send_response(200 if ok else 422)
        self.send_header(
            "Content-Type", "text/event-stream" if answer == SSE else "application/json"
        )
        self.send_header("Content-Length", str(len(answer)))
        self.end_headers()
        self.wfile.write(answer)


def worker_counts():
    url = "http://127.0.0.1:19010/stats?filter=worker_.*downstream_cx_total"
    data = urllib.request.urlopen(url, timeout=5).read().decode().splitlines()
    return [int(line.split(": ")[1]) for line in sorted(data) if "19011.worker_" in line]


def pinned(per_worker=1):
    # Envoy binds a downstream HTTP/1.1 connection to one worker. Observe
    # its accept counter before sending any requests. No test tag in Wasm.
    conns = collections.defaultdict(list)
    old = worker_counts()
    assert len(old) == WORKERS, old
    for _ in range(256):
        conn = http.client.HTTPConnection(HOST, 19011, timeout=30)
        conn.connect()
        for _ in range(50):
            new = worker_counts()
            if new != old:
                break
            time.sleep(0.01)
        (i,) = [j for j in range(WORKERS) if new[j] == old[j] + 1]
        old = new
        if len(conns[i]) == per_worker:
            conn.close()
        else:
            conns[i].append(conn)
        if sum(map(len, conns.values())) == WORKERS * per_worker:
            return [conns[w][j] for j in range(per_worker) for w in range(WORKERS)]
    raise AssertionError("could not pin all workers")


def body(task, size, turn=0, stream=False):
    items = [
        {"role": "system", "content": "common"},
        {"role": "user", "content": task + ":" + "x" * size},
    ]
    for _ in range(turn):
        items.extend(
            [{"role": "assistant", "content": "reply"}, {"role": "user", "content": "continue"}]
        )
    field = "input" if stream else "messages"
    return json.dumps(
        {"model": "lab", "stream": stream, field: items}, separators=(",", ":")
    ).encode()


def send(conn, data, stream=False, identity="synthetic", tail=b""):
    path = "/model/proxy/9/v1/responses" if stream else "/v1/chat/completions"
    length = str(len(data) + len(tail))
    headers = {
        **HEADERS,
        "x-lab-bytes": length,
        "content-length": length,
        "x-mse-consumer": identity,
    }
    conn.request("POST", path, [data, tail], headers)
    r = conn.getresponse()
    reply = r.read()
    assert r.status == 200 and reply == (SSE if stream else b"{}"), r.status


def counters():
    return collections.Counter(
        {k.removeprefix(PREFIX): v for k, v in stats().items() if k.startswith(PREFIX)}
    )


def check_workers(mode):
    conns = pinned()
    before = worker_counts()
    initial = counters()
    pairs = 0
    for src in range(WORKERS):
        for dst in range(WORKERS):
            if src == dst:
                continue
            task = f"cross-{src}-{dst}"
            stream = bool((src + dst) % 2)
            send(conns[src], body(task, 8192, 0, stream), stream)
            send(conns[dst], body(task, 8192, 1, stream), stream)
            pairs += 1
    time.sleep(0.05)
    counts = counters() - initial
    hits = counts["agree"] + counts["disagree"]
    print(mode, "cross-worker", hits, "/", pairs, dict(counts))
    if mode != "baseline":
        assert counts["learned"] == 2 * pairs and counts["cold"] + hits == 2 * pairs
        assert hits == (pairs if mode == "shared" else 0)
        initial = counters()
        for i in range(WORKERS):
            send(conns[i], body("same", 4096), identity=f"tenant-{i}")
            send(conns[i], body("same", 4096, 1), identity=f"tenant-{i}")
        time.sleep(0.05)
        counts = counters() - initial
        assert counts["cold"] == WORKERS and counts["agree"] + counts["disagree"] == WORKERS, counts
    assert worker_counts() == before, "connection was replaced"
    for c in conns:
        c.close()


def rotate(mode):
    """Each task visits every worker exactly once in four synchronized waves."""
    clients = 32
    conns = pinned(clients // WORKERS)
    before = worker_counts()
    initial = counters()
    history = [body(f"move-{i}", 1024 * 1024, stream=bool(i % 2))[:-2] for i in range(clients)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=clients) as pool:
        for turn in range(WORKERS):
            tail = b',{"role":"assistant","content":"ok"},{"role":"user","content":"more"}' * turn
            jobs = [
                pool.submit(send, conns[(i + turn) % clients], data, bool(i % 2), tail=tail + b"]}")
                for i, data in enumerate(history)
            ]
            for job in jobs:
                job.result()
            time.sleep(0.05)
    assert before == worker_counts()
    for c in conns:
        c.close()
    counts = counters() - initial
    if mode != "baseline":
        seen = clients * WORKERS
        recovered = counts["agree"] + counts["disagree"] + counts["spill"]
        print(mode, "concurrent cross-worker", recovered, "/", seen - clients, dict(counts))
        assert counts["learned"] == seen and counts["cold"] + recovered == seen
        assert recovered == (seen - clients if mode == "shared" else 0)
        assert not counts["index_error"]


def start(mode):
    config = bootstrap(None, mode != "baseline", shared=mode == "shared")
    path = pathlib.Path("/tmp/stress.json")
    path.write_text(json.dumps(config))
    proc = subprocess.Popen(
        [
            "envoy",
            "-c",
            str(path),
            "--concurrency",
            str(WORKERS),
            "--disable-hot-restart",
            "-l",
            "error",
        ]
    )
    for _ in range(400):
        if proc.poll() is not None:
            raise RuntimeError("gateway exited")
        try:
            with urllib.request.urlopen("http://127.0.0.1:19010/ready", timeout=1) as r:
                if r.status == 200:
                    return proc
        except OSError:
            pass
        time.sleep(0.05)
    proc.kill()
    proc.wait()
    raise RuntimeError("gateway not ready")


def cpu_seconds(pid):
    parts = pathlib.Path(f"/proc/{pid}/stat").read_text().split()
    return (int(parts[13]) + int(parts[14])) / os.sysconf("SC_CLK_TCK")


def sample_memory(pid, stop, readings):
    while not stop.is_set():
        stat = pathlib.Path(f"/proc/{pid}/status").read_text()
        readings.append(int(stat.split("VmRSS:")[1].split()[0]) / 1024)
        stop.wait(0.02)


def measure(pid, mode, kib, clients):
    # Persistent HTTP/1.1 connections, evenly divided over actual Envoy workers.
    conns = pinned(clients // WORKERS)
    before = worker_counts()
    n = 192
    rounds = n // clients
    barrier = threading.Barrier(clients + 1, timeout=60)
    # 512 items before measurement. Share immutable prefixes across requests
    # on each connection; the client need only append the small new tail.
    first = [
        body(f"{kib}-{clients}-{i}", kib * 1024 - 17408, 255, stream=bool(i % 2))[:-2]
        for i in range(clients)
    ]
    append = b',{"role":"assistant","content":"ok"},{"role":"user","content":"next"}'

    def drive(i):
        stream = bool(i % 2)
        conn = conns[i]
        # Seed a different long history per connection, outside measurement.
        send(conn, first[i], stream, tail=b"]}")
        barrier.wait()
        barrier.wait()
        times = []
        for turn in range(1, rounds + 1):
            tail = append * turn + b"]}"
            begin = time.perf_counter()
            send(conn, first[i], stream, tail=tail)
            times.append(1000 * (time.perf_counter() - begin))
        return times

    with concurrent.futures.ThreadPoolExecutor(max_workers=clients) as pool:
        futures = [pool.submit(drive, i) for i in range(clients)]
        barrier.wait()
        time.sleep(0.05)
        pre = counters()
        mem = []
        stop = threading.Event()
        observer = threading.Thread(target=sample_memory, args=(pid, stop, mem), daemon=True)
        observer.start()
        cpu = cpu_seconds(pid)
        start_time = time.perf_counter()
        try:
            barrier.wait()
            times = sorted(t for f in futures for t in f.result())
            sec = time.perf_counter() - start_time
            cpu = cpu_seconds(pid) - cpu
        finally:
            stop.set()
            observer.join()
    time.sleep(0.05)
    delta = counters() - pre
    assert before == worker_counts()
    for conn in conns:
        conn.close()
    assert len(times) == n
    if mode != "baseline":
        assert delta["seen"] == n and delta["learned"] == n and not delta["index_error"], delta
        assert delta["agree"] + delta["disagree"] + delta["spill"] == n, delta
    print(
        json.dumps(
            dict(
                mode=mode,
                kib=kib,
                clients=clients,
                n=n,
                p50=round(statistics.median(times), 2),
                p95=round(times[math.ceil(n * 0.95) - 1], 2),
                rps=round(n / sec, 2),
                rss_mib=round(max(mem)),
                cpu_ms=round(cpu * 1000 / n, 2),
                counts=dict(delta),
            )
        ),
        flush=True,
    )


def main():
    assert socket.if_nameindex() == [(1, "lo")]
    for i in range(len(NAMES)):
        srv = http.server.ThreadingHTTPServer((HOST, 19000 + i), Backend)
        srv.request_queue_size = 128
        srv.socket.listen(128)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
    for mode in ("baseline", "local", "shared"):
        proc = start(mode)
        try:
            check_workers(mode)
            for kib in (256, 1024, 3840):
                for clients in ((8, 32, 64) if kib == 1024 else (8, 32)):
                    measure(proc.pid, mode, kib, clients)
            rotate(mode)
        finally:
            proc.kill()
            proc.wait()
    print("PASS")


if __name__ == "__main__":
    main()
