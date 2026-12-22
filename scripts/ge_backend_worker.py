#!/usr/bin/env python3
"""Persistent Python CANN GE backend worker (PoC).

Uses the official Python GE runtime (the same path known to work) and keeps
GE graphs/sessions resident in one long-lived process. Protocol is
length-prefixed JSON control + raw float32 payloads over a Unix socket.
Later KGE-AI integration replaces the simple matmul PoC with BackendPlan.
"""
import argparse, json, os, socket, struct, threading
import numpy as np, torch, torch_npu, acl
from ge.ge_global import GeApi
from ge.es import GraphBuilder, nn as es_nn
from ge.graph import Tensor, DataType, Format, Placement
from ge.session import Session


def send_msg(conn, obj, payload=b""):
    hdr = json.dumps(obj).encode()
    conn.sendall(struct.pack("<II", len(hdr), len(payload)) + hdr + payload)


def recv_exact(conn, n):
    buf = bytearray()
    while len(buf) < n:
        b = conn.recv(n - len(buf))
        if not b:
            raise EOFError
        buf.extend(b)
    return bytes(buf)


def recv_msg(conn):
    hl, pl = struct.unpack("<II", recv_exact(conn, 8))
    hdr = json.loads(recv_exact(conn, hl).decode())
    payload = recv_exact(conn, pl) if pl else b""
    return hdr, payload


class Worker:
    def __init__(self):
        acl.init(); acl.rt.set_device(0)
        GeApi.ge_initialize({"ge.exec.deviceId": "0"})
        self.graphs = {}

    def get_graph(self, m, n, k):
        key = (m, n, k)
        if key in self.graphs:
            return self.graphs[key], True
        b = GraphBuilder(f"ge_worker_{m}_{n}_{k}")
        tx = b.create_input(0, name="x", data_type=DataType.DT_FLOAT, shape=[m, k])
        tw = b.create_input(1, name="w", data_type=DataType.DT_FLOAT, shape=[k, n])
        y = es_nn.MatMulV2(tx, tw)
        graph = b.build_and_reset([y])
        sess = Session({"ge.exec.deviceId": "0"})
        assert sess.add_graph(0, graph) == 0
        self.graphs[key] = sess
        return sess, False

    def run(self, m, n, k, xbytes, wbytes):
        sess, hit = self.get_graph(m, n, k)
        x = np.frombuffer(xbytes, dtype=np.float32).reshape(m, k)
        w = np.frombuffer(wbytes, dtype=np.float32).reshape(k, n)
        def host(a):
            t = Tensor(data=np.ascontiguousarray(a).reshape(-1).tolist(),
                       data_type=DataType.DT_FLOAT, format=Format.FORMAT_ND,
                       shape=list(a.shape), placement=Placement.PLACEMENT_HOST)
            return t.to_device()
        dx, dw = host(x), host(w)
        stream = torch.npu.Stream()
        out = sess.run_graph_with_stream_async(0, stream.npu_stream, [dx, dw])
        stream.synchronize()
        ov = out[0]
        if hasattr(ov, "to_host"):
            try: ov = ov.to_host()
            except Exception: pass
        y = np.asarray(ov.data if hasattr(ov, "data") else ov, dtype=np.float32).reshape(m, n)
        return y.tobytes(), hit

    def close(self):
        self.graphs.clear(); GeApi.ge_finalize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--socket", required=True)
    args = ap.parse_args()
    if os.path.exists(args.socket): os.unlink(args.socket)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(args.socket); srv.listen(1)
    print(json.dumps({"event": "ready", "socket": args.socket}), flush=True)
    w = Worker()
    try:
        conn, _ = srv.accept()
        while True:
            req, payload = recv_msg(conn)
            cmd = req.get("cmd")
            if cmd == "ping":
                send_msg(conn, {"ok": True})
            elif cmd == "matmul":
                m, n, k = int(req["m"]), int(req["n"]), int(req["k"])
                xb = payload[:m * k * 4]; wb = payload[m * k * 4:]
                y, hit = w.run(m, n, k, xb, wb)
                send_msg(conn, {"ok": True, "graph_cache_hit": int(hit)}, y)
            elif cmd == "close":
                send_msg(conn, {"ok": True}); break
            else:
                send_msg(conn, {"ok": False, "error": "unknown cmd"})
    finally:
        w.close(); srv.close()


if __name__ == "__main__":
    main()
