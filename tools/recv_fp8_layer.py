#!/usr/bin/env python3
"""Lightweight F_NOCACHE TCP receiver for streaming pre-sharded FP8-g32-MSE
layer files over Thunderbolt 5 (192.168.0.1:52669) onto mac-rank1.

Protocol per connection (one layer):
  1. Client -> Server (16B): b"FP8L" + layer_idx (u32 LE) + total_size (u64 LE)
  2. Server -> Client (4B):  b"SKIP" (already complete on disk) or b"SEND"
  3. Client -> Server loop:
       chunk_hdr (16B): offset (u64 LE) + length (u64 LE)
       if offset == 0xFFFFFFFFFFFFFFFF and length == 0: break
       payload: exact `length` bytes written at `offset` via pwrite with F_NOCACHE
  4. Server verifies exact file size, atomically renames .tmp -> layer-XX.safetensors,
     and sends b"OKAY" (4B).
"""

import argparse
import fcntl
import os
import socket
import struct
import sys
import time

F_NOCACHE = 48
EOF_OFFSET = 0xFFFFFFFFFFFFFFFF
RECV_CHUNK = 16 * 1024 * 1024


def recv_exact(conn: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        r = conn.recv_into(mv[got:], n - got)
        if r == 0:
            raise ConnectionError(f"Unexpected EOF after {got}/{n} bytes")
        got += r
    return bytes(buf)


def handle_conn(conn: socket.socket, out_dir: str) -> None:
    hdr = recv_exact(conn, 16)
    magic, layer_idx, total_size = struct.unpack("<4sIQ", hdr)
    if magic != b"FP8L":
        raise ValueError(f"Invalid magic: {magic!r}")

    final_path = os.path.join(out_dir, f"layer-{layer_idx:02d}.safetensors")
    tmp_path = final_path + ".tmp"

    if os.path.exists(final_path) and os.path.getsize(final_path) == total_size:
        conn.sendall(b"SKIP")
        print(f"[recv-fp8] Layer {layer_idx:02d}: already complete ({total_size} B), SKIP", flush=True)
        return

    conn.sendall(b"SEND")
    t0 = time.monotonic()
    fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        fcntl.fcntl(fd, F_NOCACHE, 1)
        buf = bytearray(RECV_CHUNK)
        mv = memoryview(buf)
        bytes_rx = 0
        while True:
            ch = recv_exact(conn, 16)
            off, length = struct.unpack("<QQ", ch)
            if off == EOF_OFFSET and length == 0:
                break
            rem = length
            cur_off = off
            while rem > 0:
                want = min(rem, RECV_CHUNK)
                got = 0
                while got < want:
                    r = conn.recv_into(mv[got:want], want - got)
                    if r == 0:
                        raise ConnectionError("Unexpected EOF during payload")
                    got += r
                # Write chunk with pwrite
                written = 0
                while written < want:
                    w = os.pwrite(fd, mv[written:want], cur_off + written)
                    if w <= 0:
                        raise OSError("pwrite failed")
                    written += w
                cur_off += want
                rem -= want
                bytes_rx += want
    except Exception:
        os.close(fd)
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise
    os.close(fd)

    actual = os.path.getsize(tmp_path)
    if actual != total_size:
        os.unlink(tmp_path)
        raise ValueError(f"Layer {layer_idx:02d} size mismatch: {actual} != {total_size}")

    os.replace(tmp_path, final_path)
    conn.sendall(b"OKAY")
    dt = time.monotonic() - t0
    gbps = (bytes_rx / 1e9) / max(dt, 1e-6)
    print(f"[recv-fp8] Layer {layer_idx:02d}: OK ({bytes_rx / 1e9:.3f} GB in {dt:.2f}s, {gbps:.2f} GB/s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bind", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=52669)
    ap.add_argument("--out-dir", default="$HOME/models/Muse-Spark-Open-816B-A42B-FP8-MoE")
    ap.add_argument("--max-layers", type=int, default=0, help="Exit after receiving N layers (0=forever)")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
    except OSError:
        pass
    srv.bind((args.bind, args.port))
    srv.listen(4)
    print(f"[recv-fp8] Listening on {args.bind}:{args.port} -> {args.out_dir}", flush=True)

    handled = 0
    while True:
        conn, addr = srv.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        try:
            conn.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
        except OSError:
            pass
        try:
            handle_conn(conn, args.out_dir)
            handled += 1
        except Exception as e:
            print(f"[recv-fp8] ERROR from {addr}: {e}", file=sys.stderr, flush=True)
        finally:
            conn.close()
        if args.max_layers > 0 and handled >= args.max_layers:
            break


if __name__ == "__main__":
    main()
