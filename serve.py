#!/usr/bin/env python3
"""เสิร์ฟหน้าเว็บต้นแบบ

- http://localhost:8000      สำหรับเปิดบนคอมเครื่องนี้
- https://<ip-เครื่องนี้>:8443  สำหรับมือถือ/แท็บเล็ตในวง Wi-Fi เดียวกัน
  (เบราว์เซอร์บังคับให้ใช้ https จึงจะเปิดไมโครโฟนได้ ใบรับรองสร้างเองจึงมีคำเตือนครั้งแรก)
"""
import functools
import http.server
import ssl
import subprocess
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CERT_DIR = ROOT / ".certs"
CERT, KEY = CERT_DIR / "cert.pem", CERT_DIR / "key.pem"
HTTP_PORT, HTTPS_PORT = 8000, 8443


def ensure_cert():
    if CERT.exists() and KEY.exists():
        return
    CERT_DIR.mkdir(exist_ok=True)
    subprocess.run(
        ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "825",
         "-keyout", str(KEY), "-out", str(CERT), "-subj", "/CN=mom-asr.local"],
        check=True, capture_output=True,
    )


class Handler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def translate_path(self, path):
        # ไม่เสิร์ฟไฟล์ซ่อน เช่น กุญแจใน .certs
        if any(part.startswith(".") for part in path.split("?")[0].split("/") if part):
            return str(ROOT / "__not_found__")
        return super().translate_path(path)


def main():
    ensure_cert()
    handler = functools.partial(Handler, directory=str(ROOT))

    https = http.server.ThreadingHTTPServer(("0.0.0.0", HTTPS_PORT), handler)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(CERT, KEY)
    https.socket = ctx.wrap_socket(https.socket, server_side=True)
    threading.Thread(target=https.serve_forever, daemon=True).start()

    plain = http.server.ThreadingHTTPServer(("127.0.0.1", HTTP_PORT), handler)
    print(f"คอมเครื่องนี้:     http://localhost:{HTTP_PORT}")
    print(f"มือถือ/แท็บเล็ต:  https://<ip-เครื่องนี้>:{HTTPS_PORT}", flush=True)
    plain.serve_forever()


if __name__ == "__main__":
    main()
