from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path

CSV_PATH = Path(__file__).resolve().parent / "v1_results" / "paper_trades.csv"
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-type", "text/csv")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        if CSV_PATH.exists():
            self.wfile.write(CSV_PATH.read_bytes())
        else:
            self.wfile.write(b"")

    def log_message(self, *args):
        pass

print(f"Serving {CSV_PATH} at http://localhost:8765")
HTTPServer(("localhost", 8765), Handler).serve_forever()