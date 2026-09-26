import os
import base64
import time
import requests
from pathlib import Path
from urllib.parse import urlparse
from dotenv import load_dotenv
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding

load_dotenv(Path("/Users/ryan/trading_projects/BTC_trading_project/.env"))

KALSHI_KEY_ID   = os.environ["KALSHI_API_KEY_ID"]
KALSHI_KEY_PATH = Path(os.environ["KALSHI_PRIVATE_KEY_PATH"])
KALSHI_BASE_URL = "https://external-api.kalshi.com/trade-api/v2"

def _sign(method, path):
    key_data    = KALSHI_KEY_PATH.read_bytes()
    private_key = serialization.load_pem_private_key(key_data, password=None)
    ts_ms       = str(int(time.time() * 1000))
    message     = f"{ts_ms}{method.upper()}{path.split('?')[0]}".encode()
    sig = private_key.sign(
        message,
        padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=padding.PSS.DIGEST_LENGTH),
        hashes.SHA256(),
    )
    return {
        "KALSHI-ACCESS-KEY":       KALSHI_KEY_ID,
        "KALSHI-ACCESS-SIGNATURE": base64.b64encode(sig).decode(),
        "KALSHI-ACCESS-TIMESTAMP": ts_ms,
    }

amount_dollars = 40  # change this
amount_cents   = int(amount_dollars * 100)
url  = f"{KALSHI_BASE_URL}/portfolio/intra_exchange_instance_transfer"
path = urlparse(url).path
hdrs = _sign("POST", path)
hdrs["Content-Type"] = "application/json"

resp = requests.post(url, headers=hdrs, json={
    "amount":                     400000,
    "source":                     "event_contract",
    "destination":                "event_contract",
    "source_exchange_shard":      0,
    "destination_exchange_shard": 2,
}, timeout=20)

print(resp.status_code, resp.json())