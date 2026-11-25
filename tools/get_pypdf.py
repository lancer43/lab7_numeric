"""Download and unpack the pypdf wheel into .pylibs without pip's temp dirs."""
import json
import os
import ssl
import sys
import urllib.request
import zipfile

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIB = os.path.join(WS, ".pylibs")
TMP = os.path.join(WS, ".tmp")
os.makedirs(LIB, exist_ok=True)
os.makedirs(TMP, exist_ok=True)

ctx = ssl.create_default_context()
url = "https://pypi.org/pypi/pypdf/json"
with urllib.request.urlopen(url, timeout=30, context=ctx) as r:
    data = json.load(r)

version = data["info"]["version"]
wheel = next(
    u for u in data["urls"] if u["packagetype"] == "bdist_wheel" and u["filename"].endswith("none-any.whl")
)
print("pypdf", version, wheel["filename"])

whl = os.path.join(TMP, wheel["filename"])
with urllib.request.urlopen(wheel["url"], timeout=60, context=ctx) as r, open(whl, "wb") as f:
    f.write(r.read())

with zipfile.ZipFile(whl) as z:
    z.extractall(LIB)
os.remove(whl)
print("unpacked to", LIB)
