"""Extract text from every PDF in spec/ into a sidecar .txt file."""
import os
import sys

from pypdf import PdfReader

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPEC = os.path.join(WS, "spec")


def extract(pdf_path: str) -> None:
    reader = PdfReader(pdf_path)
    out = []
    out.append(f"# {os.path.basename(pdf_path)} — {len(reader.pages)} pages\n")
    empty = 0
    for i, page in enumerate(reader.pages, 1):
        try:
            text = page.extract_text() or ""
        except Exception as exc:  # pragma: no cover
            text = f"<<extract error: {exc}>>"
        text = text.strip()
        if not text:
            empty += 1
        out.append(f"\n=== [p. {i}] ===\n{text}\n")
    txt_path = os.path.splitext(pdf_path)[0] + ".txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("".join(out))
    chars = sum(len(o) for o in out)
    print(f"{os.path.basename(pdf_path)}: {len(reader.pages)} pages, {chars} chars, {empty} empty pages -> {os.path.basename(txt_path)}")


for name in sorted(os.listdir(SPEC)):
    if name.lower().endswith(".pdf"):
        extract(os.path.join(SPEC, name))
