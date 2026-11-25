import os, re
ws = r"C:\Users\Lancer\Documents\deepseek-harness\default-workspace"
src = os.path.join(ws, "spec", "5 Алгебраическая проблема собственных значений (АПСЗ).txt")
dst = os.path.join(ws, "spec", "lecture5_clean.txt")
out = []
prev_blank = False
for line in open(src, encoding="utf-8"):
    s = line.strip()
    if s in (".", "..", "..."):
        continue
    if not s:
        if prev_blank:
            continue
        prev_blank = True
        out.append("")
    else:
        prev_blank = False
        out.append(line.rstrip())
text = "\n".join(out)
open(dst, "w", encoding="utf-8").write(text)
print("chars:", len(text), "lines:", text.count("\n")+1)
