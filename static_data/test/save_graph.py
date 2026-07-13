import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.graph.graph import app

out_path = os.path.join(os.path.dirname(__file__), "graph.png")

img_bytes = app.get_graph().draw_mermaid_png()
with open(out_path, "wb") as f:
    f.write(img_bytes)

print(f"Graph saved to: {out_path}")
