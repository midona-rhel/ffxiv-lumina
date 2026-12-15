# usage: python -I mcp.py <tool> '<json args>' [png path]   (talks to the map editor's MCP server; MCP_PORT overrides 47821)
# Copied next to the editor. A review agent starts from review_brief, which fills in the brief next to this file for the open zone.
import json, sys, base64, urllib.request
tool = sys.argv[1]; args = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
method, params = ("tools/list", {}) if tool == "list" else ("tools/call", {"name": tool, "arguments": args})
req = urllib.request.Request("http://127.0.0.1:" + __import__("os").environ.get("MCP_PORT", "47821") + "/mcp", data=json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).encode(),
                             headers={"Content-Type": "application/json", "Accept": "application/json, text/event-stream"})
body = urllib.request.urlopen(req, timeout=300).read().decode()
msg = None
for line in body.splitlines():
    if line.startswith("data:"):
        msg = json.loads(line[5:])
msg = msg or json.loads(body)
if "error" in msg: print("ERROR", msg["error"]); sys.exit(1)
res = msg["result"]
if tool == "list":
    for t in res["tools"]: print(t["name"], "-", t.get("description", "")[:100])
    sys.exit(0)
for c in res.get("content", []):
    if c["type"] == "text": print(c["text"])
    elif c["type"] == "image":
        out = sys.argv[3] if len(sys.argv) > 3 else "shot.png"
        open(out, "wb").write(base64.b64decode(c["data"])); print("image ->", out)
if res.get("isError"): print("(tool error)")
