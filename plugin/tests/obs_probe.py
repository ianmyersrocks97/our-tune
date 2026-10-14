"""Read-only probe of a RUNNING OBS (obs-websocket v5, stdlib only): confirms the our_tune_filter kind is registered
and that get_defaults works (exercises the obs_source_info layout). usage: obs_probe.py PASSWORD [port]"""
import base64, hashlib, json, os, socket, struct, sys


def ws(port):
    s = socket.create_connection(("127.0.0.1", port), 5)
    k = base64.b64encode(os.urandom(16)).decode()
    s.sendall(f"GET / HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {k}\r\n"
              f"Sec-WebSocket-Version: 13\r\nSec-WebSocket-Protocol: obswebsocket.json\r\n\r\n".encode())
    h = b""
    while b"\r\n\r\n" not in h:
        h += s.recv(1)
    return s


def send(s, o):
    d = json.dumps(o).encode()
    m = os.urandom(4)
    s.sendall(b"\x81" + (bytes([0x80 | len(d)]) if len(d) < 126 else b"\xfe" + struct.pack(">H", len(d))) + m +
              bytes(b ^ m[i % 4] for i, b in enumerate(d)))


def recv(s):
    def rd(n):
        b = b""
        while len(b) < n:
            b += s.recv(n - len(b))
        return b
    _, l = rd(2)
    l &= 0x7F
    if l == 126:
        l = struct.unpack(">H", rd(2))[0]
    elif l == 127:
        l = struct.unpack(">Q", rd(8))[0]
    return json.loads(rd(l))


pw, port = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 4455
s = ws(port)
hello = recv(s)["d"]
ident = {"rpcVersion": 1, "eventSubscriptions": 1023 | (1 << 9)}
if "authentication" in hello:
    a = hello["authentication"]
    sec = base64.b64encode(hashlib.sha256((pw + a["salt"]).encode()).digest()).decode()
    ident["authentication"] = base64.b64encode(hashlib.sha256((sec + a["challenge"]).encode()).digest()).decode()
send(s, {"op": 1, "d": ident})
assert recv(s)["op"] == 2, "auth failed"
for i, (t, d) in enumerate([("GetSourceFilterKindList", {}),
                            ("GetSourceFilterDefaultSettings", {"filterKind": "our_tune_filter"})]):
    send(s, {"op": 6, "d": {"requestType": t, "requestId": str(i), "requestData": d}})
    r = recv(s)["d"]
    while r.get("requestId") != str(i):
        r = recv(s)["d"]
    print(t, "->", r["requestStatus"]["code"], json.dumps(r.get("responseData"))[:600] if t != "GetSourceFilterKindList"
          else ("our_tune_filter" in r["responseData"]["sourceFilterKinds"]))


def req(t, d=None, rid=[100]):
    rid[0] += 1
    send(s, {"op": 6, "d": {"requestType": t, "requestId": str(rid[0]), "requestData": d or {}}})
    while True:
        m = recv(s)
        if m["op"] == 7 and m["d"]["requestId"] == str(rid[0]):
            return m["d"]


if len(sys.argv) > 3:  # e2e: temp media input playing a wav through the filter in the current scene, read meters, clean up
    import time
    wav = sys.argv[3]
    scene = req("GetCurrentProgramScene")["responseData"]["currentProgramSceneName"]
    name = "ourtune-probe-tmp"
    r = req("CreateInput", {"sceneName": scene, "inputName": name, "inputKind": "ffmpeg_source",
                            "inputSettings": {"local_file": wav, "is_local_file": True, "looping": True}})
    print("CreateInput", r["requestStatus"]["code"])
    if r["requestStatus"]["code"] == 601:  # leftover from an earlier probe: point it at this wav
        print("SetInputSettings", req("SetInputSettings", {"inputName": name, "inputSettings": {"local_file": wav, "is_local_file": True, "looping": True}})["requestStatus"]["code"])
        time.sleep(1)
    outs = {}
    try:
        s.settimeout(10)
        for tag, add in (("nofilter", False), ("filter", True)):
            if add:
                r = req("CreateSourceFilter", {"sourceName": name, "filterName": "ot", "filterKind": "our_tune_filter",
                                               "filterSettings": {"key": 0, "scale": 1, "speed": 0.0}})
                print("CreateSourceFilter", r["requestStatus"]["code"])
            print("StartRecord", req("StartRecord")["requestStatus"]["code"])
            time.sleep(9)
            r = req("StopRecord")
            outs[tag] = r.get("responseData", {}).get("outputPath")
            print("StopRecord", r["requestStatus"]["code"], outs[tag])
            time.sleep(2)
        json.dump(outs, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "_rec.json"), "w"))
    finally:
        print("RemoveInput", req("RemoveInput", {"inputName": name})["requestStatus"]["code"])
        time.sleep(6)  # let OBS persist the scene collection without the temp input
