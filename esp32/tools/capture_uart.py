"""Reset the board and capture its UART log.

python esp32/tools/capture_uart.py PORT OUT.txt [--until MC_DONE|first] [--timeout SECONDS]
"first" stops after the first MC_END line (one-prompt smoke test).
"""
import sys, time, argparse
import serial

ap = argparse.ArgumentParser()
ap.add_argument("port"); ap.add_argument("out")
ap.add_argument("--until", default="MC_DONE"); ap.add_argument("--timeout", type=float, default=7200)
ap.add_argument("--baud", type=int, default=115200)
a = ap.parse_args()
s = serial.Serial(a.port, a.baud, timeout=1)
s.dtr = False; s.rts = True; time.sleep(0.1); s.rts = False   # EN low then high = reset into app
t0 = time.time(); n_end = 0
with open(a.out, "wb") as f:
    buf = b""
    while time.time() - t0 < a.timeout:
        chunk = s.read(4096)
        if not chunk: continue
        f.write(chunk); f.flush(); buf += chunk
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            if line.startswith(b"MC_END"): n_end += 1
            if line.startswith(b"MC_ERROR") or b"Guru Meditation" in line or b"abort()" in line:
                print("ERROR:", line.decode(errors="replace")); sys.exit(2)
            if (a.until == "first" and n_end >= 1) or line.startswith(a.until.encode()):
                print(f"done after {time.time()-t0:.1f}s, {n_end} prompts"); sys.exit(0)
print(f"timeout after {a.timeout}s, {n_end} prompts"); sys.exit(1)
