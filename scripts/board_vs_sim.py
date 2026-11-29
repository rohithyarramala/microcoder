"""Compare the programs printed by the board with the host simulation, prompt by prompt.

python scripts/board_vs_sim.py lab_board_log_esp32_devkitv1.txt lab_sim_log.txt -> results/board_vs_sim.json
"""
import json, re, sys
def blocks(p):
    log = open(p, errors="replace").read().replace("\r\n", "\n")
    return {int(i): c.strip() for i, c in re.findall(r"MC_BEGIN (\d+)\n(.*?)\nMC_END \d+ ", log, re.S)}
b, s = blocks(sys.argv[1]), blocks(sys.argv[2])
r = dict(board_log=sys.argv[1], sim_log=sys.argv[2], compared=len(b), identical=sum(b[i] == s.get(i) for i in b),
         board="ESP32-DevKit V1, ESP32-D0WD-V3 rev 3.1 (results/board_chip_id.txt), firmware without PSRAM support", ctx=100)
json.dump(r, open("results/board_vs_sim.json", "w"), indent=1); print(r)
