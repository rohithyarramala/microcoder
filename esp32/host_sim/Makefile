# Host simulation of the ESP32 firmware: same main.c, same engine, same blobs.
FW = ../firmware/main
CFLAGS = -O2 -I. -I../engine -I$(FW)
sim: sim.c $(FW)/main.c ../engine/microcoder.c $(FW)/model_data.c $(FW)/prompts.c
	$(CC) $(CFLAGS) -o $@ $^ -lm
clean:
	rm -f sim sim_esp32
# Classic ESP32 (no PSRAM): same code with the 104-token context cap.
# Run: ./sim_esp32 0 300 110   (KiB PSRAM, KiB internal heap, KiB largest block)
sim_esp32: sim.c $(FW)/main.c ../engine/microcoder.c $(FW)/model_data.c $(FW)/prompts.c
	$(CC) $(CFLAGS) -DMC_CTX_LIMIT=104 -o $@ $^ -lm
