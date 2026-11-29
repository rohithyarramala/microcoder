/* Runs the unmodified firmware app_main() on the host.
 * Internal RAM is a list of separate regions with first-fit allocation, like the ESP-IDF heap:
 *   ./sim [psram_KiB [internal_KiB [largest_KiB | r1,r2,...]]]
 * Default: one 300 KiB internal region (ESP32-S3: ~300 KiB free after IDF start) + 8 MiB PSRAM.
 * Classic ESP32 example (regions from the board's heap_init log, minus system use):
 *   ./sim_esp32 0 0 150,105,14,6
 * Flash-resident weights are const data. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "esp_heap_caps.h"
static size_t reg[16]; static int nreg = 1;
static size_t psram = 8u << 20, min_internal;
static size_t internal_total(void) { size_t t = 0; for (int i = 0; i < nreg; i++) t += reg[i]; return t; }
size_t sim_internal_free(void) { return internal_total(); }
size_t sim_psram_free(void) { return psram; }
void *heap_caps_malloc(size_t n, unsigned caps) {
    if (caps & MALLOC_CAP_SPIRAM) { if (n > psram) return NULL; psram -= n; return malloc(n); }
    for (int i = 0; i < nreg; i++)
        if (reg[i] >= n) {
            reg[i] -= n;
            if (internal_total() < min_internal) min_internal = internal_total();
            return malloc(n);
        }
    return NULL;
}
size_t heap_caps_get_free_size(unsigned caps) { return (caps & MALLOC_CAP_SPIRAM) ? psram : internal_total(); }
size_t heap_caps_get_minimum_free_size(unsigned caps) { (void)caps; return min_internal; }
size_t heap_caps_get_largest_free_block(unsigned caps) {
    if (caps & MALLOC_CAP_SPIRAM) return psram;
    size_t b = 0; for (int i = 0; i < nreg; i++) if (reg[i] > b) b = reg[i]; return b;
}
void app_main(void);
int main(int argc, char **argv) {
    reg[0] = 300 * 1024;
    if (argc > 1) psram = (size_t)atol(argv[1]) * 1024;
    if (argc > 2 && atol(argv[2]) > 0) reg[0] = (size_t)atol(argv[2]) * 1024;
    if (argc > 3) {
        if (strchr(argv[3], ',')) {
            nreg = 0;
            for (char *t = strtok(argv[3], ","); t && nreg < 16; t = strtok(NULL, ",")) reg[nreg++] = (size_t)atol(t) * 1024;
        } else {   /* total + largest block: split the total into blocks of that size */
            size_t tot = reg[0], blk = (size_t)atol(argv[3]) * 1024; nreg = 0;
            while (tot > 0 && nreg < 16) { reg[nreg++] = tot < blk ? tot : blk; tot -= reg[nreg - 1]; }
        }
    }
    min_internal = internal_total();
    printf("SIM ESP32 budget: internal_heap=%zu B in %d regions psram=%zu B\n", internal_total(), nreg, psram);
    app_main();
    return 0;
}
