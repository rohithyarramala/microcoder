/* MicroCoder on-device benchmark for ESP32-S3 and classic ESP32.
 *
 * For every benchmark prompt: tokenise on device, anchor the answer on the
 * requested signature, run greedy generation with
 * the INT8 engine, print the generated code between markers, and report
 * prefill / decode latency and memory. scripts/score_device_log.py parses the
 * UART log and scores the printed code with the same unit tests as the paper.
 */
#include <stdio.h>
#include <string.h>
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "esp_system.h"
#include "microcoder.h"

/* Status LED on the classic ESP32 DevKit V1 (blue LED, GPIO2): 3 blinks at start, one toggle per
 * finished prompt (outside the timed region), fast blinking forever on an error. */
#if defined(CONFIG_IDF_TARGET_ESP32)
#include "driver/gpio.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#define LED_PIN GPIO_NUM_2
static int led_on;
static void led_init(void) { gpio_reset_pin(LED_PIN); gpio_set_direction(LED_PIN, GPIO_MODE_OUTPUT); }
static void led_set(int on) { led_on = on; gpio_set_level(LED_PIN, on); }
static void led_toggle(void) { led_set(!led_on); }
static void led_blink(int n, int ms) { for (int i = 0; i < n; i++) { led_set(1); vTaskDelay(pdMS_TO_TICKS(ms)); led_set(0); vTaskDelay(pdMS_TO_TICKS(ms)); } }
static void led_error(void) { for (;;) led_blink(1, 100); }
#else
static void led_init(void) {}
static void led_toggle(void) {}
static void led_blink(int n, int ms) { (void)n; (void)ms; }
static void led_error(void) {}
#endif

extern const uint8_t mc_model_blob[];
extern const unsigned int mc_model_blob_len;
extern const uint8_t mc_tok_blob[];
extern const unsigned int mc_tok_blob_len;
extern const char *const mc_prompts[];
extern const int mc_n_prompts;

static int ids[256], out[256];

/* Context cap. The classic ESP32 (no PSRAM, ~300 KB fragmented heap) cannot hold the 256-token
 * KV cache; the longest benchmark prompt + answer is 98 tokens, so 100 changes no output. */
#if defined(CONFIG_IDF_TARGET_ESP32) && !defined(MC_CTX_LIMIT)
#define MC_CTX_LIMIT 100
#endif

/* State pieces go to PSRAM when present, else internal RAM; remembers where each landed. */
static int n_psram, n_internal;
static void *alloc_piece(size_t n, void *user) {
    (void)user;
    void *p = heap_caps_malloc(n, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (p) { n_psram++; return p; }
    p = heap_caps_malloc(n, MALLOC_CAP_8BIT);
    if (p) n_internal++;
    return p;
}

/* Signature anchoring: copy "def name(args):" verbatim from the instruction
 * (same rule as the regex ([A-Za-z_]\w*)\(([^()]*)\) used on the host). */
static int is_w(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_'; }
static int signature_prefix(const char *s, char *dst, int cap) {
    for (int i = 0; s[i]; i++) {
        if (s[i] != '(' || i == 0 || !is_w(s[i - 1])) continue;
        int j = i; while (j > 0 && is_w(s[j - 1])) j--;
        while (j < i && !((s[j] >= 'a' && s[j] <= 'z') || (s[j] >= 'A' && s[j] <= 'Z') || s[j] == '_')) j++;
        if (j == i) continue;
        int k = i + 1; while (s[k] && s[k] != ')' && s[k] != '(') k++;
        if (s[k] != ')') continue;
        int n = snprintf(dst, cap, "def %.*s:", k - j + 1, s + j);
        return n < cap ? n : -1;
    }
    dst[0] = 0;
    return 0;
}

void app_main(void) {
    mc_model m; mc_tok t; mc_state s;
    led_init(); led_blink(3, 200);
    if (mc_load(&m, mc_model_blob, mc_model_blob_len) || mc_tok_load(&t, mc_tok_blob, mc_tok_blob_len)) {
        printf("MC_ERROR bad blobs\n"); led_error(); return;
    }
#ifdef MC_CTX_LIMIT
    mc_set_ctx(&m, MC_CTX_LIMIT);
#endif
    size_t sb = mc_state_bytes(&m);
    printf("MC_HEAP before_state free_internal=%u largest_internal=%u\n",
           (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL), (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL));
    if (mc_state_alloc(&m, &s, alloc_piece, NULL)) { printf("MC_ERROR cannot allocate %u bytes (got %d pieces)\n", (unsigned)sb, n_psram + n_internal); led_error(); return; }
    const char *where = n_internal == 0 ? "PSRAM" : n_psram == 0 ? "internal" : "mixed";
    printf("MC_INFO weights_bytes=%u state_bytes=%u state_in=%s ctx=%d pieces=%d free_internal=%u largest_internal=%u free_psram=%u\n",
           (unsigned)m.weight_bytes, (unsigned)sb, where, m.ctx, n_psram + n_internal,
           (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL), (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL),
           (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM));

    for (int i = 0; i < mc_n_prompts; i++) {
        /* prompt = <q> instruction <c> */
        int n = 0;
        ids[n++] = t.sp_q;
        int k = mc_tok_encode(&t, mc_prompts[i], ids + n, 250 - n);
        if (k < 0) { printf("MC_SKIP %d\n", i); continue; }
        n += k;
        ids[n++] = t.sp_c;
        char pre[256];
        if (signature_prefix(mc_prompts[i], pre, sizeof pre) > 0) {
            int kp = mc_tok_encode(&t, pre, ids + n, 250 - n);
            if (kp < 0) { printf("MC_SKIP %d\n", i); continue; }
            n += kp;
        }
        if (n >= m.ctx) { printf("MC_SKIP %d\n", i); continue; }
        int64_t t0 = esp_timer_get_time();
        float *lg = NULL;
        for (int p = 0; p < n; p++) lg = mc_forward(&m, &s, ids[p], p);
        int64_t t1 = esp_timer_get_time();
        int cnt = 0, pos = n;
        while (cnt < 120 && pos < m.ctx) {
            int best = 0;
            for (int v = 1; v < m.vocab; v++) if (lg[v] > lg[best]) best = v;
            if (best == t.sp_e) break;
            out[cnt++] = best;
            lg = mc_forward(&m, &s, best, pos++);
        }
        int64_t t2 = esp_timer_get_time();
        printf("MC_BEGIN %d\n%s", i, pre);
        for (int j = 0; j < cnt; j++) { int L; const uint8_t *b = mc_tok_piece(&t, out[j], &L); fwrite(b, 1, L, stdout); }
        printf("\nMC_END %d prompt_tokens=%d new_tokens=%d prefill_us=%lld decode_us=%lld\n",
               i, n, cnt, (long long)(t1 - t0), (long long)(t2 - t1));
        led_toggle();
    }
    printf("MC_DONE min_free_internal=%u\n", (unsigned)heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL));
}
