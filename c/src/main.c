#include "decision.h"
#include "model.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void emit_segment_csv(uint32_t sample_idx, const int32_t logits[NUM_CLASSES], int pred, uint16_t valid_windows);
static int run_binary_segment_stream(const char *path);

static int16_t lcg_next(uint32_t *seed) {
    *seed = (*seed * 1664525u) + 1013904223u;
    return (int16_t)(*seed >> 16);
}

static void emit_decision_csv(uint32_t sample_idx, const ModelCtx *ctx, const int32_t logits[NUM_CLASSES], int has_logits) {
    int pred = -1;
    int32_t logit0 = 0;
    int32_t logit1 = 0;

    if (has_logits) {
        logit0 = logits[0];
        logit1 = logits[1];
        pred = (logit1 > logit0) ? 1 : 0;
    }

    printf("%lu,%d,%ld,%ld,%d\n",
           (unsigned long)sample_idx,
           (int)ctx->last_window_kept,
           (long)logit0,
           (long)logit1,
           pred);
}

static int run_pseudorandom_stream(void) {
    DecisionCtx ctx;
    int32_t logits[NUM_CLASSES] = {0};
    uint32_t seed = 38u;
    const uint32_t total_samples = 20000u;

    decision_init(&ctx);
    puts("sample_idx,valid_windows,logit0,logit1,pred");

    for (uint32_t i = 0; i < total_samples; ++i) {
        int pred = -1;
        uint16_t valid_windows = 0;
        if (decision_process_sample(&ctx, lcg_next(&seed), logits, &pred, &valid_windows)) {
            emit_segment_csv(i, logits, pred, valid_windows);
        }
    }

    return 0;
}

static int run_window_pseudorandom_stream(void) {
    ModelCtx ctx;
    int32_t logits[NUM_CLASSES] = {0};
    uint32_t seed = 38u;
    const uint32_t total_samples = 20000u;

    model_init(&ctx);
    puts("sample_idx,kept,logit0,logit1,pred");

    for (uint32_t i = 0; i < total_samples; ++i) {
        int has_logits = model_process_sample(&ctx, lcg_next(&seed), logits);
        if (ctx.decision_ready) {
            emit_decision_csv(i, &ctx, logits, has_logits);
        }
    }

    return 0;
}

static int run_text_stream(const char *path) {
    DecisionCtx ctx;
    int32_t logits[NUM_CLASSES] = {0};
    FILE *fp = fopen(path, "r");
    long sample_val = 0;
    uint32_t idx = 0;

    if (!fp) {
        fprintf(stderr, "failed to open input file: %s\n", path);
        return 1;
    }

    decision_init(&ctx);
    puts("sample_idx,valid_windows,logit0,logit1,pred");

    while (fscanf(fp, "%ld", &sample_val) == 1) {
        int pred = -1;
        uint16_t valid_windows = 0;
        if (decision_process_sample(&ctx, (int16_t)sample_val, logits, &pred, &valid_windows)) {
            emit_segment_csv(idx, logits, pred, valid_windows);
        }
        idx++;
    }

    fclose(fp);
    return 0;
}

static int run_window_text_stream(const char *path) {
    ModelCtx ctx;
    int32_t logits[NUM_CLASSES] = {0};
    FILE *fp = fopen(path, "r");
    long sample_val = 0;
    uint32_t idx = 0;

    if (!fp) {
        fprintf(stderr, "failed to open input file: %s\n", path);
        return 1;
    }

    model_init(&ctx);
    puts("sample_idx,kept,logit0,logit1,pred");

    while (fscanf(fp, "%ld", &sample_val) == 1) {
        int has_logits = model_process_sample(&ctx, (int16_t)sample_val, logits);
        if (ctx.decision_ready) {
            emit_decision_csv(idx, &ctx, logits, has_logits);
        }
        idx++;
    }

    fclose(fp);
    return 0;
}

static int run_binary_stream(const char *path) {
    return run_binary_segment_stream(path);
}

static int run_window_binary_stream(const char *path) {
    ModelCtx ctx;
    int32_t logits[NUM_CLASSES] = {0};
    FILE *fp = fopen(path, "rb");
    int16_t sample_val = 0;
    uint32_t idx = 0;

    if (!fp) {
        fprintf(stderr, "failed to open input file: %s\n", path);
        return 1;
    }

    model_init(&ctx);
    puts("sample_idx,kept,logit0,logit1,pred");

    while (fread(&sample_val, sizeof(sample_val), 1, fp) == 1) {
        int has_logits = model_process_sample(&ctx, sample_val, logits);
        if (ctx.decision_ready) {
            emit_decision_csv(idx, &ctx, logits, has_logits);
        }
        idx++;
    }

    fclose(fp);
    return 0;
}

static void emit_segment_csv(uint32_t sample_idx, const int32_t logits[NUM_CLASSES], int pred, uint16_t valid_windows) {
    printf("%lu,%u,%ld,%ld,%d\n",
           (unsigned long)sample_idx,
           (unsigned int)valid_windows,
           (long)logits[0],
           (long)logits[1],
           pred);
}

static int run_binary_segment_stream(const char *path) {
    DecisionCtx ctx;
    int32_t logits[NUM_CLASSES] = {0};
    FILE *fp = fopen(path, "rb");
    int16_t sample_val = 0;
    uint32_t idx = 0;

    if (!fp) {
        fprintf(stderr, "failed to open input file: %s\n", path);
        return 1;
    }

    decision_init(&ctx);
    puts("sample_idx,valid_windows,logit0,logit1,pred");

    while (fread(&sample_val, sizeof(sample_val), 1, fp) == 1) {
        int pred = -1;
        uint16_t valid_windows = 0;
        if (decision_process_sample(&ctx, sample_val, logits, &pred, &valid_windows)) {
            emit_segment_csv(idx, logits, pred, valid_windows);
        }
        idx++;
    }

    fclose(fp);
    return 0;
}

int main(int argc, char **argv) {
    if (argc == 1) {
        return run_pseudorandom_stream();
    }
    if (argc == 2 && strcmp(argv[1], "--window-random") == 0) {
        return run_window_pseudorandom_stream();
    }
    if (argc == 3 && strcmp(argv[1], "--input-bin") == 0) {
        return run_binary_stream(argv[2]);
    }
    if (argc == 3 && strcmp(argv[1], "--segment-bin") == 0) {
        return run_binary_segment_stream(argv[2]);
    }
    if (argc == 3 && strcmp(argv[1], "--window-bin") == 0) {
        return run_window_binary_stream(argv[2]);
    }
    if (argc == 3 && strcmp(argv[1], "--window-txt") == 0) {
        return run_window_text_stream(argv[2]);
    }
    if (argc == 2) {
        return run_text_stream(argv[1]);
    }

    fprintf(stderr, "usage: %s [input_txt]\n", argv[0]);
    fprintf(stderr, "       %s --input-bin input_int16le.bin\n", argv[0]);
    fprintf(stderr, "       %s --segment-bin input_int16le.bin\n", argv[0]);
    fprintf(stderr, "       %s --window-bin input_int16le.bin\n", argv[0]);
    fprintf(stderr, "       %s --window-txt input.txt\n", argv[0]);
    fprintf(stderr, "       %s --window-random\n", argv[0]);
    return 1;
}
