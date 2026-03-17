#include "decision.h"

#include <string.h>

void decision_init(DecisionCtx *ctx) {
    if (!ctx) {
        return;
    }
    memset(ctx, 0, sizeof(*ctx));
    model_init(&ctx->model);
}

bool decision_process_sample(
    DecisionCtx *ctx,
    int16_t sample,
    int32_t out_sum_logits[NUM_CLASSES],
    int *out_pred,
    uint16_t *out_valid_windows
) {
    int32_t logits[NUM_CLASSES] = {0};
    bool active;
    bool has_logits;

    if (!ctx) {
        return false;
    }

    active = ctx->model.warmup_seen >= FILTER_WARMUP_SAMPLES;
    has_logits = model_process_sample(&ctx->model, sample, logits);

    if (active) {
        ctx->segment_sample_count++;
        if (has_logits) {
            ctx->sum_logits[0] += logits[0];
            ctx->sum_logits[1] += logits[1];
            ctx->valid_windows++;
        }
    }

    if (!active || ctx->segment_sample_count < DECISION_SEGMENT_SAMPLES) {
        return false;
    }

    if (out_sum_logits) {
        out_sum_logits[0] = ctx->sum_logits[0];
        out_sum_logits[1] = ctx->sum_logits[1];
    }
    if (out_valid_windows) {
        *out_valid_windows = ctx->valid_windows;
    }
    if (out_pred) {
        if (ctx->valid_windows == 0) {
            *out_pred = -1;
        } else {
            *out_pred = (ctx->sum_logits[1] > ctx->sum_logits[0]) ? 1 : 0;
        }
    }

    ctx->segment_sample_count = 0;
    ctx->sum_logits[0] = 0;
    ctx->sum_logits[1] = 0;
    ctx->valid_windows = 0;
    return true;
}
