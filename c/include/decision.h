#ifndef DECISION_H_
#define DECISION_H_

#ifdef __cplusplus
extern "C" {
#endif

#include <stdbool.h>
#include <stdint.h>

#include "model.h"

/* 20 * 2048 = 40960 samples ~= 10.24 s at 4 kHz. */
#define DECISION_SEGMENT_HOPS 20
#define DECISION_SEGMENT_SAMPLES (RAW_HOP_SAMPLES * DECISION_SEGMENT_HOPS)

typedef struct {
    ModelCtx model;
    uint32_t segment_sample_count;
    int32_t sum_logits[NUM_CLASSES];
    uint16_t valid_windows;
} DecisionCtx;

void decision_init(DecisionCtx *ctx);
bool decision_process_sample(
    DecisionCtx *ctx,
    int16_t sample,
    int32_t out_sum_logits[NUM_CLASSES],
    int *out_pred,
    uint16_t *out_valid_windows
);

#ifdef __cplusplus
}
#endif

#endif /* DECISION_H_ */
