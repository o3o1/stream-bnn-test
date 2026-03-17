#ifndef MODEL_H_
#define MODEL_H_

#ifdef __cplusplus
extern "C" {
#endif

#include <stdbool.h>
#include <stdint.h>

/* --------------------------------------------------------------------------
 * Minimal Python alignment target:
 * python/data/pre_iir_minimal.py + python/train/main_bnn_minimal.py
 *
 * Pipeline:
 * raw int16
 * -> IIR high-pass
 * -> 4096/2048 EMA window gate
 * -> 128-sample causal mean/MAV normalization
 * -> L1 conv + BN + ReLU + AvgPool
 * -> L2 binconv + BN + Hardtanh + AvgPool + Binarize
 * -> L3 binconv + BN + Hardtanh + Binarize
 * -> sliding GAP over 128 L3 ticks with 64-tick hop
 * -> FC 128 -> 64 -> 2
 * -------------------------------------------------------------------------- */

#define NUM_CLASSES 2

#define RAW_WINDOW_SAMPLES 4096
#define RAW_HOP_SAMPLES 2048
#define FILTER_WARMUP_SAMPLES 200
#define NORM_WINDOW_SAMPLES 128

#define GATE_KEEP_NUM 3
#define GATE_KEEP_DEN 4
#define GATE_EMA_SHIFT 4 /* alpha = 1 / 16 */

#define NORM_OUTPUT_SCALE 128

#define L1_IN_CH 1
#define L1_OUT_CH 32
#define L1_KERNEL_SIZE 17
#define L1_BUF_SIZE L1_KERNEL_SIZE
#define L1_STRIDE_EFF 4

#define L2_IN_CH 32
#define L2_OUT_CH 64
#define L2_KERNEL_SIZE 9
#define L2_TIME_WORDS 9
#define L2_BUF_SIZE (L2_KERNEL_SIZE * L2_IN_CH)
#define L2_STRIDE_EFF 4

#define L3_IN_CH 64
#define L3_IN_WORDS 2
#define L3_OUT_CH 128
#define L3_OUT_WORDS 4
#define L3_KERNEL_SIZE 5
#define L3_TIME_WORDS (L3_KERNEL_SIZE * L3_IN_WORDS)
#define L3_BUF_SIZE L3_KERNEL_SIZE
#define L3_STRIDE 2
#define L3_WINDOW_TICKS 128
#define L3_HOP_TICKS 64

#define GAP_CHANNELS 128
#define FC_INPUT_DIM 128
#define FC_HIDDEN_DIM 64

typedef struct {
    /* High-pass filter state. */
    int16_t prev_raw_sample;
    int32_t prev_hp_sample;

    /* 4096/2048 window gate state. */
    uint16_t warmup_seen;
    uint32_t cur_half_abs_sum;
    uint32_t prev_half_abs_sum;
    uint32_t gate_ema;
    uint16_t hop_sample_count;
    uint8_t half_windows_ready;
    uint8_t decision_ready;
    uint8_t last_window_kept;

    /* 128-sample causal normalization state. */
    int16_t norm_buf[NORM_WINDOW_SAMPLES];
    int32_t norm_sum;
    uint32_t norm_abs_sum;
    uint8_t norm_head;
    uint8_t norm_count;

    /* L1 state. */
    int16_t l1_buf[L1_BUF_SIZE];
    int16_t l1_pool_temp[L1_OUT_CH];
    uint8_t l1_head;
    uint16_t l1_out_count;

    /* L2 state. */
    int16_t l2_buf[L2_BUF_SIZE];
    int16_t l2_pool_temp[L2_OUT_CH];
    uint8_t l2_head;
    uint16_t l2_out_count;

    /* L3 state. */
    uint32_t l3_buf[L3_BUF_SIZE][L3_IN_WORDS];
    uint8_t l3_head;
    uint32_t sample_count;

    /* Sliding GAP state. */
    uint32_t gap_hist[L3_WINDOW_TICKS][L3_OUT_WORDS];
    int16_t gap_acc[GAP_CHANNELS];
    uint8_t gap_head;
    uint16_t l3_outputs_seen;
} ModelCtx;

/* Exported weights and quantization metadata. */
extern const int8_t L1_WEIGHTS[L1_OUT_CH * L1_KERNEL_SIZE];
extern const int32_t L1_BIAS[L1_OUT_CH];
extern const int32_t L1_OUT_MULT;
extern const uint8_t L1_OUT_SHIFT;

extern const uint32_t L2_WEIGHTS_PACKED[L2_OUT_CH * L2_TIME_WORDS];
extern const int32_t L2_MULT[L2_OUT_CH];
extern const int32_t L2_BIAS[L2_OUT_CH];
extern const uint8_t L2_OUT_SHIFT;

extern const uint32_t L3_WEIGHTS_PACKED[L3_OUT_CH * L3_TIME_WORDS];
extern const int16_t L3_THRESHOLDS[L3_OUT_CH];

extern const int8_t FC1_WEIGHTS[FC_HIDDEN_DIM * FC_INPUT_DIM];
extern const int32_t FC1_BIAS[FC_HIDDEN_DIM];
extern const int32_t FC1_OUT_MULT;
extern const uint8_t FC1_OUT_SHIFT;

extern const int8_t FC2_WEIGHTS[NUM_CLASSES * FC_HIDDEN_DIM];
extern const int32_t FC2_BIAS[NUM_CLASSES];
extern const int32_t FC2_OUT_MULT;
extern const uint8_t FC2_OUT_SHIFT;

void model_init(ModelCtx *ctx);
bool model_process_sample(ModelCtx *ctx, int16_t sample, int32_t out_logits[NUM_CLASSES]);

#ifdef __cplusplus
}
#endif

#endif /* MODEL_H_ */
