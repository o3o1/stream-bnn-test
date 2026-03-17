#include "model.h"

#include <stddef.h>
#include <string.h>

static inline int8_t sat_int8(int32_t x) {
    if (x > 127) {
        return 127;
    }
    if (x < -128) {
        return -128;
    }
    return (int8_t)x;
}

static inline int16_t sat_int16(int32_t x) {
    if (x > 32767) {
        return 32767;
    }
    if (x < -32768) {
        return -32768;
    }
    return (int16_t)x;
}

static inline int16_t abs_int16(int16_t x) {
    if (x == (int16_t)0x8000) {
        return 0x7FFF;
    }
    return (x < 0) ? (int16_t)-x : x;
}

static inline int32_t shift_round(int64_t x, uint8_t shift) {
    if (shift == 0) {
        return (int32_t)x;
    }
    if (x >= 0) {
        return (int32_t)((x + ((int64_t)1 << (shift - 1))) >> shift);
    }
    return (int32_t)((x - ((int64_t)1 << (shift - 1))) >> shift);
}

static inline int32_t mul_shift_round(int32_t x, int32_t mul, uint8_t shift) {
    return shift_round((int64_t)x * (int64_t)mul, shift);
}

static inline int16_t avg_div2_round(int16_t a, int16_t b) {
    int32_t sum = (int32_t)a + (int32_t)b;
    return (int16_t)shift_round(sum, 1);
}

static inline uint32_t get_bit(const uint32_t *words, int bit_index) {
    return (words[bit_index >> 5] >> (bit_index & 31)) & 1u;
}

static inline void set_bit(uint32_t *words, int bit_index) {
    words[bit_index >> 5] |= (uint32_t)1u << (bit_index & 31);
}

static inline uint8_t popcount32(uint32_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return (uint8_t)__builtin_popcount(x);
#else
    uint8_t count = 0;
    while (x) {
        x &= x - 1u;
        count++;
    }
    return count;
#endif
}

static int16_t highpass_sample(ModelCtx *ctx, int16_t sample) {
    int32_t diff = (int32_t)sample - (int32_t)ctx->prev_raw_sample;
    int32_t hp = diff + shift_round((int64_t)ctx->prev_hp_sample * 31, 5);
    ctx->prev_raw_sample = sample;
    ctx->prev_hp_sample = hp;
    return sat_int16(hp);
}

static void gate_update(ModelCtx *ctx, int16_t hp_sample) {
    ctx->decision_ready = 0;
    ctx->cur_half_abs_sum += (uint32_t)abs_int16(hp_sample);
    ctx->hop_sample_count++;

    if (ctx->hop_sample_count < RAW_HOP_SAMPLES) {
        return;
    }

    if (ctx->half_windows_ready > 0) {
        uint32_t window_abs_sum = ctx->prev_half_abs_sum + ctx->cur_half_abs_sum;
        uint32_t mav = (window_abs_sum + (RAW_WINDOW_SAMPLES / 2u)) / RAW_WINDOW_SAMPLES;
        uint8_t keep = 0;
        if (ctx->half_windows_ready == 1) {
            keep = 1;
            ctx->gate_ema = mav;
        } else {
            int32_t ema_delta;
            keep = (uint32_t)(mav * GATE_KEEP_DEN) >= (uint32_t)(ctx->gate_ema * GATE_KEEP_NUM);
            ema_delta = shift_round((int32_t)mav - (int32_t)ctx->gate_ema, GATE_EMA_SHIFT);
            ctx->gate_ema = (uint32_t)((int32_t)ctx->gate_ema + ema_delta);
        }
        ctx->decision_ready = 1;
        ctx->last_window_kept = keep;
    }

    ctx->prev_half_abs_sum = ctx->cur_half_abs_sum;
    ctx->cur_half_abs_sum = 0;
    ctx->hop_sample_count = 0;
    if (ctx->half_windows_ready < 255) {
        ctx->half_windows_ready++;
    }
}

static int16_t normalize_sample(ModelCtx *ctx, int16_t hp_sample) {
    int16_t old = ctx->norm_buf[ctx->norm_head];
    if (ctx->norm_count < NORM_WINDOW_SAMPLES) {
        old = 0;
        ctx->norm_count++;
    }

    ctx->norm_buf[ctx->norm_head] = hp_sample;
    ctx->norm_head++;
    if (ctx->norm_head >= NORM_WINDOW_SAMPLES) {
        ctx->norm_head = 0;
    }

    ctx->norm_sum += (int32_t)hp_sample - (int32_t)old;
    ctx->norm_abs_sum += (uint32_t)abs_int16(hp_sample) - (uint32_t)abs_int16(old);

    {
        int32_t mean = ctx->norm_sum / (int32_t)ctx->norm_count;
        int32_t mav = (int32_t)ctx->norm_abs_sum / (int32_t)ctx->norm_count;
        int32_t centered = (int32_t)hp_sample - mean;
        int32_t num;
        if (mav < 1) {
            mav = 1;
        }
        num = centered * NORM_OUTPUT_SCALE;
        if (num >= 0) {
            num = (num + (mav / 2)) / mav;
        } else {
            num = (num - (mav / 2)) / mav;
        }
        return sat_int16(num);
    }
}

static void l1_conv(const ModelCtx *ctx, int16_t out[L1_OUT_CH]) {
    for (int oc = 0; oc < L1_OUT_CH; ++oc) {
        const int8_t *w = &L1_WEIGHTS[oc * L1_KERNEL_SIZE];
        int32_t acc = 0;
        int idx = (int)ctx->l1_head;
        for (int k = 0; k < L1_KERNEL_SIZE; ++k) {
            acc += (int32_t)ctx->l1_buf[idx] * (int32_t)w[k];
            idx--;
            if (idx < 0) {
                idx = L1_BUF_SIZE - 1;
            }
        }
        acc = mul_shift_round(acc, L1_OUT_MULT, L1_OUT_SHIFT);
        acc += L1_BIAS[oc];
        if (acc < 0) {
            acc = 0;
        }
        if (acc > 127) {
            acc = 127;
        }
        out[oc] = (int16_t)acc;
    }
}

static void l2_conv(const ModelCtx *ctx, int16_t out[L2_OUT_CH]) {
    const int16_t *base[L2_KERNEL_SIZE];
    int idx = (int)ctx->l2_head;
    for (int t = 0; t < L2_KERNEL_SIZE; ++t) {
        base[t] = &ctx->l2_buf[idx * L2_IN_CH];
        idx--;
        if (idx < 0) {
            idx = L2_KERNEL_SIZE - 1;
        }
    }

    for (int oc = 0; oc < L2_OUT_CH; ++oc) {
        const uint32_t *w = &L2_WEIGHTS_PACKED[oc * L2_TIME_WORDS];
        int32_t acc = 0;
        int bit = 0;
        for (int t = 0; t < L2_KERNEL_SIZE; ++t) {
            const int16_t *row = base[t];
            for (int c = 0; c < L2_IN_CH; ++c) {
                uint32_t word = w[bit >> 5];
                int32_t sign = ((word >> (bit & 31)) & 1u) ? 1 : -1;
                acc += sign * (int32_t)row[c];
                bit++;
            }
        }
        acc = mul_shift_round(acc, L2_MULT[oc], L2_OUT_SHIFT);
        acc += L2_BIAS[oc];
        if (acc > 127) {
            acc = 127;
        } else if (acc < -127) {
            acc = -127;
        }
        out[oc] = (int16_t)acc;
    }
}

static void l2_pack_binary(const int16_t in[L2_OUT_CH], uint32_t out[L3_IN_WORDS]) {
    memset(out, 0, sizeof(uint32_t) * L3_IN_WORDS);
    for (int c = 0; c < L2_OUT_CH; ++c) {
        if (in[c] >= 0) {
            set_bit(out, c);
        }
    }
}

static void l3_conv(const ModelCtx *ctx, uint32_t out[L3_OUT_WORDS]) {
    const uint32_t *base[L3_KERNEL_SIZE];
    int idx = (int)ctx->l3_head;
    for (int t = 0; t < L3_KERNEL_SIZE; ++t) {
        base[t] = ctx->l3_buf[idx];
        idx--;
        if (idx < 0) {
            idx = L3_BUF_SIZE - 1;
        }
    }

    memset(out, 0, sizeof(uint32_t) * L3_OUT_WORDS);
    for (int oc = 0; oc < L3_OUT_CH; ++oc) {
        const uint32_t *w = &L3_WEIGHTS_PACKED[oc * L3_TIME_WORDS];
        int32_t acc = 0;
        int word_idx = 0;
        for (int t = 0; t < L3_KERNEL_SIZE; ++t) {
            uint32_t xnor0 = ~(base[t][0] ^ w[word_idx++]);
            uint32_t xnor1 = ~(base[t][1] ^ w[word_idx++]);
            uint8_t ones = (uint8_t)(popcount32(xnor0) + popcount32(xnor1));
            acc += ((int32_t)ones << 1) - L3_IN_CH;
        }
        if (acc > (int32_t)L3_THRESHOLDS[oc]) {
            set_bit(out, oc);
        }
    }
}

static void gap_update(ModelCtx *ctx, const uint32_t l3_out[L3_OUT_WORDS]) {
    static const uint32_t zero_words[L3_OUT_WORDS] = {0u, 0u, 0u, 0u};
    const uint32_t *old = zero_words;
    int have_old = 0;

    if (ctx->l3_outputs_seen >= L3_WINDOW_TICKS) {
        old = ctx->gap_hist[ctx->gap_head];
        have_old = 1;
    }

    for (int c = 0; c < GAP_CHANNELS; ++c) {
        int16_t delta = (get_bit(l3_out, c) ? 1 : -1);
        if (have_old) {
            delta = (int16_t)(delta - (get_bit(old, c) ? 1 : -1));
        }
        ctx->gap_acc[c] = (int16_t)(ctx->gap_acc[c] + delta);
    }

    memcpy(ctx->gap_hist[ctx->gap_head], l3_out, sizeof(uint32_t) * L3_OUT_WORDS);
    ctx->gap_head++;
    if (ctx->gap_head >= L3_WINDOW_TICKS) {
        ctx->gap_head = 0;
    }
    ctx->l3_outputs_seen++;
}

static void run_fc(const ModelCtx *ctx, int32_t out_logits[NUM_CLASSES]) {
    int16_t fc1_out[FC_HIDDEN_DIM];

    for (int h = 0; h < FC_HIDDEN_DIM; ++h) {
        int32_t acc = 0;
        const int8_t *w = &FC1_WEIGHTS[h * FC_INPUT_DIM];
        for (int i = 0; i < FC_INPUT_DIM; ++i) {
            acc += (int32_t)ctx->gap_acc[i] * (int32_t)w[i];
        }
        acc = mul_shift_round(acc, FC1_OUT_MULT, FC1_OUT_SHIFT);
        acc += FC1_BIAS[h];
        if (acc < 0) {
            acc = 0;
        }
        if (acc > 127) {
            acc = 127;
        }
        fc1_out[h] = (int16_t)acc;
    }

    for (int c = 0; c < NUM_CLASSES; ++c) {
        int32_t acc = 0;
        const int8_t *w = &FC2_WEIGHTS[c * FC_HIDDEN_DIM];
        for (int i = 0; i < FC_HIDDEN_DIM; ++i) {
            acc += (int32_t)fc1_out[i] * (int32_t)w[i];
        }
        acc = mul_shift_round(acc, FC2_OUT_MULT, FC2_OUT_SHIFT);
        acc += FC2_BIAS[c];
        out_logits[c] = acc;
    }
}

static void l3_step(ModelCtx *ctx, const uint32_t l2_bin[L3_IN_WORDS]) {
    uint32_t l3_out[L3_OUT_WORDS];

    ctx->l3_head++;
    if (ctx->l3_head >= L3_BUF_SIZE) {
        ctx->l3_head = 0;
    }
    memcpy(ctx->l3_buf[ctx->l3_head], l2_bin, sizeof(uint32_t) * L3_IN_WORDS);

    l3_conv(ctx, l3_out);
    gap_update(ctx, l3_out);
}

static void l2_step(ModelCtx *ctx, const int16_t l1_out[L1_OUT_CH]) {
    int idx = (int)(ctx->l1_out_count - 1u);

    ctx->l2_head++;
    if (ctx->l2_head >= L2_KERNEL_SIZE) {
        ctx->l2_head = 0;
    }
    memcpy(&ctx->l2_buf[ctx->l2_head * L2_IN_CH], l1_out, sizeof(int16_t) * L2_IN_CH);

    if ((idx & 1u) == 0u) {
        return;
    }

    {
        int conv_idx = idx >> 1;
        int16_t conv_out[L2_OUT_CH];
        l2_conv(ctx, conv_out);
        if ((conv_idx & 1) == 0) {
            memcpy(ctx->l2_pool_temp, conv_out, sizeof(ctx->l2_pool_temp));
            return;
        }

        {
            int16_t pooled[L2_OUT_CH];
            uint32_t packed[L3_IN_WORDS];
            for (int i = 0; i < L2_OUT_CH; ++i) {
                pooled[i] = avg_div2_round(ctx->l2_pool_temp[i], conv_out[i]);
            }
            l2_pack_binary(pooled, packed);
            ctx->l2_out_count++;
            if ((ctx->l2_out_count & 1u) == 0u) {
                l3_step(ctx, packed);
            }
        }
    }
}

static void l1_step(ModelCtx *ctx, int16_t norm_sample) {
    ctx->l1_head++;
    if (ctx->l1_head >= L1_BUF_SIZE) {
        ctx->l1_head = 0;
    }
    ctx->l1_buf[ctx->l1_head] = norm_sample;

    if ((ctx->sample_count & 1u) == 0u) {
        return;
    }

    {
        int16_t conv_out[L1_OUT_CH];
        l1_conv(ctx, conv_out);
        if ((ctx->sample_count & 3u) == 1u) {
            memcpy(ctx->l1_pool_temp, conv_out, sizeof(ctx->l1_pool_temp));
            return;
        }

        {
            int16_t pooled[L1_OUT_CH];
            for (int i = 0; i < L1_OUT_CH; ++i) {
                pooled[i] = avg_div2_round(ctx->l1_pool_temp[i], conv_out[i]);
            }
            ctx->l1_out_count++;
            l2_step(ctx, pooled);
        }
    }
}

void model_init(ModelCtx *ctx) {
    if (!ctx) {
        return;
    }
    memset(ctx, 0, sizeof(*ctx));
    ctx->l1_head = (uint8_t)(L1_BUF_SIZE - 1);
    ctx->l2_head = (uint8_t)(L2_KERNEL_SIZE - 1);
    ctx->l3_head = (uint8_t)(L3_BUF_SIZE - 1);
}

bool model_process_sample(ModelCtx *ctx, int16_t sample, int32_t out_logits[NUM_CLASSES]) {
    int16_t hp_sample;
    int16_t norm_sample;
    bool has_logits = false;

    if (!ctx) {
        return false;
    }

    hp_sample = highpass_sample(ctx, sample);
    if (ctx->warmup_seen < FILTER_WARMUP_SAMPLES) {
        ctx->warmup_seen++;
        ctx->decision_ready = 0;
        return false;
    }
    gate_update(ctx, hp_sample);
    norm_sample = normalize_sample(ctx, hp_sample);
    l1_step(ctx, norm_sample);

    if (ctx->decision_ready && ctx->last_window_kept && ctx->l3_outputs_seen >= L3_WINDOW_TICKS && out_logits) {
        run_fc(ctx, out_logits);
        has_logits = true;
    }

    ctx->sample_count++;
    return has_logits;
}
