#include "snn_core.h"
#include "snn_weights.h"

#include <math.h>
#include <string.h>

static inline float relu_f(float v) {
    return v > 0.0f ? v : 0.0f;
}

static void linear_layer(
    const float *x,
    int in_dim,
    const float *W,
    const float *b,
    int out_dim,
    float *y,
    int apply_relu
) {
    int o, i;
    for (o = 0; o < out_dim; o++) {
        float acc = b[o];
        const float *row = W + o * in_dim;
        for (i = 0; i < in_dim; i++) {
            acc += row[i] * x[i];
        }
        y[o] = apply_relu ? relu_f(acc) : acc;
    }
}

static void local_gine_update(
    const float s_self[SNN_HIDDEN_DIM],
    const snn_neighbor_msg_t *nbrs,
    int num_nbrs,
    int layer_idx,
    int substep_idx,
    const float *eW,
    const float *eb,
    float eps,
    const float *m0W,
    const float *m0b,
    const float *m2W,
    const float *m2b,
    float out[SNN_HIDDEN_DIM]
) {
    float agg[SNN_HIDDEN_DIM];
    float e_emb[SNN_HIDDEN_DIM];
    float comb[SNN_HIDDEN_DIM];
    float mid[SNN_HIDDEN_DIM];
    int j, c;

    memset(agg, 0, sizeof(agg));

    if (num_nbrs > 0) {
        for (j = 0; j < num_nbrs; j++) {
            linear_layer(nbrs[j].edge_attr, SNN_EDGE_DIM, eW, eb, SNN_HIDDEN_DIM, e_emb, 1);
            for (c = 0; c < SNN_HIDDEN_DIM; c++) {
                float s_val = 0.0f;
                if (layer_idx == 1) {
                    s_val = (substep_idx == 0) ? 0.0f : (float)nbrs[j].s2_trace[substep_idx - 1][c];
                } else {
                    s_val = (float)nbrs[j].s1_trace[substep_idx][c];
                }
                agg[c] += relu_f(s_val + e_emb[c]);
            }
        }
    } else {
        /* Isolated node matches build_local_graph_tensors dummy self-loop */
        static const float dummy_e[SNN_EDGE_DIM] = {0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f};
        linear_layer(dummy_e, SNN_EDGE_DIM, eW, eb, SNN_HIDDEN_DIM, e_emb, 1);
        for (c = 0; c < SNN_HIDDEN_DIM; c++) {
            agg[c] = relu_f(s_self[c] + e_emb[c]);
        }
    }

    for (c = 0; c < SNN_HIDDEN_DIM; c++) {
        comb[c] = (1.0f + eps) * s_self[c] + agg[c];
    }
    linear_layer(comb, SNN_HIDDEN_DIM, m0W, m0b, SNN_HIDDEN_DIM, mid, 1);
    linear_layer(mid, SNN_HIDDEN_DIM, m2W, m2b, SNN_HIDDEN_DIM, out, 0);
}

void snn_state_init(snn_node_state_t *st, uint8_t node_id) {
    memset(st, 0, sizeof(*st));
    st->node_id = node_id;
}

void snn_node_step(
    snn_node_state_t *st,
    const float x_self[SNN_NODE_DIM],
    const snn_neighbor_msg_t *nbrs,
    int num_nbrs,
    float dt_s,
    float logits_out[SNN_NUM_ROLES],
    float fr_l2_out[SNN_HIDDEN_DIM]
) {
    float decay = expf(-dt_s / 5.0f);
    float enc0[SNN_HIDDEN_DIM];
    float x_enc[SNN_HIDDEN_DIM];
    float s1[SNN_HIDDEN_DIM];
    float s2[SNN_HIDDEN_DIM];
    float s2_sum[SNN_HIDDEN_DIM];
    float h1[SNN_HIDDEN_DIM];
    float h2[SNN_HIDDEN_DIM];
    float rh0[SNN_HIDDEN_DIM / 2];
    int c, k;

    if (num_nbrs > SNN_MAX_NEIGHBORS) {
        num_nbrs = SNN_MAX_NEIGHBORS;
    }

    for (c = 0; c < SNN_HIDDEN_DIM; c++) {
        st->u1[c] *= decay;
        st->u2[c] *= decay;
    }

    linear_layer(x_self, SNN_NODE_DIM, W_encoder_0_weight, W_encoder_0_bias, SNN_HIDDEN_DIM, enc0, 1);
    linear_layer(enc0, SNN_HIDDEN_DIM, W_encoder_2_weight, W_encoder_2_bias, SNN_HIDDEN_DIM, x_enc, 0);

    memset(s2, 0, sizeof(s2));
    memset(s2_sum, 0, sizeof(s2_sum));

    for (k = 0; k < SNN_NUM_SUBSTEPS; k++) {
        local_gine_update(
            s2, nbrs, num_nbrs, 1, k,
            W_gine1_edge_proj_0_weight, W_gine1_edge_proj_0_bias, W_gine1_eps[0],
            W_gine1_mlp_0_weight, W_gine1_mlp_0_bias, W_gine1_mlp_2_weight, W_gine1_mlp_2_bias,
            h1
        );
        for (c = 0; c < SNN_HIDDEN_DIM; c++) {
            float u = 0.85f * st->u1[c] + x_enc[c] + h1[c];
            float spk = (u >= 1.0f) ? 1.0f : 0.0f;
            st->u1[c] = u - spk;
            s1[c] = spk;
            st->last_s1[k][c] = (uint8_t)(spk > 0.5f ? 1 : 0);
        }

        local_gine_update(
            s1, nbrs, num_nbrs, 2, k,
            W_gine2_edge_proj_0_weight, W_gine2_edge_proj_0_bias, W_gine2_eps[0],
            W_gine2_mlp_0_weight, W_gine2_mlp_0_bias, W_gine2_mlp_2_weight, W_gine2_mlp_2_bias,
            h2
        );
        for (c = 0; c < SNN_HIDDEN_DIM; c++) {
            float u = 0.85f * st->u2[c] + x_enc[c] + h2[c];
            float spk = (u >= 1.0f) ? 1.0f : 0.0f;
            st->u2[c] = u - spk;
            s2[c] = spk;
            s2_sum[c] += spk;
            st->last_s2[k][c] = (uint8_t)(spk > 0.5f ? 1 : 0);
        }
    }

    for (c = 0; c < SNN_HIDDEN_DIM; c++) {
        fr_l2_out[c] = s2_sum[c] * (1.0f / (float)SNN_NUM_SUBSTEPS);
    }

    linear_layer(fr_l2_out, SNN_HIDDEN_DIM, W_role_head_0_weight, W_role_head_0_bias, SNN_HIDDEN_DIM / 2, rh0, 1);
    linear_layer(rh0, SNN_HIDDEN_DIM / 2, W_role_head_2_weight, W_role_head_2_bias, SNN_NUM_ROLES, logits_out, 0);
}

float snn_score_task(const float fr_l2[SNN_HIDDEN_DIM], const float task_feat[SNN_TASK_DIM]) {
    float inp[SNN_HIDDEN_DIM + SNN_TASK_DIM];
    float mid[SNN_HIDDEN_DIM / 2];
    float out[1];
    memcpy(inp, fr_l2, SNN_HIDDEN_DIM * sizeof(float));
    memcpy(inp + SNN_HIDDEN_DIM, task_feat, SNN_TASK_DIM * sizeof(float));
    linear_layer(inp, SNN_HIDDEN_DIM + SNN_TASK_DIM, W_task_head_0_weight, W_task_head_0_bias, SNN_HIDDEN_DIM / 2, mid, 1);
    linear_layer(mid, SNN_HIDDEN_DIM / 2, W_task_head_2_weight, W_task_head_2_bias, 1, out, 0);
    return out[0];
}

int snn_argmax_role(const float logits[SNN_NUM_ROLES]) {
    int best = 0;
    int i;
    for (i = 1; i < SNN_NUM_ROLES; i++) {
        if (logits[i] > logits[best]) {
            best = i;
        }
    }
    return best;
}

/* Standard IEEE 802.3 CRC32 truncated to 16 bits (matches Python zlib.crc32 & 0xFFFF) */
uint16_t snn_crc16(const uint8_t *data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    size_t i;
    int b;
    for (i = 0; i < len; i++) {
        crc ^= (uint32_t)data[i];
        for (b = 0; b < 8; b++) {
            uint32_t mask = -(crc & 1u);
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return (uint16_t)((~crc) & 0xFFFFu);
}

uint16_t snn_f32_to_f16(float value) {
    uint32_t x;
    uint32_t sign, exp, mant;
    memcpy(&x, &value, sizeof(x));
    sign = (x >> 16) & 0x8000u;
    exp = (x >> 23) & 0xFFu;
    mant = x & 0x007FFFFFu;

    if (exp == 0xFFu) {
        return (uint16_t)(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    int new_exp = (int)exp - 127 + 15;
    if (new_exp >= 31) {
        return (uint16_t)(sign | 0x7C00u);
    }
    if (new_exp <= 0) {
        if (new_exp < -10) {
            return (uint16_t)sign;
        }
        mant = (mant | 0x00800000u) >> (1 - new_exp);
        return (uint16_t)(sign | ((mant + 0x00001000u) >> 13));
    }
    return (uint16_t)(sign | ((uint32_t)new_exp << 10) | ((mant + 0x00001000u) >> 13));
}

float snn_f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out;
    float f;

    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    memcpy(&f, &out, sizeof(f));
    return f;
}

static void pack_bits_4x64(const uint8_t src[SNN_NUM_SUBSTEPS][SNN_HIDDEN_DIM], uint8_t dst[32]) {
    int k, byte_idx, bit;
    for (k = 0; k < 4; k++) {
        for (byte_idx = 0; byte_idx < 8; byte_idx++) {
            uint8_t v = 0;
            for (bit = 0; bit < 8; bit++) {
                if (src[k][byte_idx * 8 + bit]) {
                    v |= (uint8_t)(1u << (7 - bit)); /* MSB-first matches numpy.packbits */
                }
            }
            dst[k * 8 + byte_idx] = v;
        }
    }
}

static void unpack_bits_4x64(const uint8_t src[32], uint8_t dst[SNN_NUM_SUBSTEPS][SNN_HIDDEN_DIM]) {
    int k, byte_idx, bit;
    for (k = 0; k < 4; k++) {
        for (byte_idx = 0; byte_idx < 8; byte_idx++) {
            uint8_t v = src[k * 8 + byte_idx];
            for (bit = 0; bit < 8; bit++) {
                dst[k][byte_idx * 8 + bit] = (uint8_t)((v >> (7 - bit)) & 1u);
            }
        }
    }
}

int snn_encode_spike_packet(
    uint8_t neighbor_id,
    uint16_t seq,
    const float edge_attr[SNN_EDGE_DIM],
    const uint8_t s1_trace[SNN_NUM_SUBSTEPS][SNN_HIDDEN_DIM],
    const uint8_t s2_trace[SNN_NUM_SUBSTEPS][SNN_HIDDEN_DIM],
    uint8_t out_buf[SPIKE_PACKET_BYTES]
) {
    uint8_t crc_buf[SPIKE_PACKET_BYTES - 2];
    int i;
    uint16_t crc;

    out_buf[0] = 'N';
    out_buf[1] = 'M';
    out_buf[2] = (uint8_t)(seq & 0xFFu);
    out_buf[3] = (uint8_t)((seq >> 8) & 0xFFu);
    out_buf[6] = neighbor_id;

    for (i = 0; i < SNN_EDGE_DIM; i++) {
        uint16_t h = snn_f32_to_f16(edge_attr[i]);
        out_buf[7 + 2 * i] = (uint8_t)(h & 0xFFu);
        out_buf[7 + 2 * i + 1] = (uint8_t)((h >> 8) & 0xFFu);
    }

    pack_bits_4x64(s1_trace, out_buf + 19);
    pack_bits_4x64(s2_trace, out_buf + 51);

    /* CRC over magic + seq + body (skipping bytes 4..5 where crc sits) */
    memcpy(crc_buf, out_buf, 4);
    memcpy(crc_buf + 4, out_buf + 6, SPIKE_PACKET_BYTES - 6);
    crc = snn_crc16(crc_buf, SPIKE_PACKET_BYTES - 2);
    out_buf[4] = (uint8_t)(crc & 0xFFu);
    out_buf[5] = (uint8_t)((crc >> 8) & 0xFFu);
    return SPIKE_PACKET_BYTES;
}

int snn_decode_spike_packet(
    const uint8_t raw_buf[SPIKE_PACKET_BYTES],
    snn_neighbor_msg_t *msg_out
) {
    uint8_t crc_buf[SPIKE_PACKET_BYTES - 2];
    uint16_t seq, crc_wire, crc_calc;
    int i;

    if (raw_buf[0] != 'N' || raw_buf[1] != 'M') {
        return -1;
    }
    seq = (uint16_t)((uint16_t)raw_buf[2] | ((uint16_t)raw_buf[3] << 8));
    crc_wire = (uint16_t)((uint16_t)raw_buf[4] | ((uint16_t)raw_buf[5] << 8));

    memcpy(crc_buf, raw_buf, 4);
    memcpy(crc_buf + 4, raw_buf + 6, SPIKE_PACKET_BYTES - 6);
    crc_calc = snn_crc16(crc_buf, SPIKE_PACKET_BYTES - 2);
    if (crc_calc != crc_wire) {
        return -2;
    }

    msg_out->seq = seq;
    msg_out->neighbor_id = raw_buf[6];
    for (i = 0; i < SNN_EDGE_DIM; i++) {
        uint16_t h = (uint16_t)((uint16_t)raw_buf[7 + 2 * i] | ((uint16_t)raw_buf[7 + 2 * i + 1] << 8));
        msg_out->edge_attr[i] = snn_f16_to_f32(h);
    }
    unpack_bits_4x64(raw_buf + 19, msg_out->s1_trace);
    unpack_bits_4x64(raw_buf + 51, msg_out->s2_trace);
    return 0;
}
