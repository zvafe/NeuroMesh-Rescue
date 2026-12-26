#ifndef NEUROMESH_SNN_CORE_H
#define NEUROMESH_SNN_CORE_H

#include <stdint.h>
#include <stddef.h>

#define SNN_NODE_DIM      12
#define SNN_EDGE_DIM      6
#define SNN_TASK_DIM      6
#define SNN_HIDDEN_DIM    64
#define SNN_NUM_SUBSTEPS  4
#define SNN_NUM_ROLES     4
#define SNN_MAX_NEIGHBORS 16

#define SPIKE_PACKET_BYTES 83

typedef enum {
    ROLE_SCOUT   = 0,
    ROLE_RELAY   = 1,
    ROLE_MULE    = 2,
    ROLE_RETREAT = 3
} snn_role_t;

typedef struct {
    float u1[SNN_HIDDEN_DIM];
    float u2[SNN_HIDDEN_DIM];
    uint8_t last_s1[SNN_NUM_SUBSTEPS][SNN_HIDDEN_DIM];
    uint8_t last_s2[SNN_NUM_SUBSTEPS][SNN_HIDDEN_DIM];
    uint16_t seq;
    uint8_t node_id;
} snn_node_state_t;

typedef struct {
    uint8_t neighbor_id;
    uint16_t seq;
    float edge_attr[SNN_EDGE_DIM];
    uint8_t s1_trace[SNN_NUM_SUBSTEPS][SNN_HIDDEN_DIM];
    uint8_t s2_trace[SNN_NUM_SUBSTEPS][SNN_HIDDEN_DIM];
} snn_neighbor_msg_t;

void snn_state_init(snn_node_state_t *st, uint8_t node_id);

void snn_node_step(
    snn_node_state_t *st,
    const float x_self[SNN_NODE_DIM],
    const snn_neighbor_msg_t *nbrs,
    int num_nbrs,
    float dt_s,
    float logits_out[SNN_NUM_ROLES],
    float fr_l2_out[SNN_HIDDEN_DIM]
);

float snn_score_task(
    const float fr_l2[SNN_HIDDEN_DIM],
    const float task_feat[SNN_TASK_DIM]
);

int snn_argmax_role(const float logits[SNN_NUM_ROLES]);

uint16_t snn_crc16(const uint8_t *data, size_t len);
uint16_t snn_f32_to_f16(float value);
float snn_f16_to_f32(uint16_t h);

int snn_encode_spike_packet(
    uint8_t neighbor_id,
    uint16_t seq,
    const float edge_attr[SNN_EDGE_DIM],
    const uint8_t s1_trace[SNN_NUM_SUBSTEPS][SNN_HIDDEN_DIM],
    const uint8_t s2_trace[SNN_NUM_SUBSTEPS][SNN_HIDDEN_DIM],
    uint8_t out_buf[SPIKE_PACKET_BYTES]
);

int snn_decode_spike_packet(
    const uint8_t raw_buf[SPIKE_PACKET_BYTES],
    snn_neighbor_msg_t *msg_out
);

#endif /* NEUROMESH_SNN_CORE_H */
