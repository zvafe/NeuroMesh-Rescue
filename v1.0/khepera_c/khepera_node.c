/*
 * Standalone pure-C99 decentralized NeuroMesh SNN node for K-Team Khepera IV
 * (ARM Cortex-A8 @ 800 MHz, Angstrom Linux 2.6.34, GCC 4.3.3) and Linux HIL loopback.
 *
 * Exchanges:
 *   1. Exact 83-byte bit-packed CT-LIF binary spike packets (magic "NM", CRC16)
 *   2. Compact 24-byte multi-hop target / relay / task-release frames (magic "NR")
 *
 * Build for host HIL:     make host
 * Build for Khepera IV:   make khepera  (enables -DUSE_LIBKHEPERA)
 */

#define _POSIX_C_SOURCE 200809L

#include "snn_core.h"

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <netinet/in.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#ifdef USE_LIBKHEPERA
#include <khepera/khepera.h>
#endif

#define MAX_PEERS 8
#define RELAY_FRAME_BYTES 24
#define TAU_HB_S 1.5f
#define THETA_DEAD 0.25f

/* Multi-hop control/data frame (24 B) */
#define MSG_TARGET_REPORT 1
#define MSG_TARGET_ACK    2
#define MSG_TASK_RELEASE  3
#define MSG_SOS_IMMOB     4

typedef struct {
    uint8_t node_id;
    char ip[64];
    uint16_t port;
    float x;
    float y;
    float liveness;
    double last_rx_s;
    int alive;
    snn_neighbor_msg_t last_spike;
    int has_spike;
} peer_entry_t;

static volatile sig_atomic_t g_stop = 0;

static void handle_signal(int sig) {
    (void)sig;
    g_stop = 1;
}

static double now_monotonic_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void sleep_ms(int ms) {
    struct timespec req;
    req.tv_sec = ms / 1000;
    req.tv_nsec = (long)(ms % 1000) * 1000000L;
    nanosleep(&req, NULL);
}

static void apply_wheel_speeds(int left_speed, int right_speed) {
#ifdef USE_LIBKHEPERA
    /* Real Khepera IV PID speed command (units: pulses/10ms, range [-1200, 1200]) */
    extern knet_dev_t *dsPic;
    if (dsPic != NULL) {
        kh4_set_speed(left_speed, right_speed, dsPic);
    }
#else
    (void)left_speed;
    (void)right_speed;
#endif
}

static int encode_relay_frame(
    uint8_t msg_type,
    uint8_t src_id,
    uint8_t dst_id,
    uint8_t hop_count,
    uint16_t seq,
    uint8_t target_id,
    float x,
    float y,
    uint8_t out[RELAY_FRAME_BYTES]
) {
    memset(out, 0, RELAY_FRAME_BYTES);
    out[0] = 'N';
    out[1] = 'R';
    out[2] = msg_type;
    out[3] = src_id;
    out[4] = dst_id;
    out[5] = hop_count;
    out[6] = (uint8_t)(seq & 0xFFu);
    out[7] = (uint8_t)((seq >> 8) & 0xFFu);
    out[8] = target_id;
    memcpy(out + 10, &x, sizeof(float));
    memcpy(out + 14, &y, sizeof(float));
    {
        uint16_t crc = snn_crc16(out, 22);
        out[22] = (uint8_t)(crc & 0xFFu);
        out[23] = (uint8_t)((crc >> 8) & 0xFFu);
    }
    return RELAY_FRAME_BYTES;
}

static int decode_relay_frame(
    const uint8_t in[RELAY_FRAME_BYTES],
    uint8_t *msg_type,
    uint8_t *src_id,
    uint8_t *dst_id,
    uint8_t *hop_count,
    uint16_t *seq,
    uint8_t *target_id,
    float *x,
    float *y
) {
    uint16_t crc_wire, crc_calc;
    if (in[0] != 'N' || in[1] != 'R') return -1;
    crc_wire = (uint16_t)((uint16_t)in[22] | ((uint16_t)in[23] << 8));
    crc_calc = snn_crc16(in, 22);
    if (crc_wire != crc_calc) return -2;
    *msg_type = in[2];
    *src_id = in[3];
    *dst_id = in[4];
    *hop_count = in[5];
    *seq = (uint16_t)((uint16_t)in[6] | ((uint16_t)in[7] << 8));
    *target_id = in[8];
    memcpy(x, in + 10, sizeof(float));
    memcpy(y, in + 14, sizeof(float));
    return 0;
}

static void send_udp_peer(int sock, const peer_entry_t *p, const uint8_t *buf, size_t len) {
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons(p->port);
    if (inet_pton(AF_INET, p->ip, &addr.sin_addr) == 1) {
        (void)sendto(sock, buf, len, 0, (const struct sockaddr *)&addr, sizeof(addr));
    }
}

int main(int argc, char **argv) {
    uint8_t node_id = 1;
    uint16_t listen_port = 15001;
    float pos_x = 1.0f, pos_y = 2.5f;
    float r_comm_m = 1.2f;
    int ticks = 100;
    int tick_ms = 50;
    int is_portal = 0;
    int immobilize_at_tick = -1;
    int emit_target_at_tick = -1;
    const char *csv_path = NULL;

    peer_entry_t peers[MAX_PEERS];
    int num_peers = 0;
    int i, sock, flags;
    struct sockaddr_in bind_addr;
    snn_node_state_t snn_st;
    FILE *csv = NULL;

    memset(peers, 0, sizeof(peers));

    for (i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--id") == 0 && i + 1 < argc) {
            node_id = (uint8_t)atoi(argv[++i]);
        } else if (strcmp(argv[i], "--port") == 0 && i + 1 < argc) {
            listen_port = (uint16_t)atoi(argv[++i]);
        } else if (strcmp(argv[i], "--x") == 0 && i + 1 < argc) {
            pos_x = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--y") == 0 && i + 1 < argc) {
            pos_y = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--rcomm") == 0 && i + 1 < argc) {
            r_comm_m = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--ticks") == 0 && i + 1 < argc) {
            ticks = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--tick-ms") == 0 && i + 1 < argc) {
            tick_ms = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--portal") == 0) {
            is_portal = 1;
        } else if (strcmp(argv[i], "--immobilize-at") == 0 && i + 1 < argc) {
            immobilize_at_tick = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--emit-target-at") == 0 && i + 1 < argc) {
            emit_target_at_tick = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--csv") == 0 && i + 1 < argc) {
            csv_path = argv[++i];
        } else if (strcmp(argv[i], "--peer") == 0 && i + 1 < argc && num_peers < MAX_PEERS) {
            /* Format: id:ip:port:x:y */
            int pid = 0, pport = 0;
            float px = 0.0f, py = 0.0f;
            char pip[64];
            if (sscanf(argv[++i], "%d:%63[^:]:%d:%f:%f", &pid, pip, &pport, &px, &py) == 5) {
                peers[num_peers].node_id = (uint8_t)pid;
                strncpy(peers[num_peers].ip, pip, sizeof(peers[num_peers].ip) - 1);
                peers[num_peers].port = (uint16_t)pport;
                peers[num_peers].x = px;
                peers[num_peers].y = py;
                peers[num_peers].liveness = 0.0f;
                peers[num_peers].alive = 0;
                num_peers++;
            }
        }
    }

    signal(SIGINT, handle_signal);
    signal(SIGTERM, handle_signal);

    sock = socket(AF_INET, SOCK_DGRAM, 0);
    if (sock < 0) {
        perror("socket");
        return 1;
    }
    {
        int reuse = 1;
        setsockopt(sock, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
    }
    memset(&bind_addr, 0, sizeof(bind_addr));
    bind_addr.sin_family = AF_INET;
    bind_addr.sin_addr.s_addr = INADDR_ANY;
    bind_addr.sin_port = htons(listen_port);
    if (bind(sock, (struct sockaddr *)&bind_addr, sizeof(bind_addr)) < 0) {
        perror("bind");
        close(sock);
        return 1;
    }
    flags = fcntl(sock, F_GETFL, 0);
    fcntl(sock, F_SETFL, flags | O_NONBLOCK);

    snn_state_init(&snn_st, node_id);

    if (csv_path != NULL) {
        csv = fopen(csv_path, "w");
        if (csv != NULL) {
            fprintf(csv, "tick,t_s,node_id,immobilized,role,wheel_l,wheel_r,live_nbrs,evictions,rx_spikes,crc_err,fwd_frames,portal_rx_targets,acks_rx,reclaimed_tasks,step_ms\n");
        }
    }

    {
        double t0 = now_monotonic_s();
        double prev_t = t0;
        int tick;
        int immobilized = 0;
        int total_evictions = 0;
        int total_rx_spikes = 0;
        int total_crc_err = 0;
        int total_fwd = 0;
        int portal_rx_targets = 0;
        int acks_rx = 0;
        int reclaimed_tasks = 0;
        uint16_t relay_seq = 0;
        uint16_t seen_seq[64];
        int seen_count = 0;

        for (tick = 0; tick < ticks && !g_stop; tick++) {
            double t_now = now_monotonic_s();
            float dt_s = (float)(t_now - prev_t);
            if (dt_s <= 0.0f) dt_s = (float)tick_ms * 0.001f;
            prev_t = t_now;

            /* Trigger simulated rollover/immobilization drill if scheduled */
            if (immobilize_at_tick >= 0 && tick == immobilize_at_tick && !immobilized) {
                uint8_t fbuf[RELAY_FRAME_BYTES];
                immobilized = 1;
                apply_wheel_speeds(0, 0);
                relay_seq++;
                encode_relay_frame(MSG_SOS_IMMOB, node_id, 255, 0, relay_seq, node_id, pos_x, pos_y, fbuf);
                for (i = 0; i < num_peers; i++) {
                    float d = hypotf(peers[i].x - pos_x, peers[i].y - pos_y);
                    if (d <= r_comm_m) send_udp_peer(sock, &peers[i], fbuf, RELAY_FRAME_BYTES);
                }
            }

            /* Emit target report if scheduled */
            if (emit_target_at_tick >= 0 && tick == emit_target_at_tick) {
                uint8_t fbuf[RELAY_FRAME_BYTES];
                relay_seq++;
                encode_relay_frame(MSG_TARGET_REPORT, node_id, 0, 0, relay_seq, 1, pos_x, pos_y, fbuf);
                for (i = 0; i < num_peers; i++) {
                    float d = hypotf(peers[i].x - pos_x, peers[i].y - pos_y);
                    if (d <= r_comm_m) send_udp_peer(sock, &peers[i], fbuf, RELAY_FRAME_BYTES);
                }
            }

            /* 1. Drain incoming UDP packets */
            for (;;) {
                uint8_t rx[256];
                ssize_t n = recvfrom(sock, rx, sizeof(rx), 0, NULL, NULL);
                if (n < 0) {
                    if (errno == EAGAIN || errno == EWOULDBLOCK) break;
                    break;
                }
                if (n == SPIKE_PACKET_BYTES && rx[0] == 'N' && rx[1] == 'M') {
                    snn_neighbor_msg_t msg;
                    if (snn_decode_spike_packet(rx, &msg) == 0) {
                        total_rx_spikes++;
                        for (i = 0; i < num_peers; i++) {
                            if (peers[i].node_id == msg.neighbor_id) {
                                float d = hypotf(peers[i].x - pos_x, peers[i].y - pos_y);
                                if (d <= r_comm_m) {
                                    peers[i].liveness = 1.0f;
                                    peers[i].last_rx_s = t_now;
                                    peers[i].alive = 1;
                                    peers[i].last_spike = msg;
                                    peers[i].has_spike = 1;
                                }
                            }
                        }
                    } else {
                        total_crc_err++;
                    }
                } else if (n == RELAY_FRAME_BYTES && rx[0] == 'N' && rx[1] == 'R') {
                    uint8_t mt, src, dst, hops, tid;
                    uint16_t fseq;
                    float fx, fy;
                    if (decode_relay_frame(rx, &mt, &src, &dst, &hops, &fseq, &tid, &fx, &fy) == 0) {
                        uint16_t key = (uint16_t)(((uint16_t)mt << 12) ^ ((uint16_t)src << 8) ^ fseq);
                        int dup = 0;
                        for (i = 0; i < seen_count; i++) {
                            if (seen_seq[i] == key) { dup = 1; break; }
                        }
                        if (!dup) {
                            if (seen_count < 64) seen_seq[seen_count++] = key;
                            if (mt == MSG_TARGET_REPORT) {
                                if (is_portal && dst == node_id) {
                                    uint8_t ack[RELAY_FRAME_BYTES];
                                    portal_rx_targets++;
                                    relay_seq++;
                                    encode_relay_frame(MSG_TARGET_ACK, node_id, src, 0, relay_seq, tid, pos_x, pos_y, ack);
                                    for (i = 0; i < num_peers; i++) {
                                        float d = hypotf(peers[i].x - pos_x, peers[i].y - pos_y);
                                        if (d <= r_comm_m) send_udp_peer(sock, &peers[i], ack, RELAY_FRAME_BYTES);
                                    }
                                } else if (hops < 6) {
                                    /* Forward multi-hop even if this robot is IMMOBILIZED_RELAY */
                                    uint8_t fwd[RELAY_FRAME_BYTES];
                                    encode_relay_frame(mt, src, dst, (uint8_t)(hops + 1), fseq, tid, fx, fy, fwd);
                                    for (i = 0; i < num_peers; i++) {
                                        float d = hypotf(peers[i].x - pos_x, peers[i].y - pos_y);
                                        if (d <= r_comm_m && peers[i].node_id != src) {
                                            send_udp_peer(sock, &peers[i], fwd, RELAY_FRAME_BYTES);
                                        }
                                    }
                                    total_fwd++;
                                }
                            } else if (mt == MSG_TARGET_ACK) {
                                if (dst == node_id) {
                                    acks_rx++;
                                } else if (hops < 6) {
                                    uint8_t fwd[RELAY_FRAME_BYTES];
                                    encode_relay_frame(mt, src, dst, (uint8_t)(hops + 1), fseq, tid, fx, fy, fwd);
                                    for (i = 0; i < num_peers; i++) {
                                        float d = hypotf(peers[i].x - pos_x, peers[i].y - pos_y);
                                        if (d <= r_comm_m && peers[i].node_id != src) {
                                            send_udp_peer(sock, &peers[i], fwd, RELAY_FRAME_BYTES);
                                        }
                                    }
                                    total_fwd++;
                                }
                            } else if (mt == MSG_SOS_IMMOB || mt == MSG_TASK_RELEASE) {
                                if (!is_portal && !immobilized && src != node_id) {
                                    reclaimed_tasks++;
                                }
                            }
                        }
                    } else {
                        total_crc_err++;
                    }
                }
            }

            /* 2. Exponential heartbeat liveness decay & watchdog eviction */
            {
                snn_neighbor_msg_t active_nbrs[SNN_MAX_NEIGHBORS];
                int n_active = 0;
                float decay = expf(-dt_s / TAU_HB_S);

                for (i = 0; i < num_peers; i++) {
                    if (peers[i].alive) {
                        if (t_now - peers[i].last_rx_s > 0.001) {
                            peers[i].liveness *= decay;
                        }
                        if (peers[i].liveness < THETA_DEAD) {
                            peers[i].alive = 0;
                            peers[i].has_spike = 0;
                            total_evictions++;
                            if (!is_portal && !immobilized) {
                                reclaimed_tasks++;
                            }
                        } else if (peers[i].has_spike && n_active < SNN_MAX_NEIGHBORS) {
                            active_nbrs[n_active] = peers[i].last_spike;
                            active_nbrs[n_active].edge_attr[2] = peers[i].liveness;
                            n_active++;
                        }
                    }
                }

                /* 3. Run local 1-node CT-LIF SNN forward pass */
                {
                    float x_self[SNN_NODE_DIM] = {
                        pos_x / 5.0f, pos_y / 5.0f, 0.0f, 1.0f,
                        0.05f, 0.0f, 0.95f, immobilized ? 0.0f : 1.0f,
                        0.0f, is_portal ? 0.0f : 0.2f, 0.25f, 0.0f
                    };
                    float logits[SNN_NUM_ROLES];
                    float fr_l2[SNN_HIDDEN_DIM];
                    double ts0 = now_monotonic_s();
                    int role;
                    int wl = 0, wr = 0;

                    snn_node_step(&snn_st, x_self, active_nbrs, n_active, dt_s, logits, fr_l2);
                    {
                        double step_ms = (now_monotonic_s() - ts0) * 1000.0;
                        role = snn_argmax_role(logits);

                        if (is_portal || immobilized) {
                            wl = 0;
                            wr = 0;
                        } else if (role == ROLE_RELAY) {
                            wl = 0;
                            wr = 0;
                        } else {
                            wl = 150;
                            wr = 150;
                        }
                        apply_wheel_speeds(wl, wr);

                        /* 4. Broadcast 83-byte bit-packed binary spike packet to 1-hop RF peers */
                        snn_st.seq++;
                        for (i = 0; i < num_peers; i++) {
                            float d = hypotf(peers[i].x - pos_x, peers[i].y - pos_y);
                            if (d <= r_comm_m) {
                                float ea[SNN_EDGE_DIM] = {
                                    d / r_comm_m, 1.0f, 1.0f, 0.0f,
                                    is_portal ? 0.0f : 0.2f, immobilized ? 0.0f : 1.0f
                                };
                                uint8_t pkt[SPIKE_PACKET_BYTES];
                                snn_encode_spike_packet(
                                    node_id, snn_st.seq, ea, snn_st.last_s1, snn_st.last_s2, pkt
                                );
                                send_udp_peer(sock, &peers[i], pkt, SPIKE_PACKET_BYTES);
                            }
                        }

                        if (csv != NULL) {
                            fprintf(
                                csv,
                                "%d,%.4f,%u,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%.4f\n",
                                tick, t_now - t0, (unsigned)node_id, immobilized, role,
                                wl, wr, n_active, total_evictions, total_rx_spikes, total_crc_err,
                                total_fwd, portal_rx_targets, acks_rx, reclaimed_tasks, step_ms
                            );
                            fflush(csv);
                        }
                    }
                }
            }

            sleep_ms(tick_ms);
        }
    }

    if (csv != NULL) fclose(csv);
    close(sock);
    return 0;
}
