/*
 * compass06_fast.c — Exact `bulk.Plate` spiral kinematics, 48-step native-pit
 * geometric carrier ladder, multi-threaded POSIX batch cluster synthesizer,
 * 16-variant 17PP drive-lock auditor, and physical NRZI level stream generator.
 */

#include "compass06_fast.h"
#include "hd_port.h"

#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

#define C06_PSN_BASE 0x00100000u

static double  g_ladder_um[C06_LADDER_STEPS];
static double  g_ladder_dp[C06_LADDER_STEPS];
static int32_t g_ladder_dbin[C06_LADDER_STEPS];
static double  g_ladder_dq[C06_LADDER_STEPS];
static double  g_dark_dp   = 0.0;
static int32_t g_dark_dbin = 0;
static double  g_dark_dq   = 0.0;
static hd_once_t g_c06_once = HD_ONCE_INIT;

static void c06_init_tables(void) {
    const double log_min  = log(C06_DARK_PERIOD_UM);
    const double log_span = log(C06_MAX_PERIOD_UM / C06_DARK_PERIOD_UM);
    for (int i = 0; i < C06_LADDER_STEPS; i++) {
        double p;
        if (i == 0) {
            p = C06_DARK_PERIOD_UM;
        } else if (i == C06_LADDER_STEPS - 1) {
            p = C06_MAX_PERIOD_UM;
        } else {
            p = exp(log_min + ((double)i / (double)(C06_LADDER_STEPS - 1)) * log_span);
        }
        g_ladder_um[i] = p;
        g_ladder_dp[i] = 0.0745 / p;
        bd_phase_bin(g_ladder_dp[i], &g_ladder_dbin[i], &g_ladder_dq[i]);
    }
    g_dark_dp   = g_ladder_dp[0];
    g_dark_dbin = g_ladder_dbin[0];
    g_dark_dq   = g_ladder_dq[0];
}

double c06_ladder_period_um(int32_t qidx) {
    hd_call_once(&g_c06_once, c06_init_tables);
    if (qidx <= 0) return g_ladder_um[0];
    if (qidx >= C06_LADDER_STEPS - 1) return g_ladder_um[C06_LADDER_STEPS - 1];
    return g_ladder_um[qidx];
}

int32_t c06_quantize_period_um(double period_um) {
    hd_call_once(&g_c06_once, c06_init_tables);
    if (!(period_um > C06_DARK_PERIOD_UM)) return 0;
    if (period_um >= C06_MAX_PERIOD_UM) return C06_LADDER_STEPS - 1;
    const double log_min  = log(C06_DARK_PERIOD_UM);
    const double log_span = log(C06_MAX_PERIOD_UM / C06_DARK_PERIOD_UM);
    long long q = llround(((log(period_um) - log_min) / log_span) * (double)(C06_LADDER_STEPS - 1));
    if (q < 0) q = 0;
    if (q >= C06_LADDER_STEPS) q = C06_LADDER_STEPS - 1;
    return (int32_t)q;
}

static inline uint32_t c06_phase_hash(uint32_t rub, uint32_t f, uint32_t g) {
    uint64_t x = ((uint64_t)rub << 32) ^ ((uint64_t)f << 16) ^ (uint64_t)g ^ 0x9E3779B97F4A7C15ULL;
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBULL;
    x ^= x >> 31;
    return (uint32_t)x;
}

void c06_xy_of_bit(const c06_spiral_spec_t *spec,
                   double s_cb,
                   double *out_x_mm,
                   double *out_y_mm,
                   double *out_q_turn) {
    const long double tau = 2.0L * acosl(-1.0L);
    const long double u   = (long double)spec->u;
    const long double v   = (long double)spec->v;
    const long double g   = v / tau;
    const long double s   = (long double)(s_cb >= 0.0 ? s_cb : 0.0);

    long double q = 2.0L * s / (tau * (u + sqrtl(u * u + 2.0L * g * s)));
    const long double a = hypotl(u, g);
    const long double asinh_u = asinhl(u / g);
    for (int it = 0; it < 4; it++) {
        long double r = u + v * q;
        long double b = hypotl(r, g);
        long double arc = 0.5L * (tau * q * (b + u * (r + u) / (a + b))
                                + g * (asinhl(r / g) - asinh_u));
        q -= (arc - s) / (tau * b);
    }
    if (q < 0.0L) q = 0.0L;

    const long double t_mm = (long double)spec->bit_nm * 1e-6L;
    const long double r_mm = (u + v * q) * t_mm;
    const long double q_frac = q - floorl(q);
    const long double ang = (long double)spec->handedness * tau * q_frac;

    if (out_x_mm) *out_x_mm = (double)(r_mm * cosl(ang));
    if (out_y_mm) *out_y_mm = (double)(r_mm * sinl(ang));
    if (out_q_turn) *out_q_turn = (double)q;
}

static int c06_synthesize_one_rub(bd_planner_t *pl,
                                  const c06_spiral_spec_t *spec,
                                  const uint8_t *grid_rgba,
                                  uint32_t rub,
                                  uint8_t *out_user_65536,
                                  int *out_was_active) {
    const uint32_t psn = C06_PSN_BASE + rub * BD_SECTORS;
    const double s_base = (double)rub * (double)BD_RUB_CBS;

    /* Fast radial bounds skip when the entire RUB lies outside [r_min_mm, r_max_mm] */
    double x0, y0, q0, x1, y1, q1;
    c06_xy_of_bit(spec, s_base, &x0, &y0, &q0);
    c06_xy_of_bit(spec, s_base + (double)BD_RUB_CBS, &x1, &y1, &q1);
    const double t_mm = spec->bit_nm * 1e-6;
    const double r0_mm = (spec->u + spec->v * q0) * t_mm;
    const double r1_mm = (spec->u + spec->v * q1) * t_mm;

    if (r1_mm < spec->r_min_mm || r0_mm > spec->r_max_mm || grid_rgba == NULL || spec->grid_n <= 0) {
        *out_was_active = 0;
        bd_plan_stats_t st = bd_synthesize_uniform_cluster(
            pl, psn, 0, C06_DARK_PERIOD_UM, 0, C06_BLOCK_GROUP, out_user_65536);
        return st.ok != 0;
    }

    static const double R2_A1 = 0.7548776662466927;
    static const double R2_A2 = 0.5698402909980532;
    const int32_t grid_n = spec->grid_n;
    const double extent  = spec->extent_mm;
    const double scale   = (double)grid_n / (2.0 * extent);
    const int groups_per_frame = BD_DC_PER_FRAME / C06_BLOCK_GROUP; /* 7 */

    int8_t picked[BD_DESIGN_FRAMES][7];
    int any_active = 0;

    for (int f = 0; f < BD_DESIGN_FRAMES; f++) {
        const double s_frame = s_base + (double)BD_RUN_IN_CBS + (double)f * (double)BD_FRAME_CBS;
        for (int g = 0; g < groups_per_frame; g++) {
            const double s_mid = s_frame + (double)(g * C06_BLOCK_GROUP * BD_BLOCK_CBS)
                               + 0.5 * (double)(C06_BLOCK_GROUP * BD_BLOCK_CBS);
            double x_mm, y_mm, q_turn;
            c06_xy_of_bit(spec, s_mid, &x_mm, &y_mm, &q_turn);

            int32_t ix = (int32_t)floor((x_mm + extent) * scale);
            int32_t iy = (int32_t)floor((extent - y_mm) * scale);
            int8_t q_pick = -1;

            if (ix >= 0 && ix < grid_n && iy >= 0 && iy < grid_n) {
                const uint8_t *px = grid_rgba + ((size_t)iy * (size_t)grid_n + (size_t)ix) * 4u;
                const uint8_t w_a = px[0];
                const uint8_t w_b = px[1];
                if (w_a != 0u || w_b != 0u) {
                    const double q_fl = floor(q_turn);
                    const int64_t turn_int = (int64_t)q_fl;
                    const int64_t az_slot  = (int64_t)floor((q_turn - q_fl) * 4096.0);
                    const double u_raw = 0.5 + R2_A1 * (double)turn_int + R2_A2 * (double)az_slot;
                    const double thresh = (u_raw - floor(u_raw)) * 255.0;
                    int cand = -1;
                    if (thresh < (double)w_a) {
                        cand = (int)px[2];
                    } else if (thresh < (double)((int)w_a + (int)w_b)) {
                        cand = (int)px[3];
                    }
                    if (cand > 0 && cand < C06_LADDER_STEPS) {
                        q_pick = (int8_t)cand;
                        any_active = 1;
                    }
                }
            }
            picked[f][g] = q_pick;
        }
    }

    if (!any_active) {
        *out_was_active = 0;
        bd_plan_stats_t st = bd_synthesize_uniform_cluster(
            pl, psn, 0, C06_DARK_PERIOD_UM, 0, C06_BLOCK_GROUP, out_user_65536);
        return st.ok != 0;
    }

    *out_was_active = 1;
    uint8_t bis[BD_FRAMES * 3];
    bd_bis_cluster(psn, 0, bis);
    bd_frame_job_t *jobs = bd_planner_jobs_buf(pl);

    for (int f = 0; f < BD_DESIGN_FRAMES; f++) {
        jobs[f].frame_no = f;
        jobs[f].bis[0] = bis[f * 3 + 0];
        jobs[f].bis[1] = bis[f * 3 + 1];
        jobs[f].bis[2] = bis[f * 3 + 2];
        const double dark_phase0 = fmod((double)f * (double)BD_FRAME_CBS * g_dark_dp, 1.0);

        for (int g = 0; g < groups_per_frame; g++) {
            const int j0 = g * C06_BLOCK_GROUP;
            const int j1 = j0 + C06_BLOCK_GROUP;
            const int8_t qidx = picked[f][g];
            double dp, dq, g_phi;
            int32_t dbin;

            if (qidx <= 0) {
                dp    = g_dark_dp;
                dbin  = g_dark_dbin;
                dq    = g_dark_dq;
                g_phi = dark_phase0 + (double)(j0 * BD_BLOCK_CBS) * g_dark_dp;
            } else {
                dp    = g_ladder_dp[qidx];
                dbin  = g_ladder_dbin[qidx];
                dq    = g_ladder_dq[qidx];
                g_phi = (double)(c06_phase_hash(rub, (uint32_t)f, (uint32_t)g) & 7u) / 8.0;
            }

            for (int j = j0; j < j1; j++) {
                jobs[f].blocks[j].phase_b = g_phi + (double)((j - j0) * BD_BLOCK_CBS) * dp;
                jobs[f].blocks[j].dphase  = dp;
                jobs[f].blocks[j].dbin    = dbin;
                jobs[f].blocks[j].dq      = dq;
            }
        }
    }

    bd_plan_stats_t st = bd_plan_cluster_user(pl, jobs, psn, out_user_65536);
    return st.ok != 0;
}

typedef struct {
    const c06_spiral_spec_t *spec;
    const uint8_t           *grid_rgba;
    uint32_t                 rub_start;
    int32_t                  rub_count;
    int32_t                 *next_idx;
    int32_t                 *failed_flag;
    int32_t                 *active_count;
    uint8_t                 *out_bytes;
} c06_batch_ctx_t;

static void *c06_worker_main(void *arg) {
    c06_batch_ctx_t *ctx = (c06_batch_ctx_t *)arg;
    bd_lock_params_t lp = bd_lock_params_default();
    bd_planner_t *pl = bd_planner_create(&lp, 1);
    if (!pl) {
        hd_atomic_fetch_add_i32(ctx->failed_flag, 1);
        return NULL;
    }

    int32_t local_active = 0;
    for (;;) {
        if (*ctx->failed_flag != 0) break;
        int32_t idx = hd_atomic_fetch_add_i32(ctx->next_idx, 1);
        if (idx >= ctx->rub_count) break;
        int was_active = 0;
        uint8_t *dst = ctx->out_bytes + (size_t)idx * BD_CLUSTER_USER;
        if (!c06_synthesize_one_rub(pl, ctx->spec, ctx->grid_rgba,
                                    ctx->rub_start + (uint32_t)idx, dst, &was_active)) {
            hd_atomic_fetch_add_i32(ctx->failed_flag, 1);
            break;
        }
        if (was_active) local_active++;
    }

    if (local_active > 0) {
        hd_atomic_fetch_add_i32(ctx->active_count, local_active);
    }
    bd_planner_destroy(pl);
    return NULL;
}

int32_t c06_synthesize_batch(const c06_spiral_spec_t *spec,
                             const uint8_t *grid_rgba,
                             uint32_t rub_start,
                             uint32_t rub_count,
                             int32_t num_threads,
                             uint8_t *out_user_bytes,
                             uint32_t *out_active_rubs) {
    hd_call_once(&g_c06_once, c06_init_tables);
    if (!spec || !out_user_bytes) return 0;
    if (rub_count == 0) {
        if (out_active_rubs) *out_active_rubs = 0;
        return 1;
    }

    int32_t nth = (num_threads < 1) ? 1 : num_threads;
    if ((uint32_t)nth > rub_count) nth = (int32_t)rub_count;
    if (nth > 64) nth = 64;

    int32_t next_idx = 0;
    int32_t failed_flag = 0;
    int32_t active_count = 0;
    c06_batch_ctx_t ctx = {
        spec, grid_rgba, rub_start, (int32_t)rub_count,
        &next_idx, &failed_flag, &active_count, out_user_bytes
    };

    if (nth == 1) {
        c06_worker_main(&ctx);
    } else {
        pthread_t tids[64];
        int created = 0;
        for (int i = 0; i < nth; i++) {
            if (pthread_create(&tids[i], NULL, c06_worker_main, &ctx) != 0) {
                failed_flag = 1;
                break;
            }
            created++;
        }
        for (int i = 0; i < created; i++) {
            pthread_join(tids[i], NULL);
        }
    }

    if (out_active_rubs) *out_active_rubs = (uint32_t)active_count;
    return failed_flag == 0 ? 1 : 0;
}

c06_channel_report_t c06_analyze_cluster(const uint8_t *user_65536,
                                         uint32_t psn,
                                         double target_period_um) {
    c06_channel_report_t rep;
    memset(&rep, 0, sizeof(rep));

    uint8_t *rows = (uint8_t *)malloc(BD_FRAMES * BD_FRAME_BYTES);
    uint8_t *cbs_ref = (uint8_t *)malloc(BD_RUB_CBS);
    uint8_t *cbs_var = (uint8_t *)malloc(BD_RUB_CBS);
    int8_t  *lv_ref  = (int8_t *)malloc(BD_CLUSTER_CBS);
    if (!rows || !cbs_ref || !cbs_var || !lv_ref) {
        free(rows); free(cbs_ref); free(cbs_var); free(lv_ref);
        return rep;
    }

    bd_ecc_cluster(user_65536, psn, 0, rows);
    const bd_chan_state_t init_st = bd_initial_state();
    bd_chan_state_t st0 = init_st;
    bd_modulate_cluster(rows, &st0, 0, cbs_ref, NULL);

    /* 1. RLL(1,7) 2T..8T check inside every frame's 1902 modulated channel bits */
    int rll_ok = 1;
    for (int f = 0; f < BD_FRAMES && rll_ok; f++) {
        const int base = f * BD_FRAME_CBS + BD_SYNC_CBS;
        int zeros = 0;
        int seen_one = 0;
        for (int k = 0; k < BD_FRAME_CBS - BD_SYNC_CBS; k++) {
            if (cbs_ref[base + k] != 0) {
                if (seen_one && zeros < 1) { rll_ok = 0; break; }
                seen_one = 1;
                zeros = 0;
            } else {
                zeros++;
                if (zeros > 7) { rll_ok = 0; break; }
            }
        }
    }
    rep.rll_valid = rll_ok;

    /* 2. Reference NRZI pit levels across frames 0..495 & coherent Fourier amplitude on frames 1..430 */
    int lv = (int)init_st.level;
    double sum_re = 0.0, sum_im = 0.0;
    int n_samples = 0;
    const double dphase = (target_period_um > 0.0) ? (0.0745 / target_period_um) : 0.0;
    const double two_pi = 2.0 * M_PI;

    for (int i = 0; i < BD_CLUSTER_CBS; i++) {
        if (cbs_ref[i] != 0) lv = -lv;
        lv_ref[i] = (int8_t)lv;
        if (dphase > 0.0 && i >= BD_FRAME_CBS && i < BD_DESIGN_FRAMES * BD_FRAME_CBS) {
            double phi = two_pi * (double)i * dphase;
            sum_re += (double)lv * cos(phi);
            sum_im -= (double)lv * sin(phi);
            n_samples++;
        }
    }
    if (n_samples > 0) {
        double amp = hypot(sum_re, sum_im) / (double)n_samples;
        rep.fourier_eff = amp / (2.0 / M_PI);
    }

    /* 3. 16-variant greedy-DC lock check over controlled span [1932 .. 431*1932 - 12) */
    const int start_check = BD_FRAME_CBS;
    const int end_check   = BD_DESIGN_FRAMES * BD_FRAME_CBS - 12;
    rep.total_checked_bits = (uint32_t)(end_check - start_check);

    for (uint32_t code = 0; code < 16u; code++) {
        bd_chan_state_t stv = init_st;
        bd_modulate_cluster(rows, &stv, code, cbs_var, NULL);
        int lvv = (int)init_st.level;
        uint32_t diffs = 0;
        for (int i = 0; i < end_check; i++) {
            if (cbs_var[i] != 0) lvv = -lvv;
            if (i >= start_check && (int8_t)lvv != lv_ref[i]) {
                diffs++;
            }
        }
        uint32_t crit = code & 3u;
        if (crit == 0u || crit == 1u) {
            if (diffs > rep.max_end_pre_diffs) rep.max_end_pre_diffs = diffs;
        } else {
            if (diffs > rep.max_peak_sumsq_diffs) rep.max_peak_sumsq_diffs = diffs;
        }
    }

    free(rows);
    free(cbs_ref);
    free(cbs_var);
    free(lv_ref);
    return rep;
}

void c06_modulate_physical_nrzi(const uint8_t *user_65536,
                                uint32_t psn,
                                uint32_t strategy_code,
                                int8_t *out_levels_962136) {
    uint8_t *rows = (uint8_t *)malloc(BD_FRAMES * BD_FRAME_BYTES);
    uint8_t *cbs  = (uint8_t *)malloc(BD_RUB_CBS);
    uint8_t link[BD_LINK_CBS];
    if (!rows || !cbs) {
        free(rows); free(cbs);
        return;
    }

    bd_linking_bits(link);
    bd_ecc_cluster(user_65536, psn, 0, rows);
    bd_chan_state_t st = bd_initial_state();
    bd_modulate_cluster(rows, &st, strategy_code, cbs, NULL);

    /* Physical disc order at s = rub * 962136 + k:
     *   [0 .. 2759]       : Run-In (link[1104 .. 3863]), starting at level = +1 -> reaches bd_initial_state()
     *   [2760 .. 961031]  : Frames 0..495 (cbs[0 .. 958271])
     *   [961032 .. 962135]: Run-Out (link[0 .. 1103])
     */
    int lv = 1;
    int pos = 0;
    for (int i = BD_RUN_OUT_CBS; i < BD_LINK_CBS; i++) {
        if (link[i] != 0) lv = -lv;
        out_levels_962136[pos++] = (int8_t)lv;
    }
    for (int i = 0; i < BD_CLUSTER_CBS; i++) {
        if (cbs[i] != 0) lv = -lv;
        out_levels_962136[pos++] = (int8_t)lv;
    }
    for (int i = 0; i < BD_RUN_OUT_CBS; i++) {
        if (link[i] != 0) lv = -lv;
        out_levels_962136[pos++] = (int8_t)lv;
    }

    free(rows);
    free(cbs);
}

void c06_project_triangles(int32_t width,
                           int32_t height,
                           int32_t n_tris,
                           double view_z_mm,
                           const double *verts_8,
                           const uint32_t *tris_3,
                           float *out_buf_6) {
    for (int32_t j = 0; j < n_tris; j++) {
        const double *a = verts_8 + 8u * (size_t)tris_3[j * 3 + 0];
        const double *b = verts_8 + 8u * (size_t)tris_3[j * 3 + 1];
        const double *c = verts_8 + 8u * (size_t)tris_3[j * 3 + 2];

        double min_x = a[0] < b[0] ? (a[0] < c[0] ? a[0] : c[0]) : (b[0] < c[0] ? b[0] : c[0]);
        double max_x = a[0] > b[0] ? (a[0] > c[0] ? a[0] : c[0]) : (b[0] > c[0] ? b[0] : c[0]);
        double min_y = a[1] < b[1] ? (a[1] < c[1] ? a[1] : c[1]) : (b[1] < c[1] ? b[1] : c[1]);
        double max_y = a[1] > b[1] ? (a[1] > c[1] ? a[1] : c[1]) : (b[1] > c[1] ? b[1] : c[1]);

        int32_t x0 = (int32_t)ceil(min_x);
        int32_t x1 = (int32_t)floor(max_x);
        int32_t y0 = (int32_t)ceil(min_y);
        int32_t y1 = (int32_t)floor(max_y);
        if (x0 < 0) x0 = 0;
        if (x1 >= width) x1 = width - 1;
        if (y0 < 0) y0 = 0;
        if (y1 >= height) y1 = height - 1;
        if (x1 < x0 || y1 < y0) continue;

        const double bx = b[0] - a[0], cx = c[0] - a[0];
        const double by = b[1] - a[1], cy = c[1] - a[1];
        const double det = bx * cy - cx * by;
        if (fabs(det) < 1e-12) continue;
        const double inv_det = 1.0 / det;

        const double da = view_z_mm - a[2];
        const double db = view_z_mm - b[2];
        const double dc = view_z_mm - c[2];
        if (da <= 1.0 || db <= 1.0 || dc <= 1.0) continue;
        const double inv_da = 1.0 / da, inv_db = 1.0 / db, inv_dc = 1.0 / dc;

        for (int32_t y = y0; y <= y1; y++) {
            const double dy = (double)y - a[1];
            for (int32_t x = x0; x <= x1; x++) {
                const double dx = (double)x - a[0];
                double q = (dx * cy - dy * cx) * inv_det;
                double r = (dy * bx - dx * by) * inv_det;
                double p = 1.0 - q - r;
                if (p < -1e-9 || q < -1e-9 || r < -1e-9) continue;

                p *= inv_da;
                q *= inv_db;
                r *= inv_dc;
                const double inv_den = 1.0 / (p + q + r);
                const float z = (float)((p * a[2] + q * b[2] + r * c[2]) * inv_den);
                float *dst = out_buf_6 + 6 * ((size_t)y * (size_t)width + (size_t)x);
                if (z <= dst[0]) continue;
                dst[0] = z;
                for (int k = 3; k < 8; k++) {
                    dst[k - 2] = (float)((p * a[k] + q * b[k] + r * c[k]) * inv_den);
                }
            }
        }
    }
}
