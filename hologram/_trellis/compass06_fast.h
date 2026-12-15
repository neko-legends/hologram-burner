#ifndef HOLOGRAM_COMPASS06_FAST_H
#define HOLOGRAM_COMPASS06_FAST_H

#include "trellis_17pp.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define C06_LADDER_STEPS   48
#define C06_DARK_PERIOD_UM 0.4470
#define C06_MAX_PERIOD_UM  1.1920
#define C06_BLOCK_GROUP    4

typedef struct {
    double  u;          /* inner radius in T (calibrated fit) */
    double  v;          /* radial pitch per turn in T (calibrated fit) */
    double  bit_nm;     /* physical channel bit length in nm (74.5) */
    int32_t handedness; /* -1 for clockwise data-side spiral */
    int32_t grid_n;     /* Cartesian lookup dimension (e.g. 2400 for 50 um/px over [-60,+60] mm) */
    double  extent_mm;  /* half-width of Cartesian lookup square in mm (60.0) */
    double  r_min_mm;   /* minimum active artwork radius in mm */
    double  r_max_mm;   /* maximum active artwork radius in mm */
} c06_spiral_spec_t;

typedef struct {
    int32_t  rll_valid;
    uint32_t max_end_pre_diffs;
    uint32_t max_peak_sumsq_diffs;
    uint32_t total_checked_bits;
    double   fourier_eff; /* coherent NRZI level amplitude divided by (2 / pi) */
} c06_channel_report_t;

/// Return the physical period in micrometres for rung `qidx` (0..47) of the 48-step geometric ladder.
double c06_ladder_period_um(int32_t qidx);

/// Quantize a physical period in micrometres [0.4470, 1.1920] onto the nearest rung (0..47).
int32_t c06_quantize_period_um(double period_um);

/// Exact `bulk.Plate` spiral kinematics: channel-bit offset `s_cb` from LBA 0 -> `(x_mm, y_mm, q_turn)`.
void c06_xy_of_bit(const c06_spiral_spec_t *spec,
                   double s_cb,
                   double *out_x_mm,
                   double *out_y_mm,
                   double *out_q_turn);

/// Synthesize `[rub_start, rub_start + rub_count)` user-sector clusters (`rub_count * 65536` bytes)
/// across `num_threads` POSIX worker threads from a `grid_n * grid_n * 4` uint8 lookup grid
/// `(w_a, w_b, qidx_a, qidx_b)`. Returns 1 on full success, 0 if any cluster fails planning.
int32_t c06_synthesize_batch(const c06_spiral_spec_t *spec,
                             const uint8_t *grid_rgba,
                             uint32_t rub_start,
                             uint32_t rub_count,
                             int32_t num_threads,
                             uint8_t *out_user_bytes,
                             uint32_t *out_active_rubs);

/// Audit a 65,536-byte user cluster at `psn` across all 16 greedy-DC drive variants:
/// checks RLL(1,7) 2T..8T bounds across all 496 frames, End/Pre & Peak/SumSq lock fidelity,
/// and coherent NRZI Fourier amplitude relative to `2 / pi` at `target_period_um` (if > 0).
c06_channel_report_t c06_analyze_cluster(const uint8_t *user_65536,
                                         uint32_t psn,
                                         double target_period_um);

/// Modulate a 65,536-byte user cluster at `psn` under drive `strategy_code` (0..15) into all
/// `BD_RUB_CBS` (962,136) physical disc NRZI pit levels (+1 / -1 int8) ordered physically on disc:
/// `[Run-In (2760) | Frames 0..495 (958272) | Run-Out (1104)]`, matching channel-bit offset `s = rub * 962136 + k`.
void c06_modulate_physical_nrzi(const uint8_t *user_65536,
                                uint32_t psn,
                                uint32_t strategy_code,
                                int8_t *out_levels_962136);

/// Perspective-correct double-sided 3D triangle z-buffer rasterizer onto `z = 0`.
/// `verts` has `n_verts * 8` doubles: `[px_x, px_y, world_z, u, v, nx, ny, nz]`.
/// `tris` has `n_tris * 3` uint32 vertex indices.
/// `out_buf` has `height * width * 6` floats initialized by caller (`out_buf[..., 0] = -1e9f` depth,
/// followed by `[u, v, nx, ny, nz]`).
void c06_project_triangles(int32_t width,
                           int32_t height,
                           int32_t n_tris,
                           double view_z_mm,
                           const double *verts_8,
                           const uint32_t *tris_3,
                           float *out_buf_6);

#ifdef __cplusplus
}
#endif

#endif /* HOLOGRAM_COMPASS06_FAST_H */
