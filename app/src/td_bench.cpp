/*
 * On-device Cortex-M33 DWT cycle & numerical parity benchmark for Hudgins
 * time-domain features (RMS, WL, ZC, SSC), matching host/ninapro/classical.py.
 */

#include "td_bench.h"
#include "td_bench_data.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <zephyr/kernel.h>

#define DEMCR_REG (*(volatile uint32_t *)0xE000EDFC)
#define DWT_CTRL_REG (*(volatile uint32_t *)0xE0001000)
#define DWT_CYCCNT_REG (*(volatile uint32_t *)0xE0001004)

#define TD_BENCH_RUNS 50
#define TD_MAX_CH 32

static inline uint32_t cycles_now(void)
{
	return DWT_CYCCNT_REG;
}

/*
 * Exact float32 implementation matching ninapro.classical.td_features():
 *   x:   [T, C] time-major (x[t * C + c])
 *   out: [4 * C] feature-major (rms[0..C-1], wl[0..C-1], zc[0..C-1], ssc[0..C-1])
 *
 * Single pass over time for cache/SRAM locality. Kept noinline with external
 * linkage so nm/objdump report exact code Flash and stack frame sizes.
 */
__attribute__((noinline))
void td_extract_f32(const float *__restrict x, int T, int C, float thr,
		    float *__restrict out)
{
	float sum_sq[TD_MAX_CH];
	float wl[TD_MAX_CH];
	float prev_x[TD_MAX_CH];
	float prev_d[TD_MAX_CH];
	uint16_t zc[TD_MAX_CH];
	uint16_t ssc[TD_MAX_CH];

	for (int c = 0; c < C; c++) {
		float v = x[c];
		sum_sq[c] = v * v;
		wl[c] = 0.0f;
		prev_x[c] = v;
		prev_d[c] = 0.0f;
		zc[c] = 0;
		ssc[c] = 0;
	}

	if (T > 1) {
		const float *row = x + C;
		for (int c = 0; c < C; c++) {
			float v = row[c];
			float px = prev_x[c];
			float d = v - px;
			float ad = fabsf(d);
			sum_sq[c] += v * v;
			wl[c] += ad;
			if ((px * v < 0.0f) && (ad >= thr)) {
				zc[c]++;
			}
			prev_x[c] = v;
			prev_d[c] = d;
		}
	}

	for (int t = 2; t < T; t++) {
		const float *row = x + t * C;
		for (int c = 0; c < C; c++) {
			float v = row[c];
			float px = prev_x[c];
			float d = v - px;
			float ad = fabsf(d);
			sum_sq[c] += v * v;
			wl[c] += ad;
			if ((px * v < 0.0f) && (ad >= thr)) {
				zc[c]++;
			}
			if ((-prev_d[c] * d) >= thr) {
				ssc[c]++;
			}
			prev_x[c] = v;
			prev_d[c] = d;
		}
	}

	const float inv_t = 1.0f / (float)T;
	for (int c = 0; c < C; c++) {
		out[c] = sqrtf(sum_sq[c] * inv_t);
		out[C + c] = wl[c];
		out[2 * C + c] = (float)zc[c];
		out[3 * C + c] = (float)ssc[c];
	}
}

/*
 * Integer inner-loop implementation directly over the MCU's int8 ring-buffer
 * samples q[T, C] with quantization x = scale * (q - zp).
 * Converts to float32 only once per channel at the end (no per-sample float).
 */
__attribute__((noinline))
void td_extract_i8(const int8_t *__restrict q, int T, int C, float scale,
		   int32_t zp, float thr, float *__restrict out)
{
	int32_t sum_sq[TD_MAX_CH];
	int32_t wl[TD_MAX_CH];
	int32_t prev_u[TD_MAX_CH];
	int32_t prev_dq[TD_MAX_CH];
	uint16_t zc[TD_MAX_CH];
	uint16_t ssc[TD_MAX_CH];

	/* Exact integer thresholds:
	 *   |dq| * scale >= thr          <=> |dq| >= ceil(thr / scale)
	 *   (-dq_prev * dq) * s^2 >= thr <=> (-dq_prev * dq) >= ceil(thr / s^2)
	 */
	const int32_t thr_q = (int32_t)ceilf(thr / scale - 1e-6f);
	const int32_t thr_q2 = (int32_t)ceilf(thr / (scale * scale) - 1e-6f);

	for (int c = 0; c < C; c++) {
		int32_t u = (int32_t)q[c] - zp;
		sum_sq[c] = u * u;
		wl[c] = 0;
		prev_u[c] = u;
		prev_dq[c] = 0;
		zc[c] = 0;
		ssc[c] = 0;
	}

	if (T > 1) {
		const int8_t *row = q + C;
		for (int c = 0; c < C; c++) {
			int32_t u = (int32_t)row[c] - zp;
			int32_t pu = prev_u[c];
			int32_t dq = u - pu;
			int32_t adq = dq >= 0 ? dq : -dq;
			sum_sq[c] += u * u;
			wl[c] += adq;
			if ((pu * u < 0) && (adq >= thr_q)) {
				zc[c]++;
			}
			prev_u[c] = u;
			prev_dq[c] = dq;
		}
	}

	for (int t = 2; t < T; t++) {
		const int8_t *row = q + t * C;
		for (int c = 0; c < C; c++) {
			int32_t u = (int32_t)row[c] - zp;
			int32_t pu = prev_u[c];
			int32_t dq = u - pu;
			int32_t adq = dq >= 0 ? dq : -dq;
			sum_sq[c] += u * u;
			wl[c] += adq;
			if ((pu * u < 0) && (adq >= thr_q)) {
				zc[c]++;
			}
			if ((-prev_dq[c] * dq) >= thr_q2) {
				ssc[c]++;
			}
			prev_u[c] = u;
			prev_dq[c] = dq;
		}
	}

	const float inv_t = 1.0f / (float)T;
	for (int c = 0; c < C; c++) {
		out[c] = sqrtf((float)sum_sq[c] * inv_t) * scale;
		out[C + c] = (float)wl[c] * scale;
		out[2 * C + c] = (float)zc[c];
		out[3 * C + c] = (float)ssc[c];
	}
}

static volatile float g_sink = 0.0f;

static void send_fmt(void (*send_line)(const char *), const char *line)
{
	send_line(line);
}

static void dump_hex_floats(void (*send_line)(const char *), const char *tag,
			    const float *vals, int n)
{
	char buf[128];
	int pos = snprintf(buf, sizeof(buf), "B:td_val %s", tag);
	for (int i = 0; i < n; i++) {
		uint32_t bits;
		memcpy(&bits, &vals[i], sizeof(bits));
		if (pos > (int)sizeof(buf) - 12) {
			send_fmt(send_line, buf);
			pos = snprintf(buf, sizeof(buf), "B:td_val %s", tag);
		}
		pos += snprintf(buf + pos, sizeof(buf) - pos, " %08x",
				(unsigned)bits);
	}
	send_fmt(send_line, buf);
}

static void bench_one_f32(void (*send_line)(const char *), const char *name,
			  const float *src_flash, int T, int C, float thr,
			  uint8_t *scratch_sram, bool dump_vals)
{
	float *sram = (float *)scratch_sram;
	const size_t n = (size_t)T * (size_t)C;
	memcpy(sram, src_flash, n * sizeof(float));

	float out[4 * TD_MAX_CH];
	uint32_t c0 = cycles_now();
	td_extract_f32(sram, T, C, thr, out);
	uint32_t cold = cycles_now() - c0;
	g_sink = out[0];

	uint32_t min_c = UINT32_MAX, max_c = 0;
	uint64_t sum_c = 0;
	for (int r = 0; r < TD_BENCH_RUNS; r++) {
		c0 = cycles_now();
		td_extract_f32(sram, T, C, thr, out);
		uint32_t d = cycles_now() - c0;
		min_c = d < min_c ? d : min_c;
		max_c = d > max_c ? d : max_c;
		sum_c += d;
		g_sink += out[r & 3];
	}

	char line[128];
	snprintf(line, sizeof(line),
		 "B:td %s f32 T=%d C=%d cold=%u min=%u mean=%u max=%u runs=%d",
		 name, T, C, cold, min_c, (unsigned)(sum_c / TD_BENCH_RUNS),
		 max_c, TD_BENCH_RUNS);
	send_fmt(send_line, line);

	if (dump_vals) {
		char tag[48];
		snprintf(tag, sizeof(tag), "%s_f32", name);
		dump_hex_floats(send_line, tag, out, 4 * C);
	}
}

static void bench_one_i8(void (*send_line)(const char *), const char *name,
			 const int8_t *src_flash, int T, int C, float scale,
			 int32_t zp, float thr, uint8_t *scratch_sram,
			 bool dump_vals)
{
	int8_t *sram = (int8_t *)scratch_sram;
	const size_t n = (size_t)T * (size_t)C;
	memcpy(sram, src_flash, n * sizeof(int8_t));

	float out[4 * TD_MAX_CH];
	uint32_t c0 = cycles_now();
	td_extract_i8(sram, T, C, scale, zp, thr, out);
	uint32_t cold = cycles_now() - c0;
	g_sink = out[0];

	uint32_t min_c = UINT32_MAX, max_c = 0;
	uint64_t sum_c = 0;
	for (int r = 0; r < TD_BENCH_RUNS; r++) {
		c0 = cycles_now();
		td_extract_i8(sram, T, C, scale, zp, thr, out);
		uint32_t d = cycles_now() - c0;
		min_c = d < min_c ? d : min_c;
		max_c = d > max_c ? d : max_c;
		sum_c += d;
		g_sink += out[r & 3];
	}

	char line[128];
	snprintf(line, sizeof(line),
		 "B:td %s i8 T=%d C=%d cold=%u min=%u mean=%u max=%u runs=%d",
		 name, T, C, cold, min_c, (unsigned)(sum_c / TD_BENCH_RUNS),
		 max_c, TD_BENCH_RUNS);
	send_fmt(send_line, line);

	if (dump_vals) {
		char tag[48];
		snprintf(tag, sizeof(tag), "%s_i8", name);
		dump_hex_floats(send_line, tag, out, 4 * C);
	}
}

static void tile_f32(float *dst, const float *src, int T, int src_c, int dst_c)
{
	for (int t = 0; t < T; t++) {
		for (int c = 0; c < dst_c; c++) {
			dst[t * dst_c + c] = src[t * src_c + (c % src_c)];
		}
	}
}

static void tile_i8(int8_t *dst, const int8_t *src, int T, int src_c, int dst_c)
{
	for (int t = 0; t < T; t++) {
		for (int c = 0; c < dst_c; c++) {
			dst[t * dst_c + c] = src[t * src_c + (c % src_c)];
		}
	}
}

void run_td_bench(void (*send_line)(const char *), uint8_t *scratch_sram,
		  size_t scratch_bytes)
{
	DEMCR_REG |= (1u << 24); /* TRCENA */
	DWT_CTRL_REG |= 1u;      /* CYCCNTENA */
	const uint32_t probe = cycles_now();
	k_busy_wait(100);
	if (cycles_now() == probe) {
		send_fmt(send_line, "B:dwt_unavailable");
		return;
	}

	/* Measure exact CPU clock against kernel uptime (100 ms busy wait). */
	const uint32_t ms0 = k_uptime_get_32();
	const uint32_t cyc0 = cycles_now();
	k_busy_wait(100000);
	const uint32_t cyc_dt = cycles_now() - cyc0;
	const uint32_t ms_dt = k_uptime_get_32() - ms0;
	char line[128];
	snprintf(line, sizeof(line), "B:cpu_khz=%u",
		 (unsigned)(cyc_dt / (ms_dt ? ms_dt : 1)));
	send_fmt(send_line, line);

	const float thr = TD_THRESHOLD;

	/* 1. Real NinaPro DB2 S1 windows (12 ch sEMG @ 2k / 1k / 500 Hz + 3 ch IMU @ 200 Hz). */
	bench_one_f32(send_line, "emg_2k", td_emg_2k_f32, 400, 12, thr,
		      scratch_sram, true);
	bench_one_i8(send_line, "emg_2k", td_emg_2k_i8, 400, 12, TD_EMG_SCALE,
		     TD_EMG_ZP, thr, scratch_sram, true);

	bench_one_f32(send_line, "emg_1k", td_emg_1k_f32, 200, 12, thr,
		      scratch_sram, true);
	bench_one_i8(send_line, "emg_1k", td_emg_1k_i8, 200, 12, TD_EMG_SCALE,
		     TD_EMG_ZP, thr, scratch_sram, true);

	bench_one_f32(send_line, "emg_500", td_emg_500_f32, 100, 12, thr,
		      scratch_sram, true);
	bench_one_i8(send_line, "emg_500", td_emg_500_i8, 100, 12, TD_EMG_SCALE,
		     TD_EMG_ZP, thr, scratch_sram, true);

	bench_one_f32(send_line, "imu_200", td_imu_200_f32, 40, 3, thr,
		      scratch_sram, true);
	bench_one_i8(send_line, "imu_200", td_imu_200_i8, 40, 3, TD_IMU_SCALE,
		     TD_IMU_ZP, thr, scratch_sram, true);

	/* 2. Target private-hardware 32-ch sEMG shapes (tiled in SRAM from real 12-ch data). */
	if (scratch_bytes >= 400u * 32u * sizeof(float)) {
		float *sram_f32 = (float *)scratch_sram;
		float out[4 * TD_MAX_CH];

		/* 400 x 32 f32 */
		tile_f32(sram_f32, td_emg_2k_f32, 400, 12, 32);
		uint32_t c0 = cycles_now();
		td_extract_f32(sram_f32, 400, 32, thr, out);
		uint32_t cold = cycles_now() - c0;
		uint32_t min_c = UINT32_MAX, max_c = 0;
		uint64_t sum_c = 0;
		for (int r = 0; r < TD_BENCH_RUNS; r++) {
			c0 = cycles_now();
			td_extract_f32(sram_f32, 400, 32, thr, out);
			uint32_t d = cycles_now() - c0;
			min_c = d < min_c ? d : min_c;
			max_c = d > max_c ? d : max_c;
			sum_c += d;
			g_sink += out[r & 3];
		}
		snprintf(line, sizeof(line),
			 "B:td emg32_2k f32 T=400 C=32 cold=%u min=%u mean=%u max=%u runs=%d",
			 cold, min_c, (unsigned)(sum_c / TD_BENCH_RUNS), max_c,
			 TD_BENCH_RUNS);
		send_fmt(send_line, line);

		/* 200 x 32 f32 */
		tile_f32(sram_f32, td_emg_1k_f32, 200, 12, 32);
		c0 = cycles_now();
		td_extract_f32(sram_f32, 200, 32, thr, out);
		cold = cycles_now() - c0;
		min_c = UINT32_MAX; max_c = 0; sum_c = 0;
		for (int r = 0; r < TD_BENCH_RUNS; r++) {
			c0 = cycles_now();
			td_extract_f32(sram_f32, 200, 32, thr, out);
			uint32_t d = cycles_now() - c0;
			min_c = d < min_c ? d : min_c;
			max_c = d > max_c ? d : max_c;
			sum_c += d;
			g_sink += out[r & 3];
		}
		snprintf(line, sizeof(line),
			 "B:td emg32_1k f32 T=200 C=32 cold=%u min=%u mean=%u max=%u runs=%d",
			 cold, min_c, (unsigned)(sum_c / TD_BENCH_RUNS), max_c,
			 TD_BENCH_RUNS);
		send_fmt(send_line, line);

		/* 400 x 32 i8 */
		int8_t *sram_i8 = (int8_t *)scratch_sram;
		tile_i8(sram_i8, td_emg_2k_i8, 400, 12, 32);
		c0 = cycles_now();
		td_extract_i8(sram_i8, 400, 32, TD_EMG_SCALE, TD_EMG_ZP, thr, out);
		cold = cycles_now() - c0;
		min_c = UINT32_MAX; max_c = 0; sum_c = 0;
		for (int r = 0; r < TD_BENCH_RUNS; r++) {
			c0 = cycles_now();
			td_extract_i8(sram_i8, 400, 32, TD_EMG_SCALE, TD_EMG_ZP, thr, out);
			uint32_t d = cycles_now() - c0;
			min_c = d < min_c ? d : min_c;
			max_c = d > max_c ? d : max_c;
			sum_c += d;
			g_sink += out[r & 3];
		}
		snprintf(line, sizeof(line),
			 "B:td emg32_2k i8 T=400 C=32 cold=%u min=%u mean=%u max=%u runs=%d",
			 cold, min_c, (unsigned)(sum_c / TD_BENCH_RUNS), max_c,
			 TD_BENCH_RUNS);
		send_fmt(send_line, line);

		/* 200 x 32 i8 */
		tile_i8(sram_i8, td_emg_1k_i8, 200, 12, 32);
		c0 = cycles_now();
		td_extract_i8(sram_i8, 200, 32, TD_EMG_SCALE, TD_EMG_ZP, thr, out);
		cold = cycles_now() - c0;
		min_c = UINT32_MAX; max_c = 0; sum_c = 0;
		for (int r = 0; r < TD_BENCH_RUNS; r++) {
			c0 = cycles_now();
			td_extract_i8(sram_i8, 200, 32, TD_EMG_SCALE, TD_EMG_ZP, thr, out);
			uint32_t d = cycles_now() - c0;
			min_c = d < min_c ? d : min_c;
			max_c = d > max_c ? d : max_c;
			sum_c += d;
			g_sink += out[r & 3];
		}
		snprintf(line, sizeof(line),
			 "B:td emg32_1k i8 T=200 C=32 cold=%u min=%u mean=%u max=%u runs=%d",
			 cold, min_c, (unsigned)(sum_c / TD_BENCH_RUNS), max_c,
			 TD_BENCH_RUNS);
		send_fmt(send_line, line);
	}

	send_fmt(send_line, "B:td_done");
}
