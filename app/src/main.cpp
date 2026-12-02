/*
 * sEMG + IMU gesture classification on nRF5340 DK using TensorFlow Lite Micro.
 *
 * The host streams model-ready int8 samples (not pre-cut windows). The MCU owns
 * buffering and the sliding window: after `window_size` sEMG samples it emits a
 * prediction, then every `hop` samples. An optional IMU stream runs at a lower
 * rate (e.g. 200 Hz) and is buffered as a separate, shorter tensor. No IMU
 * interpolation is performed: a 200 ms sEMG window pairs with e.g. 40 IMU
 * samples at 200 Hz.
 *
 * Protocol (host -> board), little-endian:
 *   header: 4-byte "SEMG" + version + flags + channel/shape/rate fields +
 *           per-modality int8 quantization parameters (see host/ninapro/stream.py)
 *   packet: type (1=sEMG, 2=IMU), u16 count, int8[count * channels] time-major
 *
 * Protocol (board -> host):
 *   "<class> <name> <start_idx>\n"   e.g. "3 Movement_3 400\n"
 *   "ACK <semg_count>\n"            when a packet did not flush a window
 */

#include <math.h>
#include <stdio.h>
#include <string.h>

#include <zephyr/kernel.h>
#include <zephyr/drivers/uart.h>
#include <zephyr/drivers/gpio.h>
#include <zephyr/sys/atomic.h>

#include "model_data.h"
#ifdef CONFIG_SEMG_TD_BENCH
#include "td_bench.h"
#endif

#define SEMG_DEBUG 1
/* On-device inference benchmark (cycles, per-op cycles, output tensor) run
 * once at boot before READY. Cycle counts do not depend on input values.
 * Off by default (Cortex-M only, reads the DWT); enable with bench.conf. */
#ifdef CONFIG_SEMG_BENCH
#define SEMG_BENCH 1
#else
#define SEMG_BENCH 0
#endif
#define SEMG_BENCH_RUNS 50

#include <tensorflow/lite/micro/micro_interpreter.h>
#include <tensorflow/lite/micro/micro_mutable_op_resolver.h>
#include <tensorflow/lite/micro/micro_profiler_interface.h>
#include <tensorflow/lite/schema/schema_generated.h>

#define MAGIC0 'S'
#define MAGIC1 'E'
#define MAGIC2 'M'
#define MAGIC3 'G'

#define PROTO_VERSION 2
#define PKT_SEMG 1
#define PKT_IMU 2

/* Session header after the 4-byte magic. */
#define HDR_REST 28
#define IMU_RING_SIZE 128

#if SEMG_HAS_IMU
#define IMU_CH_STORAGE SEMG_IMU_NUM_CHANNELS
#else
#define IMU_CH_STORAGE 1
#endif

#ifdef CONFIG_BOARD_NATIVE_SIM
#define SEMG_UART_MSGQ_SIZE 32768
#else
#define SEMG_UART_MSGQ_SIZE 4096
#endif

K_MSGQ_DEFINE(uart_msgq, sizeof(char), SEMG_UART_MSGQ_SIZE, 4);

static const struct device *uart_dev = DEVICE_DT_GET(DT_NODELABEL(uart0));

#if SEMG_DEBUG
#if DT_NODE_EXISTS(DT_NODELABEL(led0)) && DT_NODE_EXISTS(DT_NODELABEL(led1))
#define SEMG_DEBUG_LEDS 1
#else
#define SEMG_DEBUG_LEDS 0
#endif
#else
#define SEMG_DEBUG_LEDS 0
#endif

#if SEMG_DEBUG_LEDS
static const struct gpio_dt_spec led_heartbeat =
	GPIO_DT_SPEC_GET(DT_NODELABEL(led0), gpios);
static const struct gpio_dt_spec led_ready =
	GPIO_DT_SPEC_GET(DT_NODELABEL(led1), gpios);
#endif

#if SEMG_DEBUG
static atomic_t uart_rx_drops;
static uint32_t frame_seq;
#endif

namespace {
const tflite::Model *model = nullptr;
tflite::MicroInterpreter *interpreter = nullptr;
TfLiteTensor *input_emg = nullptr;
TfLiteTensor *input_imu = nullptr;
TfLiteTensor *output = nullptr;

constexpr int kTensorArenaSize = 128 * 1024;
__attribute__((aligned(16))) uint8_t tensor_arena[kTensorArenaSize];

/* MCU-owned window state. */
static int8_t semg_ring[SEMG_WINDOW_SIZE][SEMG_NUM_CHANNELS];
static int8_t imu_ring[IMU_RING_SIZE][IMU_CH_STORAGE];
static int8_t semg_pkt[SEMG_WINDOW_SIZE * SEMG_NUM_CHANNELS];
static int8_t imu_pkt[IMU_RING_SIZE * IMU_CH_STORAGE];

static uint32_t semg_count = 0;
static uint32_t imu_count = 0;
static uint32_t last_flush_count = 0;

struct session_cfg {
	uint16_t window;
	uint16_t hop;
	uint16_t imu_window;
	uint32_t semg_fs;
	uint32_t imu_fs;
	uint8_t semg_channels;
	uint8_t imu_channels;
	bool has_imu;
};
static session_cfg g_cfg;

#if SEMG_BENCH
/* Cortex-M33 DWT cycle counter (CPU cycles, not the 32 kHz RTC kernel clock). */
#define DEMCR_REG (*(volatile uint32_t *)0xE000EDFC)
#define DWT_CTRL_REG (*(volatile uint32_t *)0xE0001000)
#define DWT_CYCCNT_REG (*(volatile uint32_t *)0xE0001004)

static inline uint32_t cycles_now(void)
{
	return DWT_CYCCNT_REG;
}

/* Records the cycle cost of every operator in one Invoke(). */
class CycleProfiler : public tflite::MicroProfilerInterface {
public:
	static constexpr uint32_t kMaxEvents = 32;

	uint32_t BeginEvent(const char *tag) override
	{
		if (!enabled || n_events >= kMaxEvents) {
			return kMaxEvents;
		}
		tags[n_events] = tag;
		start[n_events] = cycles_now();
		return n_events++;
	}

	void EndEvent(uint32_t handle) override
	{
		if (handle >= kMaxEvents) {
			return;
		}
		sum[handle] += cycles_now() - start[handle];
	}

	bool enabled = false;
	uint32_t n_events = 0;
	const char *tags[kMaxEvents] = {};
	uint32_t start[kMaxEvents] = {};
	uint64_t sum[kMaxEvents] = {};
};
static CycleProfiler g_profiler;
#endif
}  /* namespace */

static void uart_send_str(const char *str)
{
	while (*str) {
		uart_poll_out(uart_dev, *str++);
	}
}

static void uart_send_line(const char *str)
{
	uart_send_str(str);
	uart_poll_out(uart_dev, '\n');
}

#if SEMG_DEBUG
#define DBG_LINE(s) uart_send_line(s)
#define DBG_FMT(...)                                                               \
	do {                                                                       \
		char b_[112];                                                      \
		snprintf(b_, sizeof(b_), __VA_ARGS__);                             \
		uart_send_line(b_);                                                \
	} while (0)
#else
#define DBG_LINE(s)                                                                \
	do {                                                                       \
	} while (0)
#define DBG_FMT(...)                                                               \
	do {                                                                       \
	} while (0)
#endif

static void uart_irq_cb(const struct device *dev, void *user_data)
{
	uint8_t buf[64];
	int n;

	if (!uart_irq_update(dev)) {
		return;
	}

	while ((n = uart_fifo_read(dev, buf, sizeof(buf))) > 0) {
		for (int i = 0; i < n; i++) {
			if (k_msgq_put(&uart_msgq, &buf[i], K_NO_WAIT) != 0) {
#if SEMG_DEBUG
				atomic_inc(&uart_rx_drops);
#endif
			}
		}
	}
}

static bool rx_byte(uint8_t *out, k_timeout_t timeout)
{
	return k_msgq_get(&uart_msgq, out, timeout) == 0;
}

static bool rx_bytes(uint8_t *buf, size_t len, k_timeout_t timeout)
{
	for (size_t i = 0; i < len; i++) {
		if (!rx_byte(&buf[i], timeout)) {
			return false;
		}
	}
	return true;
}

static bool wait_for_magic(k_timeout_t timeout)
{
	uint8_t state = 0;
	while (true) {
		uint8_t c;
		if (!rx_byte(&c, timeout)) {
			return false;
		}
		switch (state) {
		case 0:
			if (c == MAGIC0) {
				state = 1;
			}
			break;
		case 1:
			state = (c == MAGIC1) ? 2 : (c == MAGIC0 ? 1 : 0);
			break;
		case 2:
			state = (c == MAGIC2) ? 3 : (c == MAGIC0 ? 1 : 0);
			break;
		case 3:
			if (c == MAGIC3) {
				return true;
			}
			state = (c == MAGIC0) ? 1 : 0;
			break;
		}
	}
}

static uint16_t rd_u16(const uint8_t *p)
{
	uint16_t v;
	memcpy(&v, p, sizeof(v));
	return v;
}

static uint32_t rd_u32(const uint8_t *p)
{
	uint32_t v;
	memcpy(&v, p, sizeof(v));
	return v;
}

static float rd_f32(const uint8_t *p)
{
	float v;
	memcpy(&v, p, sizeof(v));
	return v;
}

static bool quant_matches(float scale, int zp, const TfLiteTensor *t)
{
	return t != nullptr && t->type == kTfLiteInt8 &&
	       fabsf(scale - t->params.scale) < 1e-9f &&
	       zp == t->params.zero_point;
}

static int run_inference(void)
{
	if (interpreter->Invoke() != kTfLiteOk) {
		return -1;
	}

	int best = 0;
	if (output->type == kTfLiteInt8) {
		int8_t best_val = output->data.int8[0];
		for (int i = 1; i < SEMG_NUM_CLASSES; i++) {
			if (output->data.int8[i] > best_val) {
				best = i;
				best_val = output->data.int8[i];
			}
		}
	} else {
		float best_val = output->data.f[0];
		for (int i = 1; i < SEMG_NUM_CLASSES; i++) {
			if (output->data.f[i] > best_val) {
				best = i;
				best_val = output->data.f[i];
			}
		}
	}
	return best;
}

#if SEMG_BENCH
static void run_bench(void)
{
	DEMCR_REG |= (1u << 24); /* TRCENA */
	DWT_CTRL_REG |= 1u;      /* CYCCNTENA */
	const uint32_t probe = cycles_now();
	k_busy_wait(100);
	if (cycles_now() == probe) {
		DBG_LINE("B:dwt_unavailable");
		return;
	}

	/* Deterministic LCG input, filled in input-tensor order, so the host can
	 * regenerate the same tensors and compare the output. Codes are kept in
	 * [-8, 7]: full-range noise saturates the logits and hides real numeric
	 * agreement. Refilled before every Invoke(): TFLM reuses the input
	 * tensor's arena memory for intermediates, so it is clobbered by a run. */
	auto fill_inputs = []() {
		uint32_t state = 1234567u;
		for (size_t i = 0; i < interpreter->inputs_size(); i++) {
			TfLiteTensor *t = interpreter->input(i);
			for (size_t j = 0; j < t->bytes; j++) {
				state = state * 1664525u + 1013904223u;
				t->data.int8[j] = (int8_t)((int8_t)(state >> 24) >> 4);
			}
		}
	};

	g_profiler.enabled = false;

	/* Cold: first Invoke after boot (instruction/flash cache empty). */
	fill_inputs();
	uint32_t c0 = cycles_now();
	TfLiteStatus st = interpreter->Invoke();
	const uint32_t cold = cycles_now() - c0;
	if (st != kTfLiteOk) {
		DBG_LINE("B:invoke_failed");
		return;
	}
	int8_t cold_out[SEMG_NUM_CLASSES];
	memcpy(cold_out, output->data.int8, sizeof(cold_out));

	uint32_t min_c = UINT32_MAX, max_c = 0;
	uint64_t sum_c = 0;
	const uint32_t ms0 = k_uptime_get_32();
	const uint32_t loop_c0 = cycles_now();
	for (int r = 0; r < SEMG_BENCH_RUNS; r++) {
		fill_inputs();
		c0 = cycles_now();
		interpreter->Invoke();
		const uint32_t d = cycles_now() - c0;
		min_c = d < min_c ? d : min_c;
		max_c = d > max_c ? d : max_c;
		sum_c += d;
	}
	const uint32_t loop_cycles = cycles_now() - loop_c0;
	const uint32_t wall_ms = k_uptime_get_32() - ms0;
	DBG_FMT("B:invoke cold=%u min=%u mean=%u max=%u runs=%d wall_ms=%u", cold, min_c,
		(unsigned)(sum_c / SEMG_BENCH_RUNS), max_c, SEMG_BENCH_RUNS, wall_ms);
	/* Loop cycles include the (untimed) input refill, so this is the true clock. */
	DBG_FMT("B:cpu_khz=%u", (unsigned)(loop_cycles / (wall_ms ? wall_ms : 1)));

	/* Per-operator cycles (profiler enabled; separate pass so its overhead
	 * does not pollute the totals above). */
	g_profiler.enabled = true;
	for (int r = 0; r < SEMG_BENCH_RUNS; r++) {
		fill_inputs();
		g_profiler.n_events = 0;
		interpreter->Invoke();
	}
	g_profiler.enabled = false;
	DBG_FMT("B:ops n=%u", g_profiler.n_events);
	for (uint32_t i = 0; i < g_profiler.n_events; i++) {
		DBG_FMT("B:op %u %s %u", i, g_profiler.tags[i],
			(unsigned)(g_profiler.sum[i] / SEMG_BENCH_RUNS));
	}

	char out[128];
	int n = snprintf(out, sizeof(out), "B:out");
	for (int i = 0; i < SEMG_NUM_CLASSES && n < (int)sizeof(out) - 5; i++) {
		n += snprintf(out + n, sizeof(out) - n, " %d", (int)cold_out[i]);
	}
	uart_send_line(out);
	DBG_LINE("B:done");
}
#endif

static void copy_emg_window(uint32_t start)
{
	const int c = SEMG_NUM_CHANNELS;
	for (uint32_t j = 0; j < g_cfg.window; j++) {
		uint32_t slot = (start + j) % g_cfg.window;
		for (int ch = 0; ch < c; ch++) {
			input_emg->data.int8[j * c + ch] = semg_ring[slot][ch];
		}
	}
}

static void copy_imu_window(uint32_t start)
{
	const uint32_t dec = g_cfg.semg_fs / g_cfg.imu_fs;
	const uint32_t imu_start = start / dec;
	const int c = g_cfg.imu_channels;
	for (uint32_t k = 0; k < g_cfg.imu_window; k++) {
		uint32_t slot = (imu_start + k) % IMU_RING_SIZE;
		for (int ch = 0; ch < c; ch++) {
			input_imu->data.int8[k * c + ch] = imu_ring[slot][ch];
		}
	}
}

static bool maybe_flush(void)
{
	if (semg_count < g_cfg.window) {
		return false;
	}
	if (semg_count - last_flush_count < g_cfg.hop) {
		return false;
	}

	const uint32_t start = semg_count - g_cfg.window;

	if (g_cfg.has_imu) {
		const uint32_t dec = g_cfg.semg_fs / g_cfg.imu_fs;
		const uint32_t imu_start = start / dec;
		if (imu_count < imu_start + g_cfg.imu_window) {
			/* Host ordering guarantees this should not happen. */
			DBG_FMT("ERR:imu_late semg=%u imu=%u need=%u",
				semg_count, imu_count, imu_start + g_cfg.imu_window);
			return false;
		}
		copy_imu_window(start);
	}

	copy_emg_window(start);

	uint32_t t0 = k_uptime_get_32();
	int cls = run_inference();
	uint32_t inf_ms = k_uptime_get_32() - t0;
	if (cls < 0 || cls >= SEMG_NUM_CLASSES) {
		uart_send_line("ERR:invoke");
		last_flush_count = semg_count;
		return true;
	}

	char resp[64];
	snprintf(resp, sizeof(resp), "%d %s %u", cls, g_class_names[cls], start);
	uart_send_line(resp);
	DBG_FMT("DBG:ok seq=%u inf_ms=%u start=%u semg=%u imu=%u",
		frame_seq, inf_ms, start, semg_count, imu_count);

	last_flush_count = semg_count;
	return true;
}

static bool read_session_header(session_cfg *cfg)
{
	uint8_t hdr[HDR_REST];
	if (!rx_bytes(hdr, sizeof(hdr), K_SECONDS(5))) {
		return false;
	}

	const uint8_t version = hdr[0];
	const uint8_t flags = hdr[1];
	const uint8_t semg_ch = hdr[2];
	const uint8_t imu_ch = hdr[3];
	const uint16_t window = rd_u16(&hdr[4]);
	const uint16_t hop = rd_u16(&hdr[6]);
	const uint16_t imu_window = rd_u16(&hdr[8]);
	const uint32_t semg_fs = rd_u32(&hdr[10]);
	const uint32_t imu_fs = rd_u32(&hdr[14]);
	const float semg_scale = rd_f32(&hdr[18]);
	const int8_t semg_zp = (int8_t)hdr[22];
	const float imu_scale = rd_f32(&hdr[23]);
	const int8_t imu_zp = (int8_t)hdr[27];

	if (version != PROTO_VERSION) {
		uart_send_line("ERR:version");
		return false;
	}
	if (semg_fs == 0) {
		uart_send_line("ERR:rate");
		return false;
	}
	if (semg_ch != SEMG_NUM_CHANNELS || window != SEMG_WINDOW_SIZE || hop == 0 ||
	    hop > window) {
		uart_send_line("ERR:shape");
		return false;
	}
	if (!quant_matches(semg_scale, semg_zp, input_emg)) {
		uart_send_line("ERR:quant_mismatch");
		return false;
	}

	const bool imu_present = (flags & 0x01) != 0;
	if (SEMG_HAS_IMU) {
		if (!imu_present || imu_ch != SEMG_IMU_NUM_CHANNELS ||
		    imu_window != SEMG_IMU_WINDOW_SIZE || imu_window > IMU_RING_SIZE ||
		    imu_fs == 0 || semg_fs % imu_fs != 0) {
			uart_send_line("ERR:imu_shape");
			return false;
		}
		if (!quant_matches(imu_scale, imu_zp, input_imu)) {
			uart_send_line("ERR:quant_mismatch");
			return false;
		}
	} else {
		if (imu_present || imu_ch != 0 || imu_window != 0) {
			uart_send_line("ERR:imu_unexpected");
			return false;
		}
	}

	cfg->window = window;
	cfg->hop = hop;
	cfg->imu_window = imu_window;
	cfg->semg_fs = semg_fs;
	cfg->imu_fs = imu_fs;
	cfg->semg_channels = semg_ch;
	cfg->imu_channels = imu_ch;
	cfg->has_imu = imu_present;

	return true;
}

int main(void)
{
	if (!device_is_ready(uart_dev)) {
		return 0;
	}

	DBG_LINE("D:uart_ok");

	uart_irq_callback_user_data_set(uart_dev, uart_irq_cb, NULL);
	uart_irq_rx_enable(uart_dev);

	model = tflite::GetModel(g_semg_model);
	if (model->version() != TFLITE_SCHEMA_VERSION) {
		uart_send_line("ERR:bad_schema");
		return 0;
	}

	static tflite::MicroMutableOpResolver<10> resolver;
	resolver.AddExpandDims();
	resolver.AddConv2D();
	resolver.AddReshape();
	resolver.AddMaxPool2D();
	resolver.AddMean();
	/* Full-length average pool: a cheaper CMSIS-NN replacement for MEAN (GAP). */
	resolver.AddAveragePool2D();
	resolver.AddFullyConnected();
	/* TCN sEMG branch: causal padding (PAD) and residual connections (ADD). */
	resolver.AddPad();
	resolver.AddAdd();
#if SEMG_HAS_IMU
	/* Fusion model adds a Keras Concatenate -> TFLite CONCATENATION op. */
	resolver.AddConcatenation();
#endif

#if SEMG_BENCH
	tflite::MicroProfilerInterface *profiler = &g_profiler;
#else
	tflite::MicroProfilerInterface *profiler = nullptr;
#endif
	static tflite::MicroInterpreter static_interpreter(
		model, resolver, tensor_arena, kTensorArenaSize, nullptr, profiler);
	interpreter = &static_interpreter;

	if (interpreter->AllocateTensors() != kTfLiteOk) {
		uart_send_line("ERR:alloc");
		return 0;
	}

	DBG_LINE("D:tensors_ok");
	DBG_FMT("D:arena used=%u total=%u",
		(unsigned)interpreter->arena_used_bytes(),
		(unsigned)kTensorArenaSize);

	output = interpreter->output(0);
	TfLiteTensor *t0 = interpreter->input(0);

#if SEMG_HAS_IMU
	TfLiteTensor *t1 = interpreter->input(1);
	if (t0 == nullptr || t1 == nullptr) {
		uart_send_line("ERR:input_count");
		return 0;
	}
	const bool t0_is_emg =
		t0->dims->size == 3 && t0->dims->data[0] == 1 &&
		t0->dims->data[1] == SEMG_WINDOW_SIZE &&
		t0->dims->data[2] == SEMG_NUM_CHANNELS;
	const bool t1_is_emg =
		t1->dims->size == 3 && t1->dims->data[0] == 1 &&
		t1->dims->data[1] == SEMG_WINDOW_SIZE &&
		t1->dims->data[2] == SEMG_NUM_CHANNELS;
	if (t0_is_emg) {
		input_emg = t0;
		input_imu = t1;
	} else if (t1_is_emg) {
		input_emg = t1;
		input_imu = t0;
	} else {
		uart_send_line("ERR:input_shape");
		return 0;
	}
	if (input_emg->type != kTfLiteInt8 || input_imu->type != kTfLiteInt8 ||
	    input_imu->dims->size != 3 || input_imu->dims->data[0] != 1 ||
	    input_imu->dims->data[1] != SEMG_IMU_WINDOW_SIZE ||
	    input_imu->dims->data[2] != SEMG_IMU_NUM_CHANNELS) {
		uart_send_line("ERR:imu_shape");
		return 0;
	}
#else
	input_emg = t0;
	if (input_emg == nullptr || input_emg->type != kTfLiteInt8) {
		uart_send_line("ERR:input_type");
		return 0;
	}
	if (input_emg->dims->size != 3 || input_emg->dims->data[0] != 1 ||
	    input_emg->dims->data[1] != SEMG_WINDOW_SIZE ||
	    input_emg->dims->data[2] != SEMG_NUM_CHANNELS) {
		uart_send_line("ERR:input_shape");
		return 0;
	}
#endif

	DBG_FMT("D:quant int8 scale_e9=%u zp=%d",
		(unsigned)(input_emg->params.scale * 1e9f + 0.5f),
		(int)input_emg->params.zero_point);
#if SEMG_HAS_IMU
	DBG_FMT("D:imu_shape window=%d channels=%d", SEMG_IMU_WINDOW_SIZE,
		SEMG_IMU_NUM_CHANNELS);
#endif

#if SEMG_DEBUG
	{
		DBG_LINE("D:bench_start");
		volatile float acc = 1.0f, a = 1.0000001f, b = 0.9999999f;
		uint32_t t0 = k_uptime_get_32();
		for (int i = 0; i < 1000000; i++) {
			acc = acc * a + b;
		}
		uint32_t fma_ms = k_uptime_get_32() - t0;
		DBG_FMT("D:fma_done ms=%u acc=%d", fma_ms, (int)acc);
		volatile unsigned iacc = 0;
		uint32_t t1 = k_uptime_get_32();
		for (unsigned i = 1; i <= 1000000; i++) {
			iacc += i * 3;
		}
		uint32_t mac_ms = k_uptime_get_32() - t1;
		DBG_FMT("D:bench_done fma1M=%ums int1M=%ums", fma_ms, mac_ms);
	}
#if SEMG_DEBUG_LEDS
	int ret = gpio_pin_configure_dt(&led_ready, GPIO_OUTPUT_ACTIVE);
	DBG_FMT("D:init_ok led=%d", ret);
#else
	DBG_LINE("D:init_ok");
#endif
#endif

#if SEMG_BENCH
	run_bench();
#endif

#ifdef CONFIG_SEMG_TD_BENCH
	run_td_bench(uart_send_line, tensor_arena, sizeof(tensor_arena));
#endif

	uart_send_line("READY");

	for (;;) {
		if (!wait_for_magic(K_SECONDS(1))) {
			continue;
		}
		frame_seq++;
		semg_count = 0;
		imu_count = 0;
		last_flush_count = 0;
		memset(semg_ring, 0, sizeof(semg_ring));
		memset(imu_ring, 0, sizeof(imu_ring));

		if (!read_session_header(&g_cfg)) {
			continue;
		}
		DBG_FMT("D:session window=%u hop=%u imu=%u dec=%u", g_cfg.window,
			g_cfg.hop, g_cfg.imu_window,
			g_cfg.has_imu ? g_cfg.semg_fs / g_cfg.imu_fs : 0);

		while (true) {
			uint8_t ph[3];
			if (!rx_bytes(ph, sizeof(ph), K_SECONDS(10))) {
				break;
			}
			const uint8_t type = ph[0];
			const uint16_t count = rd_u16(&ph[1]);

			if (type == PKT_SEMG) {
				if (count == 0 || count > g_cfg.window) {
					uart_send_line("ERR:pkt_count");
					break;
				}
				const size_t nbytes = (size_t)count * g_cfg.semg_channels;
				if (!rx_bytes((uint8_t *)semg_pkt, nbytes, K_SECONDS(5))) {
					uart_send_line("ERR:pkt_data");
					break;
				}
				for (uint32_t i = 0; i < count; i++) {
					uint32_t slot = (semg_count + i) % g_cfg.window;
					for (int ch = 0; ch < g_cfg.semg_channels; ch++) {
						semg_ring[slot][ch] =
							semg_pkt[i * g_cfg.semg_channels + ch];
					}
				}
				semg_count += count;
				bool flushed = maybe_flush();
				if (!flushed) {
					char ack[32];
					snprintf(ack, sizeof(ack), "ACK %u", semg_count);
					uart_send_line(ack);
				}
			} else if (type == PKT_IMU) {
				if (!g_cfg.has_imu) {
					uart_send_line("ERR:pkt_type");
					break;
				}
				if (count == 0 || count > IMU_RING_SIZE) {
					uart_send_line("ERR:pkt_count");
					break;
				}
				const size_t nbytes = (size_t)count * g_cfg.imu_channels;
				if (!rx_bytes((uint8_t *)imu_pkt, nbytes, K_SECONDS(5))) {
					uart_send_line("ERR:pkt_data");
					break;
				}
				for (uint32_t i = 0; i < count; i++) {
					uint32_t slot = (imu_count + i) % IMU_RING_SIZE;
					for (int ch = 0; ch < g_cfg.imu_channels; ch++) {
						imu_ring[slot][ch] =
							imu_pkt[i * g_cfg.imu_channels + ch];
					}
				}
				imu_count += count;
			} else {
				uart_send_line("ERR:pkt_type");
				break;
			}
		}
	}

	return 0;
}
