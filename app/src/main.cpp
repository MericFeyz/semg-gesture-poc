/*
 * sEMG gesture classification on nRF5340 DK using TensorFlow Lite Micro.
 *
 * Receives raw 12-channel sEMG windows over UART, normalizes them with the
 * training-fitted per-channel statistics, runs inference, and replies with the
 * predicted class.
 *
 * Protocol (host -> board), all little-endian:
 *   magic:  4 bytes 'S' 'E' 'M' 'G'
 *   data:   SEMG_WINDOW_SIZE * SEMG_NUM_CHANNELS float32 (time-major)
 *
 * Protocol (board -> host):
 *   "<index> <name>\n"  e.g. "3 Movement_3\n" or "0 Rest\n"
 */

#include <string.h>

#include <zephyr/kernel.h>
#include <zephyr/drivers/uart.h>
#include <zephyr/drivers/gpio.h>
#include <zephyr/sys/atomic.h>

#include "model_data.h"

/* Build-time observability switch.
 *
 * Debug builds (SEMG_DEBUG 1) add a second diagnostic line after every UART
 * protocol line, richer error lines, and LED indicators. The protocol line
 * itself ("<idx> <name>") stays first and byte-compatible, so the same
 * harnesses work; host-side readers must simply skip DBG:/D: lines while
 * debugging. Set to 0 for protocol-clean production builds.
 */
#define SEMG_DEBUG 1

#include <tensorflow/lite/micro/micro_interpreter.h>
#include <tensorflow/lite/micro/micro_mutable_op_resolver.h>
#include <tensorflow/lite/schema/schema_generated.h>

#define MAGIC0 'S'
#define MAGIC1 'E'
#define MAGIC2 'M'
#define MAGIC3 'G'

/* Message queue carrying received UART bytes from ISR to the main loop.
 *
 * On real hardware the UART delivers bytes at the configured baud rate, so a
 * few KiB is plenty. The native simulator delivers a whole frame in one burst,
 * so size it to hold a full frame there.
 */
#ifdef CONFIG_BOARD_NATIVE_SIM
#define SEMG_UART_MSGQ_SIZE 32768
#else
#define SEMG_UART_MSGQ_SIZE 4096
#endif
K_MSGQ_DEFINE(uart_msgq, sizeof(char), SEMG_UART_MSGQ_SIZE, 4);

static const struct device *uart_dev = DEVICE_DT_GET(DT_NODELABEL(uart0));

#if SEMG_DEBUG
/* LEDs only exist on real boards; native_sim DTS has no led0/led1 nodes. */
#if DT_NODE_EXISTS(DT_NODELABEL(led0)) && DT_NODE_EXISTS(DT_NODELABEL(led1))
#define SEMG_DEBUG_LEDS 1
#else
#define SEMG_DEBUG_LEDS 0
#endif
#else
#define SEMG_DEBUG_LEDS 0
#endif

#if SEMG_DEBUG_LEDS
/* DK LEDs (gpio pins from nrf5340dk_common.dtsi, referenced by nodelabel). */
static const struct gpio_dt_spec led_heartbeat =
	GPIO_DT_SPEC_GET(DT_NODELABEL(led0), gpios);
static const struct gpio_dt_spec led_ready =
	GPIO_DT_SPEC_GET(DT_NODELABEL(led1), gpios);
#endif

/* Bytes the RX interrupt wanted to enqueue but the queue could not take.
 * Non-zero after a frame is direct evidence of ISR->main backpressure loss.
 */
#if SEMG_DEBUG
static atomic_t uart_rx_drops;
static uint32_t frame_seq;
#endif

/* TensorFlow Lite Micro globals. */
namespace {
const tflite::Model *model = nullptr;
tflite::MicroInterpreter *interpreter = nullptr;
TfLiteTensor *input = nullptr;
TfLiteTensor *output = nullptr;

/* Quantization parameters for int8 inference (valid when input->type is
 * kTfLiteInt8). The firmware z-scores raw samples in float, then quantizes:
 *   q = round(x_norm / scale) + zero_point
 * The output logits stay int8; argmax over int8 is identical to argmax over
 * the dequantized floats since dequantization is monotonic. */
static bool input_is_int8 = false;
static float in_scale = 1.0f;
static int32_t in_zp = 0;

constexpr int kTensorArenaSize = 128 * 1024;
__attribute__((aligned(16))) uint8_t tensor_arena[kTensorArenaSize];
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
		char b_[96];                                                       \
		snprintf(b_, sizeof(b_), __VA_ARGS__);                             \
		uart_send_line(b_);                                                \
	} while (0)

/* Heartbeat: proves the kernel scheduler and our thread live even if the app
 * hangs before or during UART/TFLM setup. LED1 (led_ready) is lit once the
 * full inference stack is up. */
/* Known issue: enabling this thread (any stack size/priority) stops boot
 * after D:uart_ok even though it cannot preempt init (prio 7 vs main 0).
 * Presence-only side effect; revisit with CONFIG_THREAD_ANALYZER later. */
#define SEMG_DEBUG_HEARTBEAT 0
#if SEMG_DEBUG_HEARTBEAT
static void heartbeat_thread(void)
{
	int ret = gpio_pin_configure_dt(&led_heartbeat, GPIO_OUTPUT_LOW);
	if (ret != 0) {
		return;
	}
	for (;;) {
		gpio_pin_toggle_dt(&led_heartbeat);
		k_msleep(500);
	}
}
K_THREAD_DEFINE(heartbeat, 4096, heartbeat_thread, NULL, NULL, NULL, 7, 0, 0);
#endif /* SEMG_DEBUG_HEARTBEAT */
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

/* Read one byte from the RX queue; blocks up to `timeout`. Returns false on
 * timeout (or if the byte cannot be delivered).
 */
static bool rx_byte(uint8_t *out, k_timeout_t timeout)
{
	return k_msgq_get(&uart_msgq, out, timeout) == 0;
}

/* Read exactly `len` bytes into `buf`. Returns false on timeout. */
static bool rx_bytes(uint8_t *buf, size_t len, k_timeout_t timeout)
{
	for (size_t i = 0; i < len; i++) {
		if (!rx_byte(&buf[i], timeout)) {
			return false;
		}
	}
	return true;
}

static void uart_read_discard(k_timeout_t timeout)
{
	uint8_t c;
	while (k_msgq_get(&uart_msgq, &c, timeout) == 0) {
	}
}

/* Wait for the 4-byte magic. Returns false on timeout. */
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

static int run_inference(void)
{
	TfLiteStatus invoke_status = interpreter->Invoke();
	if (invoke_status != kTfLiteOk) {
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

int main(void)
{
	if (!device_is_ready(uart_dev)) {
		return 0;
	}

	DBG_LINE("D:uart_ok");

	uart_irq_callback_user_data_set(uart_dev, uart_irq_cb, NULL);
	uart_irq_rx_enable(uart_dev);

	/* Setup TensorFlow Lite Micro. */
	model = tflite::GetModel(g_semg_model);
	if (model->version() != TFLITE_SCHEMA_VERSION) {
		uart_send_line("ERR:bad_schema");
		return 0;
	}

	static tflite::MicroMutableOpResolver<6> resolver;
	resolver.AddExpandDims();
	resolver.AddConv2D();
	resolver.AddReshape();
	resolver.AddMaxPool2D();
	resolver.AddMean();
	resolver.AddFullyConnected();

	static tflite::MicroInterpreter static_interpreter(
		model, resolver, tensor_arena, kTensorArenaSize);
	interpreter = &static_interpreter;

	if (interpreter->AllocateTensors() != kTfLiteOk) {
		uart_send_line("ERR:alloc");
		return 0;
	}

	DBG_LINE("D:tensors_ok");

	input = interpreter->input(0);
	output = interpreter->output(0);

	if (input->type == kTfLiteInt8) {
		input_is_int8 = true;
		in_scale = input->params.scale;
		in_zp = input->params.zero_point;
		DBG_FMT("D:quant int8 scale=%.7f zp=%d", (double)in_scale, (int)in_zp);
	} else if (input->type == kTfLiteFloat32) {
		DBG_LINE("D:quant float32");
	} else {
		uart_send_line("ERR:input_type");
		return 0;
	}

	if (input->dims->size != 3 ||
	    input->dims->data[0] != 1 ||
	    input->dims->data[1] != SEMG_WINDOW_SIZE ||
	    input->dims->data[2] != SEMG_NUM_CHANNELS) {
		uart_send_line("ERR:input_shape");
		return 0;
	}

	const size_t n_bytes = (size_t)SEMG_WINDOW_SIZE * SEMG_NUM_CHANNELS * 4;
	uint8_t raw[4];

#if SEMG_DEBUG
	/* CPU throughput benchmark: 1M fused multiply-adds (hard-float path) and
	 * 1M integer MACs. If FMA ms is in the ~5-30 ms range, the core+FPU run
	 * at expected speed and any inference slowness lives in the kernels. */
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

	uart_send_line("READY");

	for (;;) {
		if (!wait_for_magic(K_SECONDS(1))) {
			continue;
		}
		frame_seq++;
		uint32_t t_start = k_uptime_get_32();

		bool ok = true;
		size_t got = 0; /* bytes received into this frame so far */
		for (size_t i = 0; i < n_bytes; i += 4) {
			if (!rx_bytes(raw, sizeof(raw), K_SECONDS(5))) {
				ok = false;
				break;
			}
			got += 4;
			float f;
			memcpy(&f, raw, sizeof(float));
			uint32_t channel = (uint32_t)((i / 4) % SEMG_NUM_CHANNELS);
			float mean = g_channel_mean[channel];
			float std = g_channel_std[channel];
			float norm = (f - mean) / (std + 1e-6f);
			if (input_is_int8) {
				int q = (int)lrintf(norm / in_scale) + (int)in_zp;
				if (q > 127) {
					q = 127;
				} else if (q < -128) {
					q = -128;
				}
				input->data.int8[i / 4] = (int8_t)q;
			} else {
				input->data.f[i / 4] = norm;
			}
		}

		uint32_t t_rx = k_uptime_get_32() - t_start;

		if (!ok) {
			/* Shortfall > 0 proves byte loss on RX; dt shows whether the
			 * stream stalled mid-frame. */
			DBG_FMT("ERR:frame seq=%u got=%u/%u rx_ms=%u drops=%u",
				frame_seq, (unsigned)got, (unsigned)n_bytes,
				t_rx, (unsigned)atomic_get(&uart_rx_drops));
			uart_read_discard(K_NO_WAIT);
			continue;
		}

		uint32_t t_inf0 = k_uptime_get_32();
		int cls = run_inference();
		uint32_t t_inf = k_uptime_get_32() - t_inf0;
		if (cls < 0) {
			DBG_FMT("ERR:invoke seq=%u drops=%u",
				frame_seq, (unsigned)atomic_get(&uart_rx_drops));
			uart_send_line("ERR:invoke");
			continue;
		}

		char resp[64];
		snprintf(resp, sizeof(resp), "%d %s", cls, g_class_names[cls]);
		uart_send_line(resp);

		/* Diagnostic companion line: always AFTER the protocol line.
		 * Host-side debug readers must skip DBG: lines. */
		DBG_FMT("DBG:ok seq=%u rx_ms=%u inf_ms=%u drops=%u",
			frame_seq, t_rx, t_inf,
			(unsigned)atomic_get(&uart_rx_drops));
	}

	return 0;
}
