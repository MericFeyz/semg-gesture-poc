#ifndef TD_BENCH_H_
#define TD_BENCH_H_

#include <stddef.h>
#include <stdint.h>

void run_td_bench(void (*send_line)(const char *), uint8_t *scratch_sram,
		  size_t scratch_bytes);

#endif  /* TD_BENCH_H_ */
