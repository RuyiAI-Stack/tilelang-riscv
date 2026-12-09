/* Independent numerical checks for C = A @ B, including input/guard checks. */
#include "kernel_config.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>

#if GEMM_K3
typedef uint16_t Input;
#else
typedef float Input;
#endif

typedef struct {
  void *allocated;
  void *aligned;
  int64_t offset;
  int64_t sizes[2];
  int64_t strides[2];
} MemRef2D;

_Static_assert(sizeof(void *) == 8, "The target ABI must be RV64");
_Static_assert(sizeof(MemRef2D) == 56, "MLIR rank-2 descriptor ABI mismatch");

extern void _mlir_ciface_gemm(MemRef2D *, MemRef2D *, MemRef2D *);

static struct {
  uint32_t before[16];
  Input data[GEMM_M * GEMM_K];
  uint32_t after[16];
} a __attribute__((aligned(64)));
static struct {
  uint32_t before[16];
  Input data[GEMM_K * GEMM_N];
  uint32_t after[16];
} b __attribute__((aligned(64)));
static struct {
  uint32_t before[16];
  float data[GEMM_M * GEMM_N];
  uint32_t after[16];
} c __attribute__((aligned(64)));

/* Inputs are eighths in [-1, 1], exactly representable in FP16 and FP32. */
static int input_a(unsigned row, unsigned col, unsigned test) {
  if (test == 0)
    return 0;
  if (test == 1)
    return row == col ? 8 : 0;
  if (test == 3)
    return 8;
  return (int)((row * 3 + col * 5 + test) % 17) - 8;
}

static int input_b(unsigned row, unsigned col, unsigned test) {
  if (test == 4)
    return row == col ? 8 : 0;
  if (test == 3)
    return row % 2 ? -8 : 8;
  return (int)((row * 7 + col * 3 + test) % 17) - 8;
}

static Input encode(int eighths) {
#if GEMM_K3
  /* Encode this finite input domain without executing FP16 instructions. */
  if (!eighths)
    return 0;
  unsigned magnitude = eighths < 0 ? (unsigned)-eighths : (unsigned)eighths;
  unsigned top = 0;
  for (unsigned n = magnitude; n > 1; n >>= 1)
    ++top;
  return (eighths < 0 ? 0x8000u : 0) | ((top + 12) << 10) |
         ((magnitude << (10 - top)) & 0x3ffu);
#else
  return (float)eighths * 0.125f;
#endif
}

static void reset_guards(void) {
  for (unsigned i = 0; i < 16; ++i) {
    a.before[i] = a.after[i] = UINT32_C(0xa5a5a5a5);
    b.before[i] = b.after[i] = UINT32_C(0xa5a5a5a5);
    c.before[i] = c.after[i] = UINT32_C(0xa5a5a5a5);
  }
}

static unsigned check_guards(void) {
  unsigned errors = 0;
  for (unsigned i = 0; i < 16; ++i) {
    errors += a.before[i] != UINT32_C(0xa5a5a5a5);
    errors += a.after[i] != UINT32_C(0xa5a5a5a5);
    errors += b.before[i] != UINT32_C(0xa5a5a5a5);
    errors += b.after[i] != UINT32_C(0xa5a5a5a5);
    errors += c.before[i] != UINT32_C(0xa5a5a5a5);
    errors += c.after[i] != UINT32_C(0xa5a5a5a5);
  }
  return errors;
}

int gemm_check(void) {
  unsigned errors = 0;
  for (unsigned test = 0; test < 5; ++test) {
    reset_guards();
    for (unsigned row = 0; row < GEMM_M; ++row)
      for (unsigned col = 0; col < GEMM_K; ++col)
        a.data[row * GEMM_K + col] = encode(input_a(row, col, test));
    for (unsigned row = 0; row < GEMM_K; ++row)
      for (unsigned col = 0; col < GEMM_N; ++col)
        b.data[row * GEMM_N + col] = encode(input_b(row, col, test));

    for (unsigned repeat = 0; repeat < 2; ++repeat) {
      /* GEMM must overwrite C; a stale buffer cannot satisfy either call. */
      for (unsigned i = 0; i < GEMM_M * GEMM_N; ++i)
        c.data[i] = repeat ? -999.0f : NAN;
      MemRef2D ma = {a.data, a.data, 0, {GEMM_M, GEMM_K}, {GEMM_K, 1}};
      MemRef2D mb = {b.data, b.data, 0, {GEMM_K, GEMM_N}, {GEMM_N, 1}};
      MemRef2D mc = {c.data, c.data, 0, {GEMM_M, GEMM_N}, {GEMM_N, 1}};
      _mlir_ciface_gemm(&ma, &mb, &mc);

      for (unsigned row = 0; row < GEMM_M; ++row) {
        for (unsigned col = 0; col < GEMM_N; ++col) {
          double reference = 0;
          for (unsigned k = 0; k < GEMM_K; ++k)
            reference +=
                (double)input_a(row, k, test) * input_b(k, col, test) / 64.0;
          float actual = c.data[row * GEMM_N + col];
          if (!isfinite(actual) || fabs((double)actual - reference) >
                                       1e-5 + 1e-5 * fabs(reference)) {
            if (errors < 4)
              printf(
                  "mismatch case=%u call=%u row=%u col=%u got=%g expected=%g\n",
                  test, repeat, row, col, (double)actual, reference);
            ++errors;
          }
        }
      }
      for (unsigned row = 0; row < GEMM_M; ++row)
        for (unsigned col = 0; col < GEMM_K; ++col)
          errors +=
              a.data[row * GEMM_K + col] != encode(input_a(row, col, test));
      for (unsigned row = 0; row < GEMM_K; ++row)
        for (unsigned col = 0; col < GEMM_N; ++col)
          errors +=
              b.data[row * GEMM_N + col] != encode(input_b(row, col, test));
      errors += check_guards();
    }
  }
  printf("%s GEMM: %s (M=%d, N=%d, K=%d, cases=5, calls=10, errors=%u)\n",
         GEMM_K3 ? "K3 IME" : "SG2044 RVV", errors ? "FAIL" : "PASS", GEMM_M,
         GEMM_N, GEMM_K, errors);
  return errors ? 1 : 0;
}
