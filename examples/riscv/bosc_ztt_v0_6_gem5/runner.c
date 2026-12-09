/* Verify all elements, accumulation, input preservation and buffer guards. */
#include <stdint.h>
#include <stdio.h>

enum { SIDE = 4, ELEMENTS = SIDE * SIDE, CASES = 5 };

typedef struct {
  int32_t *allocated;
  int32_t *aligned;
  int64_t offset;
  int64_t sizes[2];
  int64_t strides[2];
} MemRef2D;

typedef struct {
  uint32_t before[16];
  int32_t data[ELEMENTS];
  uint32_t after[16];
} GuardedMatrix;

static GuardedMatrix a __attribute__((aligned(64)));
static GuardedMatrix b __attribute__((aligned(64)));
static GuardedMatrix c __attribute__((aligned(64)));

/* Both lowering routes retain exactly the same MLIR C interface. */
extern void _mlir_ciface_matmul(MemRef2D *a, MemRef2D *b, MemRef2D *c);
#if TEST_ZTT
#define TEST_NAME "TileLang Linalg to Ztt"
#else
#define TEST_NAME "TileLang Linalg scalar"
#endif

static int32_t input_a(unsigned index, unsigned test) {
  if (test == 0)
    return 0;
  if (test == 1)
    return (int32_t)index + 1;
  if (test == 4)
    return index / SIDE == index % SIDE;
  return (int32_t)((index * 3 + test) % 11) - 5;
}

static int32_t input_b(unsigned index, unsigned test) {
  if (test == 1)
    return 1;
  return (int32_t)((index * 5 + test * 2) % 13) - 6;
}

static int32_t initial_c(unsigned index, unsigned test) {
  return test < 2 ? 0 : (int32_t)(index % 7) - 3;
}

static unsigned check_guards(const GuardedMatrix *matrix) {
  unsigned errors = 0;
  for (unsigned i = 0; i < 16; ++i) {
    errors += matrix->before[i] != UINT32_C(0xa5a5a5a5);
    errors += matrix->after[i] != UINT32_C(0xa5a5a5a5);
  }
  return errors;
}

int main(int argc, char **argv) {
  if (argc != 2) {
    fprintf(stderr, "usage: matmul.elf REPORT_PATH\n");
    return 2;
  }
  FILE *report = fopen(argv[1], "w");
  if (!report)
    return 2;

  unsigned errors = 0;
  for (unsigned test = 0; test < CASES; ++test) {
    for (unsigned i = 0; i < 16; ++i) {
      a.before[i] = a.after[i] = UINT32_C(0xa5a5a5a5);
      b.before[i] = b.after[i] = UINT32_C(0xa5a5a5a5);
      c.before[i] = c.after[i] = UINT32_C(0xa5a5a5a5);
    }
    for (unsigned i = 0; i < ELEMENTS; ++i) {
      a.data[i] = input_a(i, test);
      b.data[i] = input_b(i, test);
      c.data[i] = initial_c(i, test);
    }

    /* Calling twice verifies that the destination's existing value is used. */
    for (unsigned repeat = 1; repeat <= 2; ++repeat) {
      MemRef2D ma = {a.data, a.data, 0, {SIDE, SIDE}, {SIDE, 1}};
      MemRef2D mb = {b.data, b.data, 0, {SIDE, SIDE}, {SIDE, 1}};
      MemRef2D mc = {c.data, c.data, 0, {SIDE, SIDE}, {SIDE, 1}};
      _mlir_ciface_matmul(&ma, &mb, &mc);
      for (unsigned row = 0; row < SIDE; ++row) {
        for (unsigned col = 0; col < SIDE; ++col) {
          const unsigned index = row * SIDE + col;
          int64_t product = 0;
          for (unsigned k = 0; k < SIDE; ++k)
            product += (int64_t)input_a(row * SIDE + k, test) *
                       input_b(k * SIDE + col, test);
          const int64_t expected = initial_c(index, test) + repeat * product;
          if (c.data[index] != expected) {
            ++errors;
            fprintf(
                report,
                "mismatch case=%u repeat=%u index=%u got=%d expected=%lld\n",
                test, repeat, index, c.data[index], (long long)expected);
          }
        }
      }
      for (unsigned i = 0; i < ELEMENTS; ++i) {
        errors += a.data[i] != input_a(i, test);
        errors += b.data[i] != input_b(i, test);
      }
      errors += check_guards(&a) + check_guards(&b) + check_guards(&c);
    }
  }
  fprintf(report, "%s: %s (cases=%u, calls=%u, errors=%u)\n", TEST_NAME,
          errors ? "FAIL" : "PASS", CASES, CASES * 2, errors);
  if (fclose(report) != 0)
    return 2;
  return errors ? 1 : 0;
}
