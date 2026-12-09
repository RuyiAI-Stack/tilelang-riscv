/* Establish the execution core before entering any generated RVV/IME code. */
#define _GNU_SOURCE
#include "kernel_config.h"
#include <errno.h>
#include <fcntl.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

extern int gemm_check(void);

int main(int argc, char **argv) {
  long cpu = GEMM_K3 ? 8 : 0;
  if (argc != 1) {
    if (argc != 3 || strcmp(argv[1], "--cpu") != 0) {
      fprintf(stderr, "usage: gemm.elf [--cpu CPU_ID]\n");
      return 2;
    }
    char *end;
    errno = 0;
    cpu = strtol(argv[2], &end, 10);
    if (errno || !*argv[2] || *end || cpu < 0 || cpu >= CPU_SETSIZE) {
      fprintf(stderr, "invalid CPU ID: %s\n", argv[2]);
      return 2;
    }
  }
#if GEMM_K3
  int fd = open("/proc/set_ai_thread", O_WRONLY);
  if (fd < 0) {
    perror("open /proc/set_ai_thread");
    return 2;
  }
  ssize_t written = write(fd, "0", 1);
  int saved_errno = errno;
  close(fd);
  if (written != 1) {
    errno = written < 0 ? saved_errno : EIO;
    perror("register current AI thread");
    return 2;
  }
#endif
  cpu_set_t mask;
  CPU_ZERO(&mask);
  CPU_SET(cpu, &mask);
  if (sched_setaffinity(0, sizeof(mask), &mask)) {
    perror("sched_setaffinity");
    return 2;
  }
  unsigned long vlenb;
  __asm__ volatile("csrr %0, vlenb" : "=r"(vlenb));
  const unsigned long expected = GEMM_K3 ? 128 : 16;
  if (vlenb != expected) {
    fprintf(stderr, "expected vlenb=%lu, got %lu on CPU %d\n", expected, vlenb,
            sched_getcpu());
    return 2;
  }
  printf("Platform: %s, cpu=%d, vlenb=%lu\n", GEMM_K3 ? "K3 IME" : "SG2044 RVV",
         sched_getcpu(), vlenb);
  return gemm_check();
}
