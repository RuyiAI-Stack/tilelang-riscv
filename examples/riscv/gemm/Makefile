SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c
.DEFAULT_GOAL := help
.DELETE_ON_ERROR:
.SUFFIXES:
.SECONDARY:

EXAMPLE_DIR := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
TILELANG_ROOT := $(abspath $(EXAMPLE_DIR)/../../..)
WORKSPACE := $(abspath $(TILELANG_ROOT)/..)
-include $(EXAMPLE_DIR)/config.mk

PYTHON ?= python
LLVM_ROOT ?= $(if $(TILELANG_RISCV_LLVM_ROOT),$(TILELANG_RISCV_LLVM_ROOT),$(WORKSPACE)/buddy-mlir/llvm/build)
BUDDY_ROOT ?= $(if $(TILELANG_RISCV_BUDDY_ROOT),$(TILELANG_RISCV_BUDDY_ROOT),$(WORKSPACE)/buddy-mlir/build-24)
BUDDY_OPT ?= $(BUDDY_ROOT)/bin/buddy-opt
BUDDY_TRANSLATE ?= $(BUDDY_ROOT)/bin/buddy-translate
BUDDY_LLC ?= $(BUDDY_ROOT)/bin/buddy-llc
CLANG ?= $(LLVM_ROOT)/bin/clang
OBJDUMP ?= $(LLVM_ROOT)/bin/llvm-objdump
GCC ?= riscv64-linux-gnu-gcc
BUILD_DIR ?= $(EXAMPLE_DIR)/build
SG2044_CPU ?= 0
K3_CPU ?= 8
RUN_TIMEOUT ?= 120

LLVM_LOWERING := --convert-linalg-to-loops --lower-affine --convert-vector-to-llvm \
	--convert-scf-to-cf --expand-strided-metadata --lower-affine \
	--convert-cf-to-llvm --convert-arith-to-llvm --convert-math-to-llvm \
	--convert-func-to-llvm --finalize-memref-to-llvm --reconcile-unrealized-casts
RVV_FLAGS := --target=riscv64-unknown-linux-gnu -march=rv64gcv -mabi=lp64d \
	-O3 -fvectorize -fno-slp-vectorize -ffp-contract=off -Wno-override-module
IME_FLAGS := -mtriple=riscv64-unknown-linux-gnu -mcpu=spacemit-a100 \
	-target-abi=lp64d -O=3 -verify-machineinstrs
# Keep the Linux entry point scalar until affinity and AI mode are established.
RUNNER_FLAGS := -march=rv64gc -mabi=lp64d -O2 -fno-tree-vectorize \
	-ffp-contract=off -Wall -Wextra -Werror
CONFIG_VALUES = 'PYTHON=$(PYTHON)' 'TILELANG_ROOT=$(TILELANG_ROOT)' \
	'LLVM_ROOT=$(LLVM_ROOT)' 'BUDDY_ROOT=$(BUDDY_ROOT)' \
	'BUDDY_OPT=$(BUDDY_OPT)' 'BUDDY_TRANSLATE=$(BUDDY_TRANSLATE)' \
	'BUDDY_LLC=$(BUDDY_LLC)' 'CLANG=$(CLANG)' 'OBJDUMP=$(OBJDUMP)' \
	'GCC=$(GCC)' 'BUILD_DIR=$(BUILD_DIR)' 'RVV_FLAGS=$(RVV_FLAGS)' \
	'IME_FLAGS=$(IME_FLAGS)' 'RUNNER_FLAGS=$(RUNNER_FLAGS)' 'LLVM_LOWERING=$(LLVM_LOWERING)'
CONFIG_FILES := $(EXAMPLE_DIR)/Makefile $(wildcard $(EXAMPLE_DIR)/config.mk) $(BUILD_DIR)/config.txt

.PHONY: help print-config sg2044 k3 build check-sg2044 check-k3 check run-sg2044 run-k3 FORCE
help:
	@printf '%s\n' \
	  'make sg2044        Build SG2044 FP32 RVV GEMM and check generated instructions' \
	  'make k3            Build K3 FP16/FP32 IME GEMM and check generated instructions' \
	  'make build         Build and inspect both platform executables' \
	  'make run-sg2044    Execute and validate on SG2044 (SG2044_CPU=0)' \
	  'make run-k3        Execute and validate on K3 A100 (K3_CPU=8)' \
	  'make print-config Show configured tool paths and compiler flags' \
	  'make -Bn k3        Display the complete K3 compilation commands'

print-config:
	@printf '%s\n' $(CONFIG_VALUES) 'SG2044_CPU=$(SG2044_CPU)' 'K3_CPU=$(K3_CPU)'

$(BUILD_DIR)/config.txt: FORCE
	@mkdir -p "$(@D)"
	@printf '%s\n' $(CONFIG_VALUES) > "$@.tmp"
	@if cmp -s "$@.tmp" "$@"; then rm -f "$@.tmp"; else mv "$@.tmp" "$@"; fi

$(BUILD_DIR)/%/kernel.mlir $(BUILD_DIR)/%/kernel.tir $(BUILD_DIR)/%/kernel_config.h &: $(EXAMPLE_DIR)/gemm.py $(CONFIG_FILES)
	mkdir -p "$(@D)"
	TVM_FFI_DISABLE_TORCH_C_DLPACK=1 PYTHONPATH="$(TILELANG_ROOT):$${PYTHONPATH:-}" \
	  "$(PYTHON)" "$(EXAMPLE_DIR)/gemm.py" --platform "$*" --output "$(@D)"

$(BUILD_DIR)/%/kernel.linalg.mlir: $(BUILD_DIR)/%/kernel.mlir $(BUDDY_OPT) $(CONFIG_FILES)
	"$(BUDDY_OPT)" "$<" --canonicalize --cse --llvm-request-c-wrappers -o "$@"

$(BUILD_DIR)/sg2044/kernel.llvm.mlir: $(BUILD_DIR)/sg2044/kernel.linalg.mlir $(CONFIG_FILES)
	"$(BUDDY_OPT)" "$<" $(LLVM_LOWERING) -o "$@"

$(BUILD_DIR)/k3/kernel.ime.mlir: $(BUILD_DIR)/k3/kernel.linalg.mlir $(CONFIG_FILES)
	"$(BUDDY_OPT)" "$<" --lower-linalg-to-ime='target=k3 a100-fp16=true' -o "$@"
	grep -Fq 'ime.vfwmadot' "$@"
	! grep -Fq 'linalg.matmul' "$@"

$(BUILD_DIR)/k3/kernel.llvm.mlir: $(BUILD_DIR)/k3/kernel.ime.mlir $(CONFIG_FILES)
	"$(BUDDY_OPT)" "$<" --lower-ime='target=k3' $(LLVM_LOWERING) -o "$@"

$(BUILD_DIR)/%/kernel.ll: $(BUILD_DIR)/%/kernel.llvm.mlir $(BUDDY_TRANSLATE) $(CONFIG_FILES)
	"$(BUDDY_TRANSLATE)" --buddy-to-llvmir "$<" -o "$@"

$(BUILD_DIR)/sg2044/kernel.s: $(BUILD_DIR)/sg2044/kernel.ll $(CLANG) $(CONFIG_FILES)
	"$(CLANG)" $(RVV_FLAGS) -S -x ir "$<" -o "$@"

$(BUILD_DIR)/sg2044/kernel.o: $(BUILD_DIR)/sg2044/kernel.ll $(CLANG) $(CONFIG_FILES)
	"$(CLANG)" $(RVV_FLAGS) -c -x ir "$<" -o "$@"

$(BUILD_DIR)/k3/kernel.s: $(BUILD_DIR)/k3/kernel.ll $(BUDDY_LLC) $(CONFIG_FILES)
	"$(BUDDY_LLC)" $(IME_FLAGS) -filetype=asm "$<" -o "$@"

$(BUILD_DIR)/k3/kernel.o: $(BUILD_DIR)/k3/kernel.ll $(BUDDY_LLC) $(CONFIG_FILES)
	"$(BUDDY_LLC)" $(IME_FLAGS) -filetype=obj "$<" -o "$@"

$(BUILD_DIR)/sg2044/kernel.disasm.txt: DISASM_FLAGS = --mattr=+m,+a,+f,+d,+c,+v
$(BUILD_DIR)/k3/kernel.disasm.txt: DISASM_FLAGS = --mcpu=spacemit-a100
$(BUILD_DIR)/%/kernel.disasm.txt: $(BUILD_DIR)/%/kernel.o $(OBJDUMP) $(CONFIG_FILES)
	"$(OBJDUMP)" -d $(DISASM_FLAGS) "$<" > "$@"

$(BUILD_DIR)/%/runner.o: $(EXAMPLE_DIR)/runner.c $(BUILD_DIR)/%/kernel_config.h $(CONFIG_FILES)
	"$(GCC)" $(RUNNER_FLAGS) -I"$(@D)" -c "$<" -o "$@"

$(BUILD_DIR)/%/platform.o: $(EXAMPLE_DIR)/platform.c $(BUILD_DIR)/%/kernel_config.h $(CONFIG_FILES)
	"$(GCC)" $(RUNNER_FLAGS) -I"$(@D)" -c "$<" -o "$@"

$(BUILD_DIR)/%/gemm.elf: $(BUILD_DIR)/%/kernel.o $(BUILD_DIR)/%/runner.o $(BUILD_DIR)/%/platform.o $(CONFIG_FILES)
	"$(GCC)" -march=rv64gc -mabi=lp64d -static $(filter %.o,$^) -lm -o "$@"

sg2044: check-sg2044
k3: check-k3
build: sg2044 k3
check: check-sg2044 check-k3
check-sg2044: $(BUILD_DIR)/sg2044/gemm.elf $(BUILD_DIR)/sg2044/kernel.s $(BUILD_DIR)/sg2044/kernel.disasm.txt
	grep -Eq '\bvf(mul|add|macc|madd|red[ou]sum)\.' "$(BUILD_DIR)/sg2044/kernel.disasm.txt"
	! grep -Eq '\bsmt\.|\bame\.|\bmmulacc\.' "$(BUILD_DIR)/sg2044/kernel.disasm.txt"
	@printf '%s\n' 'SG2044 RVV instruction check: PASS (not hardware execution)'

check-k3: $(BUILD_DIR)/k3/gemm.elf $(BUILD_DIR)/k3/kernel.s $(BUILD_DIR)/k3/kernel.disasm.txt
	# Buddy's A100 memref bridge emits this fixed-register dot as a raw word.
	# Accept the decoded mnemonic or the actual v16/v8/v12 encoding in the object.
	grep -Eq '\bsmt\.vfwmadot\b|\.word[[:space:]]+0x9ec4482b\b' "$(BUILD_DIR)/k3/kernel.disasm.txt"
	@printf '%s\n' 'K3 IME instruction check: PASS (not hardware execution)'

run-sg2044: sg2044
	timeout "$(RUN_TIMEOUT)" "$(BUILD_DIR)/sg2044/gemm.elf" --cpu "$(SG2044_CPU)"

run-k3: k3
	timeout "$(RUN_TIMEOUT)" "$(BUILD_DIR)/k3/gemm.elf" --cpu "$(K3_CPU)"
