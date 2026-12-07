SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c
.DELETE_ON_ERROR:
.DEFAULT_GOAL := help

# Use the cross-compilation rules below instead of built-in host tool rules.
.SUFFIXES:

EXAMPLE_DIR := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
TILELANG_ROOT := $(abspath $(EXAMPLE_DIR)/../../..)
WORKSPACE := $(abspath $(TILELANG_ROOT)/..)

# Override these in config.mk or on the make command line.
-include $(EXAMPLE_DIR)/config.mk
PYTHON ?= python
LLVM_ROOT ?= $(if $(TILELANG_RISCV_LLVM_ROOT),$(TILELANG_RISCV_LLVM_ROOT),$(WORKSPACE)/buddy-mlir/llvm/build)
BUDDY_ROOT ?= $(if $(TILELANG_RISCV_BUDDY_ROOT),$(TILELANG_RISCV_BUDDY_ROOT),$(WORKSPACE)/buddy-mlir/build-24)
AME_ROOT ?= $(if $(AME_GEM5_ROOT),$(AME_GEM5_ROOT),$(WORKSPACE)/AME_gem5)
BUILD_DIR ?= $(EXAMPLE_DIR)/build
BUDDY_OPT ?= $(BUDDY_ROOT)/bin/buddy-opt
BUDDY_TRANSLATE ?= $(BUDDY_ROOT)/bin/buddy-translate
LLC ?= $(BUDDY_ROOT)/bin/buddy-llc
OBJDUMP ?= $(LLVM_ROOT)/bin/llvm-objdump
RUNTIME_CLANG ?= $(AME_ROOT)/toolchain/install/bin/clang
LD_LLD ?= $(dir $(RUNTIME_CLANG))ld.lld
GEM5 ?= $(AME_ROOT)/build/RISCV/gem5.opt
GEM5_CONFIG ?= $(AME_ROOT)/example/ame_config.py
GEM5_TIMEOUT ?= 120
RUNTIME_DIR := $(AME_ROOT)/example/common

RISCV_FEATURES := +m,+a,+f,+d,+c
ZTT_FEATURES := $(RISCV_FEATURES),+xame,+xame-gem5
LLC_FLAGS := -mtriple=riscv64-unknown-elf -target-abi=lp64d \
	-relocation-model=static -code-model=medium -verify-machineinstrs -O=2
CFLAGS := --target=riscv64-unknown-elf -march=rv64gc -mabi=lp64d \
	-mcmodel=medany -O0 -g -Wall -Wextra -Werror -ffreestanding -fno-builtin \
	-fno-vectorize -fno-slp-vectorize -ffunction-sections -fdata-sections \
	-I$(RUNTIME_DIR)/include
LDFLAGS := --target=riscv64-unknown-elf -march=rv64gc -mabi=lp64d \
	--ld-path=$(LD_LLD) -nostdlib -nostartfiles -static \
	-Wl,-T,$(RUNTIME_DIR)/link.ld -Wl,--gc-sections

# Apply after the AME conversion so any unsupported Linalg can still go to loops.
LLVM_LOWERING := --convert-linalg-to-loops --lower-affine --convert-scf-to-cf \
	--expand-strided-metadata --lower-affine --convert-cf-to-llvm \
	--convert-arith-to-llvm --convert-math-to-llvm --convert-func-to-llvm \
	--finalize-memref-to-llvm --reconcile-unrealized-casts
CONFIG_FILES := $(EXAMPLE_DIR)/Makefile $(wildcard $(EXAMPLE_DIR)/config.mk) $(BUILD_DIR)/config.txt
RUNTIME_HEADERS := $(wildcard $(RUNTIME_DIR)/include/*.h)
CONFIG_VALUES = 'PYTHON=$(PYTHON)' 'LLVM_ROOT=$(LLVM_ROOT)' \
	'BUDDY_ROOT=$(BUDDY_ROOT)' 'AME_ROOT=$(AME_ROOT)' 'BUILD_DIR=$(BUILD_DIR)' \
	'BUDDY_OPT=$(BUDDY_OPT)' 'BUDDY_TRANSLATE=$(BUDDY_TRANSLATE)' \
	'LLC=$(LLC)' 'OBJDUMP=$(OBJDUMP)' \
	'RUNTIME_CLANG=$(RUNTIME_CLANG)' 'LD_LLD=$(LD_LLD)' \
	'GEM5=$(GEM5)' 'GEM5_CONFIG=$(GEM5_CONFIG)' \
	'RISCV_FEATURES=$(RISCV_FEATURES)' 'ZTT_FEATURES=$(ZTT_FEATURES)' \
	'CFLAGS=$(CFLAGS)' 'LDFLAGS=$(LDFLAGS)' 'LLC_FLAGS=$(LLC_FLAGS)'

.PHONY: help print-config export linalg ame scalar ztt build test test-scalar test-ztt FORCE
.SECONDARY:

help:
	@printf '%s\n' \
	  'make print-config  Show tool paths and target configuration' \
	  'make export        TileLang kernel.py -> kernel.tir + kernel.mlir' \
	  'make linalg        Canonicalize exported MLIR -> linalg.mlir' \
	  'make ame           Linalg -> upstream AME dialect (kernel.ame.mlir)' \
	  'make scalar        Linalg -> loops -> LLVM IR -> RISC-V ELF' \
	  'make ztt           Linalg -> AME dialect -> LLVM IR -> Ztt ELF' \
	  'make build         Build both branches and preserve IR/assembly/disassembly' \
	  'make test          Check results and AME execution in gem5' \
	  'make -n ztt        Print the commands without executing them'

print-config:
	@printf '%s\n' $(CONFIG_VALUES)

# Compare configuration contents so command-line tool/flag changes rebuild the
# affected artifacts, while an identical invocation keeps incremental builds.
$(BUILD_DIR)/config.txt: FORCE
	@mkdir -p "$(@D)"
	@printf '%s\n' $(CONFIG_VALUES) > "$@.tmp"
	@if cmp -s "$@.tmp" "$@"; then rm -f "$@.tmp"; else mv "$@.tmp" "$@"; fi

export: $(BUILD_DIR)/kernel.mlir $(BUILD_DIR)/kernel.tir
linalg: $(BUILD_DIR)/linalg.mlir
ame: $(BUILD_DIR)/ztt/kernel.ame.mlir
scalar: $(BUILD_DIR)/scalar/matmul.elf $(BUILD_DIR)/scalar/kernel.s $(BUILD_DIR)/scalar/kernel.disasm.txt
ztt: $(BUILD_DIR)/ztt/matmul.elf $(BUILD_DIR)/ztt/kernel.s $(BUILD_DIR)/ztt/kernel.disasm.txt
build: scalar ztt
test: test-scalar test-ztt

# Python is used only for the TileLang API. All external tools run below.
$(BUILD_DIR)/kernel.mlir $(BUILD_DIR)/kernel.tir &: $(EXAMPLE_DIR)/kernel.py $(EXAMPLE_DIR)/export.py $(CONFIG_FILES)
	mkdir -p "$(BUILD_DIR)"
	TVM_FFI_DISABLE_TORCH_C_DLPACK=1 PYTHONPATH="$(TILELANG_ROOT):$${PYTHONPATH:-}" \
	  "$(PYTHON)" "$(EXAMPLE_DIR)/export.py" "$(BUILD_DIR)"

$(BUILD_DIR)/linalg.mlir: $(BUILD_DIR)/kernel.mlir $(BUDDY_OPT) $(CONFIG_FILES)
	"$(BUDDY_OPT)" "$<" --canonicalize --cse --llvm-request-c-wrappers -o "$@"

# Route 1: the standard TileLang RISC-V lowering through scalar loops.
$(BUILD_DIR)/scalar/kernel.llvm.mlir: $(BUILD_DIR)/linalg.mlir $(BUDDY_OPT) $(CONFIG_FILES)
	mkdir -p "$(@D)"
	"$(BUDDY_OPT)" "$<" $(LLVM_LOWERING) -o "$@"

# Route 2: Buddy's ZTT v0.6 lowering. The pass owns AME and emits its fallback.
$(BUILD_DIR)/ztt/kernel.ame.mlir: $(BUILD_DIR)/linalg.mlir $(BUDDY_OPT) $(CONFIG_FILES)
	mkdir -p "$(@D)"
	"$(BUDDY_OPT)" "$<" --lower-linalg-to-ame='target=gem5' -o "$@"

$(BUILD_DIR)/ztt/kernel.llvm.mlir: $(BUILD_DIR)/ztt/kernel.ame.mlir $(BUDDY_OPT) $(CONFIG_FILES)
	"$(BUDDY_OPT)" "$<" --lower-ame --canonicalize --cse $(LLVM_LOWERING) -o "$@"

$(BUILD_DIR)/%/kernel.ll: $(BUILD_DIR)/%/kernel.llvm.mlir $(BUDDY_TRANSLATE) $(CONFIG_FILES)
	"$(BUDDY_TRANSLATE)" --buddy-to-llvmir "$<" -o "$@"

$(BUILD_DIR)/scalar/%: FEATURES = $(RISCV_FEATURES)
$(BUILD_DIR)/ztt/%: FEATURES = $(ZTT_FEATURES)

$(BUILD_DIR)/%/kernel.s: $(BUILD_DIR)/%/kernel.ll $(LLC) $(CONFIG_FILES)
	"$(LLC)" $(LLC_FLAGS) -mattr=$(FEATURES) -filetype=asm "$<" -o "$@"

$(BUILD_DIR)/%/kernel.o: $(BUILD_DIR)/%/kernel.ll $(LLC) $(CONFIG_FILES)
	"$(LLC)" $(LLC_FLAGS) -mattr=$(FEATURES) -filetype=obj "$<" -o "$@"

$(BUILD_DIR)/%/kernel.disasm.txt: $(BUILD_DIR)/%/kernel.o $(OBJDUMP) $(CONFIG_FILES)
	"$(OBJDUMP)" -d --mattr=$(FEATURES) "$<" > "$@"

$(BUILD_DIR)/%/runner.o: $(EXAMPLE_DIR)/runner.c $(RUNTIME_HEADERS) $(RUNTIME_CLANG) $(CONFIG_FILES)
	mkdir -p "$(@D)"
	"$(RUNTIME_CLANG)" $(CFLAGS) -DTEST_ZTT=$(if $(filter ztt,$*),1,0) -c "$<" -o "$@"

$(BUILD_DIR)/runtime/crt.o: $(RUNTIME_DIR)/crt0.S $(RUNTIME_CLANG) $(CONFIG_FILES)
	mkdir -p "$(@D)"
	"$(RUNTIME_CLANG)" $(CFLAGS) -c "$<" -o "$@"

$(BUILD_DIR)/runtime/runtime.o: $(RUNTIME_DIR)/runtime.c $(RUNTIME_HEADERS) $(RUNTIME_CLANG) $(CONFIG_FILES)
	mkdir -p "$(@D)"
	"$(RUNTIME_CLANG)" $(CFLAGS) -c "$<" -o "$@"

$(BUILD_DIR)/%/matmul.elf: $(BUILD_DIR)/%/kernel.o $(BUILD_DIR)/%/runner.o \
	$(BUILD_DIR)/runtime/crt.o $(BUILD_DIR)/runtime/runtime.o $(RUNTIME_DIR)/link.ld $(LD_LLD) $(CONFIG_FILES)
	"$(RUNTIME_CLANG)" $(LDFLAGS) $(filter %.o,$^) -o "$@"

# Tests always rerun gem5. A stale report cannot satisfy a new test invocation.
test-scalar: scalar
	rm -f "$(BUILD_DIR)/scalar/result.txt"
	timeout "$(GEM5_TIMEOUT)" "$(GEM5)" -d "$(BUILD_DIR)/scalar/m5out" \
	  "$(GEM5_CONFIG)" --cpu minor \
	  --cmd '$(BUILD_DIR)/scalar/matmul.elf $(BUILD_DIR)/scalar/result.txt' \
	  2>&1 | tee "$(BUILD_DIR)/scalar/gem5.log"
	grep -Fx 'TileLang Linalg scalar: PASS (cases=5, calls=10, errors=0)' "$(BUILD_DIR)/scalar/result.txt"

test-ztt: ztt
	@for mnemonic in ame.acquire msettyp asettyp mls.rm mmulacc.2d mss.rm ame.release; do \
	  grep -Fq "$$mnemonic" "$(BUILD_DIR)/ztt/kernel.disasm.txt"; \
	done
	rm -f "$(BUILD_DIR)/ztt/result.txt" "$(BUILD_DIR)/ztt/m5out/stats.txt"
	timeout "$(GEM5_TIMEOUT)" "$(GEM5)" -d "$(BUILD_DIR)/ztt/m5out" \
	  "$(GEM5_CONFIG)" --cpu minor \
	  --cmd '$(BUILD_DIR)/ztt/matmul.elf $(BUILD_DIR)/ztt/result.txt' \
	  2>&1 | tee "$(BUILD_DIR)/ztt/gem5.log"
	grep -Fx 'TileLang Linalg to Ztt: PASS (cases=5, calls=10, errors=0)' "$(BUILD_DIR)/ztt/result.txt"
	@awk '$$1 == "system.cpu.commitStats0.committedInstType::Matrix" && $$2 > 0 { \
	  print "gem5 committed Matrix instructions: " $$2; found = 1 \
	} END { if (!found) { print "No Matrix instructions committed (check AME fallback)" > "/dev/stderr"; exit 1 } }' \
	  "$(BUILD_DIR)/ztt/m5out/stats.txt"
