# 默认构建 CPU 与 CUDA。两者共用缓存和安装路径，按顺序执行，最后留下 CUDA 版本。
.DEFAULT_GOAL := all
.NOTPARALLEL:

ZIG ?= $(or $(shell command -v zig),/home/wisedu/software/zig-x86_64-linux-0.17.0/zig)
NVCC ?= nvcc
CUDA_ARCH ?=
CUDA_ARCH_FLAG := $(if $(CUDA_ARCH),-Dcuda-arch=$(CUDA_ARCH))
CUDA_TEST_ARCH := $(or $(CUDA_ARCH),native)
CUDA_TEST_ARCH_FLAGS := -arch=$(CUDA_TEST_ARCH) $(if $(filter sm_75 compute_75,$(CUDA_ARCH)),-DWK_CUDA_TURING)
CACHE_DIR := /mnt/tmp/qwen35-cache
ZIGCACHE := --cache-dir $(CACHE_DIR)
KERNELS := src/backends/cuda/kernels

.PHONY: all build cpu cpufast cuda cudabackend cuda-check test help
all: cpu cuda
build: cpu
cudabackend: cuda

# 仓库位于 NFS，构建前在数据盘上准备缓存。
$(CACHE_DIR):
	mkdir -p "$@"

cpu cpufast cuda cuda-check test test-cuda-small test-cuda-prefill: | $(CACHE_DIR)
cpu:
	$(ZIG) build $(ZIGCACHE)

cpufast:
	$(ZIG) build -Doptimize=ReleaseFast $(ZIGCACHE)

cuda:
	$(ZIG) build -Dcuda=true $(CUDA_ARCH_FLAG) -Doptimize=ReleaseFast $(ZIGCACHE)

cuda-check:
	$(ZIG) build -Dcuda=true $(CUDA_ARCH_FLAG) cuda-check $(ZIGCACHE) --summary all

# Zig 0.17 的测试结果以 Build Summary 和退出码为准。
test:
	$(ZIG) build test $(ZIGCACHE) --summary all

.PHONY: test-cuda-small test-cuda-prefill
test-cuda-prefill: PREFILL_TEST_FLAGS := -DWK_TEST_PREFILL $(KERNELS)/mmq.cu $(KERNELS)/mmvq.cu $(KERNELS)/convert.cu $(KERNELS)/caps.cu
test-cuda-small test-cuda-prefill:
	@set -eu; tmp=$$(mktemp -d); trap 'rm -rf "$$tmp"' EXIT; \
	$(ZIG) build-obj $(ZIGCACHE) -O ReleaseFast -fPIC --dep houtou -Mroot=tools/verify_cuda_small_ref.zig -Mhoutou=src/root.zig -femit-bin="$$tmp/ref.o"; \
	$(CC) -c $(KERNELS)/iq_tables_host.c -o "$$tmp/host.o"; \
	$(NVCC) $(CUDA_TEST_ARCH_FLAGS) -rdc=true -O3 -std=c++17 -I$(KERNELS) tools/verify_cuda_small.cu $(PREFILL_TEST_FLAGS) \
	  $(KERNELS)/mmvq_small.cu $(KERNELS)/iq_tables.cu "$$tmp/ref.o" "$$tmp/host.o" -o "$$tmp/verify"; \
	"$$tmp/verify"

.PHONY: test-cuda-mtp
test-cuda-mtp:
	@set -eu; tmp=$$(mktemp -d); trap 'rm -rf "$$tmp"' EXIT; \
	$(NVCC) $(CUDA_TEST_ARCH_FLAGS) -O3 -std=c++17 -I$(KERNELS) tools/verify_cuda_mtp.cu \
	  $(KERNELS)/gdn.cu $(KERNELS)/attn.cu $(KERNELS)/act.cu $(KERNELS)/elementwise.cu -o "$$tmp/verify"; \
	"$$tmp/verify"

include make/models.mk

help:
	@printf '%s\n' \
	  '构建        make [all] | cpu | cpufast | cuda' \
	  '验证        make test | cuda-check | test-cuda-small | test-cuda-prefill | test-cuda-mtp' \
	  '批量推理    make run0.8b | run0.8b-cuda | run27b | run27b-cuda' \
	  '单模型示例  make run0.8biq3xxs-cuda | run27biq3xxs-llamacpp-cuda-long' \
	  'Inkling      make runinkling | runinkling-cuda | runinkling-dspark-cuda' \
	  '三模型对比  make bench（短输入、32K、128K）；单档 BENCH_ARGS="--input-sizes 32768 --tokens 64 --repeats 1"' \
	  '27B 基准    make test27b TEST27B_ARGS="--help"' \
	  '模型列表、运行参数及长提示词目标见 make/models.mk。'
