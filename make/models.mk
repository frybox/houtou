# 目标名沿用量化格式的简写，文件名保留 GGUF 发布时的大小写和 UD 前缀。
HOUTOU ?= zig-out/bin/houtou
MODEL_ROOT ?= /mnt
MODEL_08 = $(MODEL_ROOT)/Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B
MODEL_2  = $(MODEL_ROOT)/Qwen3.5-2B-GGUF/Qwen3.5-2B
MODEL_4  = $(MODEL_ROOT)/Qwen3.5-4B-GGUF/Qwen3.5-4B
MODEL_27 = $(MODEL_ROOT)/Qwen3.8-27B-GGUF/Qwen3.8-27B
LLAMA_CLI ?= $(MODEL_ROOT)/Qwen3.8-27B-GGUF/llama-server/llama-b10707/llama-cli
LLAMA_CUDA_CLI ?= /mnt/llm-dev/llama.cpp194/build/bin/llama-cli
PROMPT ?= 天空为什么是蓝色的？
TEA_ESSAY = $(shell cat testdata/tea-essay.txt)
# 限定上下文以控制 27B 的 KV 显存，关闭检查点以便比较 prefill 耗时。
LONG_CTX := -c 4096
LONG_NGEN := -n 1200
LONG_CLI := -ctxcp 0 -ub 2048
LONG_ARGS := $(LONG_CTX) $(LONG_NGEN) -t 1 --single-turn $(LONG_CLI)

fmt_q80    := Q8_0
fmt_bf16   := BF16
fmt_iq4nl  := IQ4_NL
fmt_iq4xs  := IQ4_XS
fmt_q3km   := Q3_K_M
fmt_q3ks   := Q3_K_S
fmt_q40    := Q4_0
fmt_q41    := Q4_1
fmt_q4km   := Q4_K_M
fmt_q4ks   := Q4_K_S
fmt_q5km   := Q5_K_M
fmt_q5ks   := Q5_K_S
fmt_q6k    := Q6_K
fmt_iq2m   := UD-IQ2_M
fmt_iq2xxs := UD-IQ2_XXS
fmt_iq3xxs := UD-IQ3_XXS
fmt_iq1s   := UD-IQ1_S
fmt_q2kxl  := UD-Q2_K_XL
fmt_q3kxl  := UD-Q3_K_XL
fmt_q4kxl  := UD-Q4_K_XL
fmt_q5kxl  := UD-Q5_K_XL
fmt_q6kxl  := UD-Q6_K_XL
fmt_q8kl   := UD-Q8_K_L
fmt_q8kxl  := UD-Q8_K_XL

# 列表同时决定单格式目标和批量测量的运行顺序。
UD_08 := iq2m iq2xxs iq3xxs q2kxl q3kxl q4kxl q5kxl q6kxl q8kxl
RUN_08 := $(addprefix run0.8b,q80 bf16 iq4nl iq4xs q3km q3ks q40 q41 q4km q4ks q5km q5ks q6k \
                              $(UD_08))
RUN_27 := $(addprefix run27b,q80 q40 iq4xs iq3xxs iq2xxs iq1s q4kxl q8kl q8kxl)
CUDA_27 := $(addsuffix -cuda,$(filter-out run27bq80 run27bq8kl run27bq8kxl,$(RUN_27)))

.PHONY: run0.8b run0.8b-cuda run0.8b-llamacpp run0.8b-llamacpp-cuda run27b run27b-cuda
.PHONY: run0.8bud
run0.8bud: $(addprefix run0.8b,$(UD_08))
run0.8b: $(RUN_08)
run0.8b-cuda: $(addsuffix -cuda,$(RUN_08))
run0.8b-llamacpp: $(addsuffix -llamacpp,$(RUN_08))
run0.8b-llamacpp-cuda: $(addsuffix -llamacpp-cuda,$(RUN_08))
run27b: $(RUN_27)
run27b-cuda: $(CUDA_27)

.PHONY: $(RUN_08) $(addsuffix -cuda,$(RUN_08)) $(addsuffix -llamacpp,$(RUN_08)) $(addsuffix -llamacpp-cuda,$(RUN_08))
$(RUN_08): run0.8b%:
	$(HOUTOU) run "$(MODEL_08)-$(fmt_$*).gguf" "$(PROMPT)" -n 48 --threads 1
$(addsuffix -cuda,$(RUN_08)): run0.8b%-cuda:
	$(HOUTOU) run "$(MODEL_08)-$(fmt_$*).gguf" "$(PROMPT)" -n 48 --threads 1 --backend cuda
$(addsuffix -llamacpp,$(RUN_08)): run0.8b%-llamacpp:
	$(LLAMA_CLI) -m "$(MODEL_08)-$(fmt_$*).gguf" -p "$(PROMPT)" -n 48 -t 1 -dev none --single-turn

# 旧基准只有 Q8_0 显式用 CUDA0，其余格式沿用打包的 llama-cli 和默认设备。
llama_gpu = $(LLAMA_CLI)
run0.8bq80-llamacpp-cuda: llama_gpu = $(LLAMA_CUDA_CLI)
run0.8bq80-llamacpp-cuda: device := -dev CUDA0
$(addsuffix -llamacpp-cuda,$(RUN_08)): run0.8b%-llamacpp-cuda:
	$(llama_gpu) -m "$(MODEL_08)-$(fmt_$*).gguf" -p "$(PROMPT)" -n 48 -t 1 --single-turn $(device)

.PHONY: $(RUN_27) $(CUDA_27) run27bq8 run27bq4
run27bq8: run27bq80
run27bq4: run27bq40
run27biq4xs run27biq4xs-cuda: fmt_iq4xs := UD-IQ4_XS
$(RUN_27): run27b%:
	$(HOUTOU) run "$(MODEL_27)-$(fmt_$*).gguf" "$(PROMPT)" -n 48
$(CUDA_27): run27b%-cuda:
	$(HOUTOU) run "$(MODEL_27)-$(fmt_$*).gguf" "$(PROMPT)" -n 48 --backend cuda

.PHONY: run2b run4b run2b-cuda run4b-cuda run0.8b-cuda-long run2b-cuda-long run4b-cuda-long run2b-llamacpp-cuda
run0.8b-cuda-long: model = $(MODEL_08)-Q8_0.gguf
run2b run2b-cuda run2b-cuda-long run2b-llamacpp-cuda: model = $(MODEL_2)-Q8_0.gguf
run4b run4b-cuda run4b-cuda-long: model = $(MODEL_4)-Q8_0.gguf
run2b run4b:
	$(HOUTOU) run "$(model)" "$(PROMPT)"
run2b-cuda run4b-cuda:
	CUDA_VISIBLE_DEVICES=0 $(HOUTOU) run "$(model)" "$(PROMPT)" --backend cuda
run0.8b-cuda-long run2b-cuda-long run4b-cuda-long:
	CUDA_VISIBLE_DEVICES=0 $(HOUTOU) run "$(model)" "$(TEA_ESSAY)" --backend cuda
run2b-llamacpp-cuda:
	$(LLAMA_CLI) -m "$(model)" -p "$(PROMPT)" -n 48 -t 1 --single-turn

# 27B 的参考实现与 KV 格式对照。
REF_27 := run27biq3xxs-llamacpp-vulkan run27biq3xxs-llamacpp-cuda run27bq4kxl-llamacpp-cuda
.PHONY: $(REF_27) $(addsuffix -long,$(REF_27))
run27biq3xxs-llamacpp-cuda run27biq3xxs-llamacpp-cuda-long: llama_gpu = $(LLAMA_CUDA_CLI)
$(filter run27biq3xxs%,$(REF_27) $(addsuffix -long,$(REF_27))): model = $(MODEL_27)-$(fmt_iq3xxs).gguf
run27bq4kxl-llamacpp-cuda run27bq4kxl-llamacpp-cuda-long: model = $(MODEL_27)-$(fmt_q4kxl).gguf
$(REF_27):
	$(llama_gpu) -m "$(model)" -p "$(PROMPT)" -n 48 -t 1 --single-turn
$(addsuffix -long,$(REF_27)):
	$(llama_gpu) -m "$(model)" -p "$(TEA_ESSAY)" $(LONG_ARGS)

KV_RUNS := $(addprefix run27biq3xxs-cuda-long-kv,f32 f16 q40 q80)
.PHONY: $(KV_RUNS) run27b-long run27biq3xxs-cuda-long test27b
run27b-long run27biq3xxs-cuda-long: run27biq3xxs-cuda-long-kvf16
run27biq3xxs-cuda-long-kvq40: kv_type := q4_0
run27biq3xxs-cuda-long-kvq80: kv_type := q8_0
$(KV_RUNS): run27biq3xxs-cuda-long-kv%:
	$(HOUTOU) run "$(MODEL_27)-$(fmt_iq3xxs).gguf" "$(TEA_ESSAY)" --backend cuda --kv-type $(or $(kv_type),$*)

test27b:
	python3 scripts/bench_27b.py $(TEST27B_ARGS)

# Inkling 的五份目标权重均带 UD 前缀；DSpark 使用单独的草稿权重。
INKLING_DIR ?= $(MODEL_ROOT)/Inkling-2-Mini-GGUF
INKLING_MODEL ?= $(INKLING_DIR)/Inkling-2-Mini-$(fmt_iq3xxs).gguf
INKLING_DRAFT ?= $(INKLING_DIR)/dspark-Inkling-2-Mini-Q8_0.gguf
INKLING_TOKENS ?= 48

.PHONY: runinkling runinkling-cuda runinkling-dspark-cuda bench
runinkling-cuda runinkling-dspark-cuda: ink_backend := --backend cuda
runinkling-dspark-cuda: draft_args = --dspark "$(INKLING_DRAFT)"
runinkling runinkling-cuda runinkling-dspark-cuda:
	"$(HOUTOU)" run "$(INKLING_MODEL)" "$(PROMPT)" $(ink_backend) --threads 1 -n $(INKLING_TOKENS) $(draft_args)

QWEN4_MODEL ?= $(MODEL_ROOT)/Qwen4-35B-A3B-GGUF/$(fmt_iq3xxs)/Qwen4-35B-A3B-$(fmt_iq3xxs)-00001-of-00002.gguf

bench:
	python3 scripts/bench_inkling_qwen.py --binary "$(HOUTOU)" --inkling "$(INKLING_MODEL)" \
	  --dspark "$(INKLING_DRAFT)" --qwen "$(MODEL_27)-$(fmt_iq3xxs).gguf" \
	  --qwen4 "$(QWEN4_MODEL)" $(BENCH_ARGS)
