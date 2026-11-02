PYTHON ?= python3
IVERILOG ?= iverilog
VVP ?= vvp
BUILD := build
MODEL ?= alexnet
INDEX ?= 0
LANES ?= 32
PAR ?= 32
TF_MODEL := $(BUILD)/demo/model.json
GPT_LANES ?= 64
GPT_ROWS ?= 1
GPT_BATCH ?= 1
PROMPT ?= Once upon a time
NEW_TOKENS ?= 24
HF := https://huggingface.co/karpathy/tinyllamas/resolve/main

.PHONY: all setup data train demo demo-xsim sim test test-py test-accel test-units \
        regress regress-random sweep synth results vivado vivado-synth \
        transformer test-transformer transformer-synth check clean vivado-post-synth vivado-power \
        gpt-data gpt-export gpt-demo gpt-test gpt-test-onchip gpt-test-rows gpt-test-batch gpt-synth

all: test

setup:
	$(PYTHON) -m pip install -r requirements.txt

data:
	$(PYTHON) -c "import sys; sys.path.insert(0, 'python'); import datasets; datasets.download_mnist(); datasets.download_cifar10()"

train:
	$(PYTHON) python/train.py --model mlp
	$(PYTHON) python/train.py --model lenet5
	$(PYTHON) python/train.py --model alexnet

# ---------------------------------------------------------------- demo
# make demo MODEL=alexnet INDEX=1234
demo:
	$(PYTHON) python/demo.py --model $(MODEL) --index $(INDEX) --lanes $(LANES) --par $(PAR)

demo-xsim:
	$(PYTHON) python/demo.py --model $(MODEL) --index $(INDEX) --lanes $(LANES) --par $(PAR) --xsim

# re-run the simulation of whatever is compiled in build/run
sim:
	$(PYTHON) python/sim.py $(BUILD)/run

# ---------------------------------------------------------------- tests
test: test-py test-units test-accel test-transformer

test-py: transformer
	$(PYTHON) -m unittest discover -s tests -v

$(BUILD)/sim:
	mkdir -p $@

test-units: | $(BUILD)/sim
	$(IVERILOG) -g2012 -o $(BUILD)/sim/pool.vvp rtl/pool_engine.sv tb/tb_pool_engine.sv
	$(VVP) -n $(BUILD)/sim/pool.vvp
	$(IVERILOG) -g2012 -Ptb_pool_engine.LANES=4 -o $(BUILD)/sim/pool4.vvp rtl/pool_engine.sv tb/tb_pool_engine.sv
	$(VVP) -n $(BUILD)/sim/pool4.vvp
	$(IVERILOG) -g2012 -o $(BUILD)/sim/pool3.vvp rtl/pool_engine.sv tb/tb_pool_k3.sv
	$(VVP) -n $(BUILD)/sim/pool3.vvp
	$(IVERILOG) -g2012 -Ptb_pool_k3.LANES=9 -o $(BUILD)/sim/pool9.vvp rtl/pool_engine.sv tb/tb_pool_k3.sv
	$(VVP) -n $(BUILD)/sim/pool9.vvp

# one test image per model plus 40 random layer shapes, all bit-exact per layer
test-accel:
	$(PYTHON) python/regress.py --model mlp --count 8
	$(PYTHON) python/regress.py --model lenet5 --count 8
	$(PYTHON) python/regress.py --model alexnet --count 8
	$(PYTHON) python/regress.py --random-layers 40

# ---------------------------------------------------------------- results
regress:
	$(PYTHON) python/regress.py --model mlp --count 200
	$(PYTHON) python/regress.py --model lenet5 --count 200
	$(PYTHON) python/regress.py --model alexnet --count 200

regress-random:
	$(PYTHON) python/regress.py --random-layers 200

sweep:
	$(PYTHON) python/sweep.py --model mlp
	$(PYTHON) python/sweep.py --model lenet5
	$(PYTHON) python/sweep.py --model alexnet --max-sim 20000000

synth:
	$(PYTHON) python/synth.py

results: regress regress-random sweep synth
	$(PYTHON) python/report.py

vivado:
	vivado -mode batch -source scripts/create_vivado_project.tcl -tclargs $(BUILD)/vivado

vivado-synth:
	vivado -mode batch -source scripts/vivado_synth.tcl

# Behavioral simulation, full-core synthesis, post-synthesis functional
# simulation, and a SAIF-based post-synthesis power estimate. No place/route.
vivado-post-synth:
	vivado -mode batch -source scripts/vivado_post_synth.tcl -tclargs $(or $(PERIOD),4.0) $(or $(RUN_DIR),build/run) $(or $(OUT_DIR),build/vivado_post_synth) $(FLOW)

# Regenerate activity and power report for an already synthesized design.
vivado-power:
	vivado -mode batch -source scripts/vivado_power_saif.tcl

# ---------------------------------------------------------------- transformer extension
transformer:
	$(PYTHON) python/export.py --demo --output $(BUILD)/demo --lanes 4
	$(PYTHON) python/ref_int.py --model $(TF_MODEL) --tokens 1,7,3 --new-tokens 4
	$(PYTHON) python/gen_vectors.py --output $(BUILD)/vectors --lanes 4
	$(PYTHON) python/pack_transformer.py --model $(TF_MODEL) --tokens 1,7,3 --forwards 6 --golden $(BUILD)/demo/golden_tokens.txt

transformer-synth:
	vivado -mode batch -source scripts/vivado_transformer_synth.tcl -tclargs $(or $(TF_MEM),build/transformer/tiny_stories/context16_one_token) $(or $(TF_SYNTH_OUT),build/vivado_transformer) $(or $(TF_PERIOD),10.0) $(or $(TF_LANES),4) $(or $(TF_CACHE_BITS),8) $(or $(TF_TOP),transformer_top) $(or $(TF_BATCH),1)

test-transformer: transformer | $(BUILD)/sim
	$(IVERILOG) -g2012 -o $(BUILD)/sim/matvec.vvp rtl/matvec_engine.sv tb/tb_matvec_engine.sv
	$(VVP) -n $(BUILD)/sim/matvec.vvp
	@for dim in 5 6 7; do \
	  $(IVERILOG) -g2012 -Ptb_matvec_engine.IN_DIM=$$dim -Ptb_matvec_engine.VECTOR_PREFIX="\"$(BUILD)/vectors/matvec$$dim\"" -o $(BUILD)/sim/matvec$$dim.vvp rtl/matvec_engine.sv tb/tb_matvec_engine.sv && \
	  $(VVP) -n $(BUILD)/sim/matvec$$dim.vvp || exit 1; \
	done
	$(IVERILOG) -g2012 -o $(BUILD)/sim/rmsnorm.vvp rtl/rmsnorm_unit.sv tb/tb_rmsnorm_unit.sv
	$(VVP) -n $(BUILD)/sim/rmsnorm.vvp
	$(IVERILOG) -g2012 -o $(BUILD)/sim/rope.vvp rtl/rope_unit.sv tb/tb_rope_unit.sv
	$(VVP) -n $(BUILD)/sim/rope.vvp
	$(IVERILOG) -g2012 -o $(BUILD)/sim/argmax.vvp rtl/argmax_unit.sv tb/tb_argmax_unit.sv
	$(VVP) -n $(BUILD)/sim/argmax.vvp
	$(IVERILOG) -g2012 -o $(BUILD)/sim/argmax_restart.vvp rtl/argmax_unit.sv tb/tb_argmax_restart.sv
	$(VVP) -n $(BUILD)/sim/argmax_restart.vvp
	@for w in 2 4 8; do \
	  $(IVERILOG) -g2012 -Ptb_argmax_vec.WIDTH=$$w -o $(BUILD)/sim/argmax_vec$$w.vvp rtl/argmax_unit.sv tb/tb_argmax_vec.sv && \
	  $(VVP) -n $(BUILD)/sim/argmax_vec$$w.vvp || exit 1; \
	done
	@for cfg in "4 2 13 12 1" "4 4 13 12 3" "3 2 8 6 2" "8 4 20 8 5" "64 4 172 32 4" "1 2 5 6 8"; do \
	  set -- $$cfg; \
	  $(IVERILOG) -g2012 -Ptb_matvec_rows.LANES=$$1 -Ptb_matvec_rows.ROWS=$$2 -Ptb_matvec_rows.IN_DIM=$$3 -Ptb_matvec_rows.OUT_DIM=$$4 -Ptb_matvec_rows.TOKENS=$$5 -o $(BUILD)/sim/matvec_rows.vvp rtl/matvec_stream.sv tb/tb_matvec_rows.sv && \
	  $(VVP) -n $(BUILD)/sim/matvec_rows.vvp || exit 1; \
	done
	$(IVERILOG) -g2012 -o $(BUILD)/sim/attention.vvp rtl/attention_unit.sv tb/tb_attention_unit.sv
	$(VVP) -n $(BUILD)/sim/attention.vvp
	$(IVERILOG) -g2012 -o $(BUILD)/sim/sequencer.vvp rtl/op_sequencer.sv tb/tb_op_sequencer.sv
	$(VVP) -n $(BUILD)/sim/sequencer.vvp
	$(IVERILOG) -g2012 -o $(BUILD)/sim/matvec_stream.vvp rtl/matvec_stream.sv tb/tb_matvec_stream.sv
	$(VVP) -n $(BUILD)/sim/matvec_stream.vvp
	@for dim in 5 6 7; do \
	  $(IVERILOG) -g2012 -Ptb_matvec_stream.IN_DIM=$$dim -Ptb_matvec_stream.VECTOR_PREFIX="\"$(BUILD)/vectors/mvs$$dim\"" -o $(BUILD)/sim/mvs$$dim.vvp rtl/matvec_stream.sv tb/tb_matvec_stream.sv && \
	  $(VVP) -n $(BUILD)/sim/mvs$$dim.vvp || exit 1; \
	done
	$(IVERILOG) -g2012 -o $(BUILD)/sim/transformer.vvp rtl/matvec_stream.sv rtl/rmsnorm_unit.sv rtl/attention_unit.sv rtl/argmax_unit.sv rtl/op_sequencer.sv rtl/transformer_top.sv tb/tb_transformer_top.sv
	$(VVP) -n $(BUILD)/sim/transformer.vvp
	$(IVERILOG) -g2012 -o $(BUILD)/sim/generate_ctrl.vvp rtl/generate_ctrl.sv tb/tb_generate_ctrl.sv
	$(VVP) -n $(BUILD)/sim/generate_ctrl.vvp
	@for cfg in "12 32 10 1" "5 7 5 8" "1 32 1 4" "16 32 16 4" "16 512 16 5" "12 32 10 3"; do \
	  set -- $$cfg; \
	  $(IVERILOG) -g2012 -Ptb_generate_ctrl.SEQ=$$1 -Ptb_generate_ctrl.VOCAB=$$2 -Ptb_generate_ctrl.PROMPT_DEPTH=$$3 -Ptb_generate_ctrl.BATCH=$$4 -o $(BUILD)/sim/generate_ctrl_$$1.vvp rtl/generate_ctrl.sv tb/tb_generate_ctrl.sv && \
	  $(VVP) -n $(BUILD)/sim/generate_ctrl_$$1.vvp || exit 1; \
	done
	$(IVERILOG) -g2012 -o $(BUILD)/sim/transformer_generate.vvp rtl/matvec_stream.sv rtl/rmsnorm_unit.sv rtl/attention_unit.sv rtl/argmax_unit.sv rtl/op_sequencer.sv rtl/transformer_top.sv rtl/generate_ctrl.sv rtl/transformer_generate_top.sv tb/tb_transformer_generate.sv
	$(VVP) -n $(BUILD)/sim/transformer_generate.vvp
	@for r in 2 4; do \
	  $(PYTHON) python/transformer_sim.py --model $(TF_MODEL) --prompt 1,7,3 --forwards 6 --context 16 \
	    --check-all-logits --rows $$r --simulator icarus --output $(BUILD)/demo/rows$$r || exit 1; \
	  $(PYTHON) python/transformer_sim.py --model $(TF_MODEL) --prompt 1,7,3 --forwards 6 --context 16 \
	    --check-all-logits --rows $$r --on-chip-loop --simulator icarus --output $(BUILD)/demo/rows_onchip$$r || exit 1; \
	done
	@for b in 2 3 4; do \
	  $(PYTHON) python/transformer_sim.py --model $(TF_MODEL) --prompt 1,7,3 --forwards 6 --context 16 \
	    --check-all-logits --rows 4 --batch $$b --on-chip-loop --simulator icarus --output $(BUILD)/demo/batch$$b || exit 1; \
	done
	@for b in 4 5; do \
	  $(PYTHON) python/transformer_sim.py --model $(TF_MODEL) --prompt 1,7,3,5,2,9,4,6,8 --forwards 11 --context 16 \
	    --check-all-logits --rows 4 --batch $$b --on-chip-loop --simulator icarus --output $(BUILD)/demo/batch9_$$b || exit 1; \
	done

# ---------------------------------------------------------------- Tiny GPT (TinyStories-260K)
# checkpoint + tokenizer + calibration/evaluation text (needs internet once)
gpt-data:
	mkdir -p checkpoints data/tinystories
	test -f checkpoints/stories260K.bin || curl -L -o checkpoints/stories260K.bin $(HF)/stories260K/stories260K.bin
	test -f checkpoints/tok512.bin || curl -L -o checkpoints/tok512.bin $(HF)/stories260K/tok512.bin
	test -f data/tinystories/valid.txt || curl -L -o data/tinystories/valid.txt https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt

# calibrate activation scales on TinyStories, export INT8 banks, report quality vs FP32
gpt-export:
	$(PYTHON) python/calibrate.py --checkpoint checkpoints/stories260K.bin --tokenizer checkpoints/tok512.bin \
	  --corpus data/tinystories/valid.txt --output $(BUILD)/gpt/stories260k --lanes $(GPT_LANES) \
	  --calib-stories 100 --eval-stories 50 --report results/gpt_quality_stories260k.json

# PyTorch FP32 vs INT8 golden model vs RTL, last two layers shown, text decoded
gpt-demo:
	$(PYTHON) python/gpt_demo.py --prompt "$(PROMPT)" --new-tokens $(NEW_TOKENS)

# 24 forward passes, every INT8 logit of every step checked against the golden model
gpt-test:
	$(PYTHON) python/transformer_sim.py --model $(BUILD)/gpt/stories260k/model.json --prompt 1,403,407,261,378 \
	  --forwards 24 --context 32 --check-all-logits --output $(BUILD)/gpt/test_run

# 4 output rows per matvec cycle (banks packed for it), host loop and on-chip loop, every logit checked.
# GPT_ROWS must be 1 or even and divide 64, 32, 172 and 512 (so 1, 2 or 4); the 64-lane export gives the
# cycle counts in docs/EFFICIENCY_GAINS.md (G11): make gpt-export GPT_LANES=64 first.
gpt-test-rows:
	$(PYTHON) python/transformer_sim.py --model $(BUILD)/gpt/stories260k/model.json --prompt 1,403,407,261,378 \
	  --forwards 24 --context 32 --check-all-logits --rows $(or $(filter-out 1,$(GPT_ROWS)),4) --output $(BUILD)/gpt/test_run_rows
	$(PYTHON) python/transformer_sim.py --model $(BUILD)/gpt/stories260k/model.json --prompt 1,403,407,261,378 \
	  --forwards 24 --context 32 --check-all-logits --rows $(or $(filter-out 1,$(GPT_ROWS)),4) --on-chip-loop --output $(BUILD)/gpt/test_run_rows_onchip

# same request with the token loop on chip (rtl/transformer_generate_top.sv): one start per
# request; every token and every logit checked, plus restart / EOS / rejected-request cases
gpt-test-onchip:
	$(PYTHON) python/transformer_sim.py --model $(BUILD)/gpt/stories260k/model.json --prompt 1,403,407,261,378 \
	  --forwards 24 --context 32 --check-all-logits --on-chip-loop --output $(BUILD)/gpt/test_run_onchip

# Prompt batching on top of 4 output rows: the 5-token prompt goes through the core as one batch
# (GPT_BATCH tokens per start, default 5); every remaining logit is checked. Needs --on-chip-loop.
gpt-test-batch:
	$(PYTHON) python/transformer_sim.py --model $(BUILD)/gpt/stories260k/model.json --prompt 1,403,407,261,378 \
	  --forwards 24 --context 32 --check-all-logits --rows 4 --batch $(or $(filter-out 1,$(GPT_BATCH)),5) \
	  --on-chip-loop --output $(BUILD)/gpt/test_run_batch

gpt-synth:
	$(PYTHON) python/synth.py --gpt

check: transformer
ifndef ACTUAL
	$(error pass the simulator token log as ACTUAL=path/to/hw_tokens.txt)
endif
	$(PYTHON) python/check.py --golden $(BUILD)/demo/golden_tokens.txt --actual $(ACTUAL)

clean:
	rm -rf $(BUILD)
