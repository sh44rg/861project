PYTHON ?= python3
IVERILOG ?= iverilog
VVP ?= vvp
BUILD := build
MODEL := $(BUILD)/demo/model.json

.PHONY: all setup demo test test-py test-rtl check clean

all: demo test

setup:
	$(PYTHON) -m pip install -r requirements.txt

demo:
	$(PYTHON) python/export.py --demo --output $(BUILD)/demo --lanes 4
	$(PYTHON) python/ref_int.py --model $(MODEL) --tokens 1,7,3 --new-tokens 4
	$(PYTHON) python/gen_vectors.py --output $(BUILD)/vectors --lanes 4

test: test-py test-rtl

test-py: demo
	$(PYTHON) -m unittest discover -s tests -v

$(BUILD)/sim:
	mkdir -p $@

test-rtl: demo | $(BUILD)/sim
	$(IVERILOG) -g2012 -o $(BUILD)/sim/matvec.vvp rtl/matvec_engine.sv tb/tb_matvec_engine.sv
	$(VVP) $(BUILD)/sim/matvec.vvp
	$(IVERILOG) -g2012 -o $(BUILD)/sim/rmsnorm.vvp rtl/rmsnorm_unit.sv tb/tb_rmsnorm_unit.sv
	$(VVP) $(BUILD)/sim/rmsnorm.vvp
	$(IVERILOG) -g2012 -o $(BUILD)/sim/rope.vvp rtl/rope_unit.sv tb/tb_rope_unit.sv
	$(VVP) $(BUILD)/sim/rope.vvp
	$(IVERILOG) -g2012 -o $(BUILD)/sim/argmax.vvp rtl/argmax_unit.sv tb/tb_argmax_unit.sv
	$(VVP) $(BUILD)/sim/argmax.vvp
	$(IVERILOG) -g2012 -o $(BUILD)/sim/attention.vvp rtl/attention_unit.sv tb/tb_attention_unit.sv
	$(VVP) $(BUILD)/sim/attention.vvp
	$(IVERILOG) -g2012 -o $(BUILD)/sim/sequencer.vvp rtl/op_sequencer.sv tb/tb_op_sequencer.sv
	$(VVP) $(BUILD)/sim/sequencer.vvp

check: demo
ifndef ACTUAL
	$(error pass the simulator token log as ACTUAL=path/to/hw_tokens.txt)
endif
	$(PYTHON) python/check.py \
	  --golden $(BUILD)/demo/golden_tokens.txt \
	  --actual $(ACTUAL)

clean:
	rm -rf $(BUILD)
