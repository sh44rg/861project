PYTHON ?= python3
IVERILOG ?= iverilog
VVP ?= vvp
BUILD := build
MODEL := $(BUILD)/demo/model.json

.PHONY: all setup demo test test-py test-rtl test-cnn test-alexnet sim-cnn sim-alexnet check clean

all: demo test

setup:
	$(PYTHON) -m pip install -r requirements.txt

demo:
	$(PYTHON) python/export.py --demo --output $(BUILD)/demo --lanes 4
	$(PYTHON) python/ref_int.py --model $(MODEL) --tokens 1,7,3 --new-tokens 4
	$(PYTHON) python/gen_vectors.py --output $(BUILD)/vectors --lanes 4
	$(PYTHON) python/pack_transformer.py --model $(MODEL) --tokens 1,7,3 --forwards 6

test: test-py test-rtl test-cnn test-alexnet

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
	$(IVERILOG) -g2012 -o $(BUILD)/sim/matvec_stream.vvp rtl/matvec_stream.sv tb/tb_matvec_stream.sv
	$(VVP) $(BUILD)/sim/matvec_stream.vvp
	$(IVERILOG) -g2012 -o $(BUILD)/sim/transformer.vvp rtl/matvec_stream.sv rtl/rope_stream.sv rtl/rmsnorm_unit.sv rtl/attention_unit.sv rtl/argmax_unit.sv rtl/op_sequencer.sv rtl/transformer_top.sv tb/tb_transformer_top.sv
	$(VVP) $(BUILD)/sim/transformer.vvp

CNN_RTL := rtl/requant_relu.sv rtl/conv_engine.sv rtl/pool_engine.sv rtl/fc_engine.sv rtl/cnn_top.sv

$(BUILD)/cnn/expected_logits.mem: models/cnn/quantized.npz python/cnn_export.py python/cnn_model.py
	$(PYTHON) python/cnn_export.py --model models/cnn/quantized.npz --output $(BUILD)/cnn

test-cnn: | $(BUILD)/sim
	$(PYTHON) python/cnn_export.py --model models/cnn/quantized.npz --output $(BUILD)/cnn
	$(PYTHON) python/cnn_export.py --units $(BUILD)/vectors
	$(IVERILOG) -g2012 -o $(BUILD)/sim/pool.vvp rtl/pool_engine.sv tb/tb_pool_engine.sv
	$(VVP) $(BUILD)/sim/pool.vvp
	$(IVERILOG) -g2012 -Ptb_pool_engine.LANES=4 -o $(BUILD)/sim/pool4.vvp rtl/pool_engine.sv tb/tb_pool_engine.sv
	$(VVP) $(BUILD)/sim/pool4.vvp
	$(IVERILOG) -g2012 -o $(BUILD)/sim/conv1.vvp rtl/requant_relu.sv rtl/conv_engine.sv tb/tb_conv_engine.sv
	$(VVP) $(BUILD)/sim/conv1.vvp
	$(IVERILOG) -g2012 -Ptb_conv_engine.PARALLEL=3 -o $(BUILD)/sim/conv3.vvp rtl/requant_relu.sv rtl/conv_engine.sv tb/tb_conv_engine.sv
	$(VVP) $(BUILD)/sim/conv3.vvp
	$(IVERILOG) -g2012 -o $(BUILD)/sim/fc.vvp rtl/requant_relu.sv rtl/fc_engine.sv tb/tb_fc_engine.sv
	$(VVP) $(BUILD)/sim/fc.vvp
	$(IVERILOG) -g2012 -Ptb_fc_engine.PARALLEL=4 -o $(BUILD)/sim/fc4.vvp rtl/requant_relu.sv rtl/fc_engine.sv tb/tb_fc_engine.sv
	$(VVP) $(BUILD)/sim/fc4.vvp
	$(IVERILOG) -g2012 -Ptb_cnn_top.PARALLEL=1 -o $(BUILD)/sim/cnn.vvp $(CNN_RTL) tb/tb_cnn_top.sv
	$(VVP) $(BUILD)/sim/cnn.vvp
	$(IVERILOG) -g2012 -Ptb_cnn_top.PARALLEL=3 -o $(BUILD)/sim/cnn3.vvp $(CNN_RTL) tb/tb_cnn_top.sv
	$(VVP) $(BUILD)/sim/cnn3.vvp
	$(IVERILOG) -g2012 -Ptb_fc_engine.PARALLEL=16 -o $(BUILD)/sim/fc16.vvp rtl/requant_relu.sv rtl/fc_engine.sv tb/tb_fc_engine.sv
	$(VVP) $(BUILD)/sim/fc16.vvp
	$(IVERILOG) -g2012 -Ptb_cnn_top.PARALLEL=121 -Ptb_cnn_top.FC_PARALLEL=16 -Ptb_cnn_top.POOL_LANES=9 -o $(BUILD)/sim/cnn_opt.vvp $(CNN_RTL) tb/tb_cnn_top.sv
	$(VVP) $(BUILD)/sim/cnn_opt.vvp

sim-cnn: $(BUILD)/cnn/expected_logits.mem | $(BUILD)/sim
	$(IVERILOG) -g2012 -Ptb_cnn_top.PARALLEL=121 -Ptb_cnn_top.FC_PARALLEL=16 -Ptb_cnn_top.POOL_LANES=9 -o $(BUILD)/sim/cnn.vvp $(CNN_RTL) tb/tb_cnn_top.sv
	$(VVP) $(BUILD)/sim/cnn.vvp

ALEX_RTL := rtl/requant_relu.sv rtl/conv_engine.sv rtl/pool_engine.sv rtl/fc_engine.sv rtl/alexnet_top.sv

test-alexnet: | $(BUILD)/sim
	$(PYTHON) python/alexnet_export.py --units $(BUILD)/vectors
	$(IVERILOG) -g2012 -o $(BUILD)/sim/pool3.vvp rtl/pool_engine.sv tb/tb_pool_k3.sv
	$(VVP) $(BUILD)/sim/pool3.vvp
	$(IVERILOG) -g2012 -Ptb_pool_k3.LANES=9 -o $(BUILD)/sim/pool9.vvp rtl/pool_engine.sv tb/tb_pool_k3.sv
	$(VVP) $(BUILD)/sim/pool9.vvp
	$(IVERILOG) -g2012 -o $(BUILD)/sim/conv_stride.vvp rtl/requant_relu.sv rtl/conv_engine.sv tb/tb_conv_stride.sv
	$(VVP) $(BUILD)/sim/conv_stride.vvp
	$(IVERILOG) -g2012 -Ptb_conv_stride.PARALLEL=3 -o $(BUILD)/sim/conv_stride3.vvp rtl/requant_relu.sv rtl/conv_engine.sv tb/tb_conv_stride.sv
	$(VVP) $(BUILD)/sim/conv_stride3.vvp
	$(IVERILOG) -g2012 -Ptb_conv_stride.PARALLEL=121 -o $(BUILD)/sim/conv_stride121.vvp rtl/requant_relu.sv rtl/conv_engine.sv tb/tb_conv_stride.sv
	$(VVP) $(BUILD)/sim/conv_stride121.vvp
	$(PYTHON) python/alexnet_export.py --model models/alexnet/quantized.npz --output $(BUILD)/alexnet
	$(IVERILOG) -g2012 -Ptb_alexnet_top.PARALLEL=1 -o $(BUILD)/sim/alexnet.vvp $(ALEX_RTL) tb/tb_alexnet_top.sv
	$(VVP) $(BUILD)/sim/alexnet.vvp
	$(IVERILOG) -g2012 -Ptb_alexnet_top.PARALLEL=3 -o $(BUILD)/sim/alexnet3.vvp $(ALEX_RTL) tb/tb_alexnet_top.sv
	$(VVP) $(BUILD)/sim/alexnet3.vvp
	$(IVERILOG) -g2012 -Ptb_alexnet_top.PARALLEL=121 -Ptb_alexnet_top.FC_PARALLEL=16 -Ptb_alexnet_top.POOL_LANES=9 -o $(BUILD)/sim/alexnet_opt.vvp $(ALEX_RTL) tb/tb_alexnet_top.sv
	$(VVP) $(BUILD)/sim/alexnet_opt.vvp

sim-alexnet: | $(BUILD)/sim
	$(PYTHON) python/alexnet_export.py --model models/alexnet/quantized.npz --output $(BUILD)/alexnet
	$(IVERILOG) -g2012 -Ptb_alexnet_top.PARALLEL=121 -Ptb_alexnet_top.FC_PARALLEL=16 -Ptb_alexnet_top.POOL_LANES=9 -o $(BUILD)/sim/alexnet.vvp $(ALEX_RTL) tb/tb_alexnet_top.sv
	$(VVP) $(BUILD)/sim/alexnet.vvp

check: demo
ifndef ACTUAL
	$(error pass the simulator token log as ACTUAL=path/to/hw_tokens.txt)
endif
	$(PYTHON) python/check.py \
	  --golden $(BUILD)/demo/golden_tokens.txt \
	  --actual $(ACTUAL)

clean:
	rm -rf $(BUILD)
