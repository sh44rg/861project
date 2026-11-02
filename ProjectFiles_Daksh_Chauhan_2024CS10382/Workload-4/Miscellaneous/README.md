# TinyStories transformer

This workload contains the transformer model/reference/inference source, transformer RTL modules, and the top-level `tb_transformer_top.sv` testbench. `mem_examples/tiny_stories_demo` contains a bundled 64-bank INT8 initialization set, expected token/logit vectors, the hardware output trace, and `run_config.json`. The `.npz` weight archive, checkpoint, and tokenizer are omitted per the clarification; the `.mem` initialization files are the supporting HDL memory files.

## Run the bundled testbench

Source your Vivado installation settings and run from this workload folder:

```sh
source /path/to/Vivado/settings64.sh
python3 Miscellaneous/run_transformer_testbench.py
```

The testbench checks every prompt/generated token and all INT8 logits against the bundled expected vectors. The script saves `tb_transformer_top_sim.wdb` and `capture_wave.tcl` beside the memory example. The Python model definition and inference/export sources are in `Python Source codes/python/`; rerunning PyTorch inference or repacking the ROM requires the omitted checkpoint and trained INT8 weights.
