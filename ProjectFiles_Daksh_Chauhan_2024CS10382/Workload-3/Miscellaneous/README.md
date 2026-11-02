# AlexNet / CIFAR-10

This workload includes the inference/model source, the accelerator RTL and its only top-level testbench (`tb_cnn_accel.sv`). The compiled memory example is test image 0 at L=32, P=32; `reference.json` records the expected class and layer outputs. No training files or trained `.pt`/`.npz` archives are included, following the clarification.

## Run the top-level HDL testbench

From this workload folder, run `python3 Miscellaneous/run_testbench.py` for Icarus Verilog. With Vivado installed and initialized, use `python3 Miscellaneous/run_testbench.py --sim xsim`; that run saves a `.wdb` waveform and the final layer output files beside the memory example.

The supplied Python model/inference sources are in `Python Source codes/python/`. Running Python inference from scratch needs the corresponding trained checkpoint and dataset, which are intentionally not part of this source-only submission.
