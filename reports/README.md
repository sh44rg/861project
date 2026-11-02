# Efficiency project reports

Updated: 2026-11-02

- [`efficiency_performance.md`](efficiency_performance.md): model accuracy,
  file-size, cycle/latency, area, timing, power/energy, pruning, precision,
  sparsity, and Transformer results (including the on-chip generation loop).
- [`validation_status.md`](validation_status.md): what is complete, what
  remains to validate, and the evidence needed to close each open item.
- [`optimisation_inventory.md`](optimisation_inventory.md): optimizations
  used in the tested path versus experiments and ideas not yet realized in
  hardware.
- [`papers_used.md`](papers_used.md): papers that informed the design and
  experiments, with primary-source links and a note on how each was used.
- [`project_work_log.md`](project_work_log.md): detailed summary of model,
  compiler, RTL, synthesis, simulation, and experiment work (section 6a: the
  on-chip generation loop).
- [`vivado_2026-11-02/README.md`](vivado_2026-11-02/README.md): retained
  Vivado reports for the MLP timing retries and AlexNet synthesis attempt.
- [`device_benchmark_alexnet.json`](device_benchmark_alexnet.json): raw
  AlexNet CPU/CUDA/iGPU/dGPU latency and class-agreement measurements.

The reports distinguish measured simulator or Vivado results from estimates,
analytical screens, and work that remains incomplete. Vivado runs are boardless
and use virtual constraints; no physical U250 power/timing claim is made.
