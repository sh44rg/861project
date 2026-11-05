# What changed

No existing model implementation, RTL, testbench, checkpoint, or exported GPT model was changed during this audit. The source-freeze check covers 90 existing files in `rtl/`, `python/`, `scripts/`, and `tb/`; tracked source differences and eight checkpoint/export hashes were also checked.

Before the instruction to freeze source files, the audit added these experiment runners:

- `python/claims_report.py`: prepares and runs the synthesis matrix.
- `python/claims_verify.py`: behavioral model and accuracy checks.
- `python/claims_regress.py`: image and random-layer regressions.
- `python/claims_postsim.py`: functional simulation of synthesized CNN netlists.
- `python/claims_summarize.py`: report tables and claim index.
- `python/claims_fullmodels.py`: whole-model execution queue.
- `scripts/claims_synth.tcl`: native Vivado synthesis/report export.

These files are additions, not changes to the model implementation. They have also been left unchanged since the source-freeze instruction. Later scheduling and PDF editing use temporary files outside the repository's source directories.

The requested presentation change is `Files/slides-1.pdf`; its original is preserved as `slides-1.original.pdf` in this directory. Reports, generated test artifacts and build outputs are separate from the source implementation. PDF editing required installing PyMuPDF and ReportLab in the existing virtual environment; no dependency manifest was changed.

The working tree already showed `slides.pdf` deleted and `slides-1.pdf` added when this continuation began. That pre-existing rename/replacement was not performed by the audit.
