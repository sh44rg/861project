# Papers and research references used

Updated: 2026-10-31

This is the set of papers cited by the project design/report material or used
to motivate the optimization experiments. The links point to conference,
author, university, or arXiv copies. They provide design context; the project's
measurements are the results in this repository, not numbers copied from these
papers.

## Quantization

1. Benoit Jacob, Skirmantas Kligys, Bo Chen, Menglong Zhu, Matthew Tang,
   Andrew Howard, Hartwig Adam, and Dmitry Kalenichenko. “Quantization and
   Training of Neural Networks for Efficient Integer-Arithmetic-Only
   Inference.” CVPR 2018, pp. 2704–2713.
   [CVF paper page](https://openaccess.thecvf.com/content_cvpr_2018/html/Jacob_Quantization_and_Training_CVPR_2018_paper.html)
   · [PDF](https://openaccess.thecvf.com/content_cvpr_2018/papers/Jacob_Quantization_and_Training_CVPR_2018_paper.pdf)

   **How it informed this project:** integer-only inference and the design
   rationale for quantized weight/activation representations. Our CNN exporter
   uses INT8 and requantization. The project did not reproduce this paper's
   training method exactly; its own model/checkpoint accuracy is reported
   separately.

2. Kuan Wang, Zhijian Liu, Yujun Lin, Ji Lin, and Song Han. “HAQ:
   Hardware-Aware Automated Quantization With Mixed Precision.” CVPR 2019,
   pp. 8612–8620.
   [CVF paper page](https://openaccess.thecvf.com/content_CVPR_2019/html/Wang_HAQ_Hardware-Aware_Automated_Quantization_With_Mixed_Precision_CVPR_2019_paper.html)
   · [PDF](https://openaccess.thecvf.com/content_CVPR_2019/papers/Wang_HAQ_Hardware-Aware_Automated_Quantization_With_Mixed_Precision_CVPR_2019_paper.pdf)

   **How it informed this project:** motivation for W6/W4 and mixed-precision
   screens. These screens do not yet have corresponding CNN RTL arithmetic or
   mapped FPGA area/energy results.

## Structured and unstructured sparsity

3. Zhuang Liu, Jianguo Li, Zhiqiang Shen, Gao Huang, Shoumeng Yan, and
   Changshui Zhang. “Learning Efficient Convolutional Networks Through
   Network Slimming.” ICCV 2017, pp. 2736–2744.
   [CVF paper page](https://openaccess.thecvf.com/content_iccv_2017/html/Liu_Learning_Efficient_Convolutional_ICCV_2017_paper.html)
   · [PDF](https://openaccess.thecvf.com/content_ICCV_2017/papers/Liu_Learning_Efficient_Convolutional_ICCV_2017_paper.pdf)

   **How it informed this project:** BatchNorm-scale L1 regularization,
   channel removal, and compact-model fine-tuning in the small AlexNet conv2
   experiment. That run remains a software FP32 checkpoint and did not produce
   a verified FPGA gain.

4. Angshuman Parashar, Minsoo Rhu, Anurag Mukkara, Antonio Puglielli,
   Rangharajan Venkatesan, Brucek Khailany, Joel Emer, Stephen W. Keckler, and
   William J. Dally. “SCNN: An Accelerator for Compressed-sparse Convolutional
   Neural Networks.” ISCA 2017.
   [NVIDIA Research paper page](https://research.nvidia.com/publication/2017-06_scnn-accelerator-compressed-sparse-convolutional-neural-networks)
   · [arXiv](https://arxiv.org/abs/1708.04485)

   **How it informed this project:** the two-sided weight/activation zero
   skipping screen. Our RTL does not implement SCNN-style compressed storage,
   sparse routing, or zero skipping.

## Data reuse and accelerator dataflow

5. Yu-Hsin Chen, Joel Emer, and Vivienne Sze. “Eyeriss: A Spatial Architecture
   for Energy-Efficient Dataflow for Convolutional Neural Networks.” ISCA
   2016.
   [MIT author PDF](https://people.csail.mit.edu/emer/media/papers/2016.06.isca.eyeriss_architecture.pdf)
   · [MIT repository record](https://dspace.mit.edu/entities/publication/f6342515-2b7d-411c-a8ad-a9edb23dd394)

   **How it informed this project:** output-stationary/row-stationary data
   reuse discussion in the project design report and presentation. The actual
   RTL does not implement a full Eyeriss row-stationary processing-element
   array.

6. Yu-Hsin Chen, Tushar Krishna, Joel Emer, and Vivienne Sze. “Eyeriss v2: A
   Flexible Accelerator for Emerging Deep Neural Networks on Mobile Devices.”
   IEEE Journal on Emerging and Selected Topics in Circuits and Systems, 2019.
   [arXiv](https://arxiv.org/abs/1807.07928)
   · [IEEE Xplore](https://ieeexplore.ieee.org/document/8686088)

   **How it informed this project:** motivation for examining data layout and
   memory access/coalescing in the HWC read screen. No HWC RTL transformation
   or energy result is claimed.

## Model/checkpoint artifact (not a research paper)

The real Transformer checkpoint used for the one-token exercise is
TinyStories-260K from Karpathy's `tinyllamas` repository:
[repository](https://github.com/karpathy/tinyllamas). It has 5 layers, model
dimension 64, hidden dimension 172, 8 query heads, 4 KV heads, vocabulary 512,
and maximum sequence length 512. This is an artifact source, not a paper used
as evidence of model quality.

## Source files in this repository

- `docs/DESIGN.md` and `docs/REPORT_DRAFT.md`: Eyeriss/dataflow and integer
  inference references.
- `docs/EFFICIENCY_EXPERIMENTS.md` and `docs/EFFICIENCY_GAINS.md`: Network
  Slimming, HAQ, Eyeriss v2, and SCNN references.
- `python/structured_sparsity.py`: Network Slimming experiment code.
