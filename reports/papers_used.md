# Papers found in Zen history and project work

History window reviewed: 2026-10-01 through 2026-11-05 (India time). Zen's
saved Places database was read after the browser was closed. Repeated abstract,
PDF, and publisher visits are combined into one paper entry. A history visit
shows that a page or PDF was opened; it cannot prove that the whole paper was
read.

## Papers opened during the project work

### Model architecture papers

These were opened together on October 17 while reviewing candidate model
architectures. AlexNet is the only one in this group implemented in the
project, as a CIFAR-10 adaptation.

| Paper | Seen in history | Project outcome |
|---|---|---|
| Alex Krizhevsky, Ilya Sutskever, and Geoffrey Hinton. [“ImageNet Classification with Deep Convolutional Neural Networks”](https://doi.org/10.1145/3065386). | Oct 17; ACM page and PDF | AlexNet adaptation implemented. |
| Karen Simonyan and Andrew Zisserman. [“Very Deep Convolutional Networks for Large-Scale Image Recognition” (VGG)](https://arxiv.org/abs/1409.1556). | Oct 17; abstract and PDF | Considered, not implemented. |
| Kaiming He, Xiangyu Zhang, Shaoqing Ren, and Jian Sun. [“Deep Residual Learning for Image Recognition” (ResNet)](https://arxiv.org/abs/1512.03385). | Oct 17; abstract and PDF | Considered, not implemented. |
| Andrew G. Howard et al. [“MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications”](https://arxiv.org/abs/1704.04861). | Oct 17; abstract and PDF | Depthwise-separable design/scaling considered, not implemented. |
| Mingxing Tan and Quoc V. Le. [“EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks”](https://arxiv.org/abs/1905.11946). | Oct 17; abstract and PDF | Considered, not implemented. |
| Zhuang Liu et al. [“A ConvNet for the 2020s” (ConvNeXt)](https://arxiv.org/abs/2201.03545). | Oct 17; abstract and PDF | Considered, not implemented. |

### FPGA, quantization, sparsity, and accelerator papers

| Paper | Seen in history | Project outcome |
|---|---|---|
| Zhuang Liu et al. [“Learning Efficient Convolutional Networks Through Network Slimming” (ICCV 2017)](https://openaccess.thecvf.com/content_iccv_2017/html/Liu_Learning_Efficient_Convolutional_ICCV_2017_paper.html). | Oct 31; PDF | Method actually tried: conv2 BatchNorm-scale regularization, channel pruning, and fine-tuning. Accuracy fell 2.84 percentage points; MACs fell 15.95% and weights 8.11%. Software-only FP32 result. |
| Tien-Ju Yang et al. [“NetAdapt: Platform-Aware Neural Network Adaptation for Mobile Applications” (ECCV 2018)](https://openaccess.thecvf.com/content_ECCV_2018/html/Tien-Ju_Yang_NetAdapt_Platform-Aware_Neural_ECCV_2018_paper.html). | Oct 31; PDF | Read as a candidate platform-aware pruning method; not implemented. |
| Kuan Wang et al. [“HAQ: Hardware-Aware Automated Quantization With Mixed Precision” (CVPR 2019)](https://openaccess.thecvf.com/content_CVPR_2019/html/Wang_HAQ_Hardware-Aware_Automated_Quantization_With_Mixed_Precision_CVPR_2019.html). | Oct 17 and Oct 31; abstract/PDF | Motivated W6/W4 screening. HAQ's automated search and hardware feedback were not implemented. |
| Yu-Hsin Chen et al. [“Eyeriss v2: A Flexible Accelerator for Emerging Deep Neural Networks on Mobile Devices”](https://arxiv.org/abs/1807.07928). | Oct 31; abstract/PDF | Motivated an HWC/spatial-major read-count screen; no corresponding RTL was implemented. |
| Angshuman Parashar et al. [“SCNN: An Accelerator for Compressed-sparse Convolutional Neural Networks”](https://arxiv.org/abs/1708.04485). | Oct 31; abstract | Sparse-execution screen only. Sparse storage/zero-skipping RTL was not implemented; weight-index overhead looked unfavorable for the current checkpoint. |
| Umuroglu et al. [“FINN-R: An End-to-End Deep-Learning Framework for Fast Exploration of Quantized Neural Networks”](https://arxiv.org/abs/1809.04570). | Oct 17 and Oct 31; ACM page/PDF and arXiv/PDF | Framework reference for quantized FPGA exploration; not adopted in this RTL flow. |
| Sharma et al. [“Bit Fusion: Bit-Level Dynamically Composable Architecture for Accelerating Deep Neural Networks”](https://arxiv.org/abs/1712.01507). | Oct 31; arXiv/PDF | Low-bit hardware architecture reference; not implemented. |
| “EQ-ViT: Algorithm-Hardware Co-Design for End-to-End Acceleration of Real-Time Vision Transformer Inference on Versal ACAP Architecture.” [IEEE DOI record](https://doi.org/10.1109/TCAD.2024.3443692). | Oct 17; publisher landing page | Read as a Transformer/Versal accelerator candidate; not reproduced. |
| “An Energy-Efficient FPGA-Based Transformer Accelerator for AIoT Consumer Electronics Using Dual-Side Diagonal Sparsity.” [IEEE record](https://ieeexplore.ieee.org/document/11500145/). | Oct 17; IEEE record/PDF | Sparse Transformer accelerator candidate; no method from it was implemented. |
| “FSDB: A Folded-Store Dynamic-Broaden Hybrid Compute-in-ROM/SRAM Architecture for Deploying Large-Scale DNNs On-Chip.” [IEEE record](https://ieeexplore.ieee.org/document/11539166/). | Oct 17; IEEE/Semantic Scholar, and reopened Nov 3 as an IEEE PDF | Memory-architecture reference; not implemented. |
| “EGO: Efficient Compression of Unstructured Sparse DNNs for Compute-in-Memory Based on Graph Minimum-Cost Matching Optimization.” [IEEE record](https://ieeexplore.ieee.org/document/11539370/). | Oct 17; IEEE record/PDF | Sparse compression/CIM candidate; not implemented in this FPGA project. |
| “Exploring the Potential of Low-Bit Training of Convolutional Neural Networks.” [IEEE record](https://ieeexplore.ieee.org/document/9714504/), [DOI](https://doi.org/10.1109/TCAD.2022.3151820). | Oct 17 and Oct 28; IEEE PDF | Low-bit training reference. Our W6/W4 screen did not reproduce its training method or produce low-bit RTL. |
| “Conflict-Free Block Pipelining for FPGA-Accelerated Stochastic Simulated Bifurcation on Dense Ising Models.” [IEEE record](https://ieeexplore.ieee.org/document/11363908/). | Oct 23; IEEE record/PDF | Appears in the same history window, but concerns Ising-model optimization rather than this CNN/Transformer inference project; no project implementation. |
| Safa Mohammed Sali, Mahmoud Meribout, and Ashiyana Abdul Majeed. “Real-Time FPGA-Based Transformers & VLMs for Vision Tasks: SOTA Designs and Optimizations.” [ResearchGate record](https://www.researchgate.net/publication/395270787_Real_Time_FPGA_Based_Transformers_VLMs_for_Vision_Tasks_SOTA_Designs_and_Optimizations). | Oct 17; record and downloaded PDF | Review/background reference; no particular design from it was reproduced. [Local PDF](</home/meesa/Desktop/Assignments/Sem5/COL861/Project/Reseach Papers/Real_Time_FPGA_Based_Transformers_VLMs_for_Vision_.pdf>). |

## Papers cited by earlier project reports but not found as Zen visits in this window

These are still relevant to the project record, but I did not find a matching
October/November Zen history entry for them:

- Benoit Jacob et al., [“Quantization and Training of Neural Networks for
  Efficient Integer-Arithmetic-Only Inference” (CVPR 2018)](https://openaccess.thecvf.com/content_cvpr_2018/html/Jacob_Quantization_and_Training_CVPR_2018_paper.html).
- Yu-Hsin Chen, Joel Emer, and Vivienne Sze, [“Eyeriss: A Spatial Architecture
  for Energy-Efficient Dataflow for Convolutional Neural Networks” (ISCA
  2016)](https://people.csail.mit.edu/emer/media/papers/2016.06.isca.eyeriss_architecture.pdf).

## Not papers

- `Research_papers.pdf` in the project parent is course material on research
  venues and how to read papers.
- The TinyStories-260K Transformer checkpoint came from Karpathy's
  `tinyllamas` repository; that is a model artifact, not a paper.
