# ITC-OVAD: An Image-Text Collaborative Strategy for Open-Vocabulary Aerial Detection

<p align="center">
  <i>
    Guoting Wei<sup>1,4*</sup>, Xia Yuan<sup>1*</sup>, Yu Liu<sup>3*</sup>, Zhenhao Shang<sup>2</sup>, Xizhe Xue<sup>2</sup>, Peng Wang<sup>2</sup>,  Kelu Yao<sup>3</sup> <br>
    Chunxia Zhao<sup>1</sup>, Haokui Zhang<sup>2,4†</sup>, Rong Xiao<sup>4</sup>
  </i>
</p>

<p align="center">
  <sup>*</sup>Equal Contribution &nbsp;&nbsp;&nbsp; <sup>†</sup>Corresponding Author
</p>

<p align="center">
  <a href="https://doi.org/10.1109/TGRS.2026.3736036"><img alt="Paper IEEE TGRS" src="https://img.shields.io/badge/IEEE%20TGRS-10.1109%2FTGRS.2026.3736036-00629B.svg"></a>
  <a href="https://huggingface.co/Guoting/ITC-OVAD"><img alt="HF Weights" src="https://img.shields.io/badge/Weights-ITC--OVAD-yellow?logo=huggingface&logoColor=white"></a>
  <a href="https://huggingface.co/datasets/Guoting/ITC-OVAD-eval"><img alt="HF Dataset" src="https://img.shields.io/badge/Dataset-ITC--OVAD--eval-yellow?logo=huggingface&logoColor=white"></a>
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/License-Apache%202.0-blue.svg"></a>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white">
</p>

<p align="center">
  <img src="./assets/teaser_fps_vs_map.png" alt="ITC-OVAD: accuracy vs. speed" width="920"/>
</p>

---

### 🏢 Affiliations

- <sup>1</sup> Nanjing University of Science and Technology
- <sup>2</sup> Northwestern Polytechnical University
- <sup>3</sup> Zhejiang Lab
- <sup>4</sup> Intellifusion Inc. 


---

## 📝 **TODO**:

- ✅ Inference code & demo
- ✅ Evaluation code (reproduce the metrics)
- ✅ Pretrained model weights
- ✅ Training code


---

## 🚀 Quick Start

```bash
# 1. install (Python 3.10, torch 2.0.x + torchvision 0.15.x, CUDA recommended)
pip install -r requirements.txt

# 2. run open-vocabulary detection on an image
python demo.py \
    --resume weights/itc_ovad_dior_dota.pth \
    --image  path/to/aerial.jpg \
    --class-names "airplane,ship,storage tank,harbor,bridge,vehicle" \
    --output result.jpg

# or load a ready-made class list (JSON: [["cls1"], ["cls2"], ...])
python demo.py -r weights/itc_ovad_dior_dota.pth -i path/to/aerial.jpg \
    --vocab class_text_dict/eval_detail_v1.5/DIOR_GZSD.json
```

### Released Weights

The checkpoints are hosted on the Hugging Face Hub at [**Guoting/ITC-OVAD**](https://huggingface.co/Guoting/ITC-OVAD). Download them into `weights/`:

```bash
hf download Guoting/ITC-OVAD --local-dir weights
# (older huggingface_hub: huggingface-cli download Guoting/ITC-OVAD --local-dir weights)
```

| File | Task | Recommended for | Reported (single ckpt) |
|---|---|---|---|
| `itc_ovad_dior_dota.pth` | Zero-shot | DIOR / DOTA | DIOR 15.1 · DOTA 11.8 (AP₅₀) |
| `itc_ovad_xview.pth` | Zero-shot | xView | 13.2 (AP₅₀) |
| `itc_ovad_lae1m.pth` | Open-vocabulary | DIOR / DOTA-v2.0 / LAE-80C | DIOR 88.2 AP₅₀ · DOTA-v2.0 54.4 mAP · LAE-80C 22.6 mAP |

> **Note.** The weights released here were **independently re-trained on a public machine** and achieve performance comparable to that reported in the paper. The original checkpoints used in the paper were trained on an internal corporate network and are not readily available. All three checkpoints can be re-trained with the code in this repository — see [Training](#training).

### Reproduce the Metrics

The validation sets (processed/cropped derivatives, see [DATASETS.md](DATASETS.md)) are hosted at [**Guoting/ITC-OVAD-eval**](https://huggingface.co/datasets/Guoting/ITC-OVAD-eval). Accept the one-click non-commercial academic use agreement on the dataset page, sign in, and download them into `datasets/`:

```bash
hf auth login
hf download Guoting/ITC-OVAD-eval --repo-type dataset --local-dir datasets
```

The layout matches the paths in `configs/itc-ovad/eval.yml`:

```
datasets/
├── DIOR/val/{images, labelXML}
├── DOTA/val/{images, labelXML}
├── xView/val/{images, labelXML}
└── annotations/   # COCO-format ground truth (*_GZSD / *_ZSD .json)
```

Then evaluate (per-split AP50 Base/Novel/HM and Recall are printed):

```bash
# DIOR & DOTA splits
python eval.py -c configs/itc-ovad/eval.yml -r weights/itc_ovad_dior_dota.pth
# xView split
python eval.py -c configs/itc-ovad/eval.yml -r weights/itc_ovad_xview.pth
```

`eval.yml` evaluates six sub-sets in order — DIOR-GZSD, DIOR-ZSD, DOTA-GZSD, DOTA-ZSD, xView-GZSD, xView-ZSD. Read the DIOR/DOTA rows from the first run and the xView rows from the second.

#### Open-Vocabulary (LAE-1M) evaluation

The LAE-1M / LAE-80C benchmark is **not redistributed here** — download it from the official [LAE-DINO release](https://github.com/jaychempan/LAE-DINO) ([🤗 HF](https://huggingface.co/jaychempan/LAE-DINO)), keep its original layout under `datasets/LAE-1M/`, and convert the COCO category ids to the 0-indexed `*_remap.json` files used by ITC-OVAD:

```bash
python scripts/remap_lae1m_category_id.py --lae-root datasets/LAE-1M
```

```
datasets/LAE-1M/
├── LAE-80C/          {images, LAE-80C-benchmark-remap.json}
├── LAE-FOD/DOTAv2/   {images, DOTAv2_val_remap.json, ...}
└── LAE-FOD/DIOR/     {images, DIOR_val_remap.json, ...}
```

Then evaluate (per-category and binned mAP / AP₅₀ / Recall₅₀ are printed for LAE-80C, DOTA-v2.0 and DIOR):

```bash
python eval.py -c configs/itc-ovad/eval_lae1m.yml -r weights/itc_ovad_lae1m.pth
```

> `demo.py` uses the zero-shot model config by default; for the LAE-1M checkpoint pass `-c configs/itc-ovad/eval_lae1m.yml`.


---

<a id="training"></a>

## 🏋️ Training

### 1. Initialization weights

The hybrid encoder and decoder are initialized from RT-DETR-R50vd (Objects365); the image and text encoders from OpenAI CLIP-RN50 (downloaded automatically by `open_clip` when `-l` is passed).

```bash
wget -P weights https://github.com/lyuwenyu/storage/releases/download/v0.1/rtdetr_r50vd_1x_objects365_from_paddle.pth
```

### 2. Data

**Zero-shot.** The processed (tiled, novel-class-filtered) training images and the COCO-format training annotations (`annotations/*_Train*.json`) are in the same Hugging Face dataset as the validation data ([**Guoting/ITC-OVAD-eval**](https://huggingface.co/datasets/Guoting/ITC-OVAD-eval)). After accepting the academic-use agreement on the dataset page:

```bash
hf auth login
hf download Guoting/ITC-OVAD-eval --repo-type dataset --local-dir datasets
```

```
datasets/
├── DIOR/{train,val}/images
├── DOTA/{train/{images,images_part2}, val/images}   # sharded for HF's 10k-file/dir limit; loaded automatically
├── xView/{train,val}/images
└── annotations/   # DIOR_Train.json, DOTA_Train_v1.5.json, xView_Train.json, *_GZSD / *_ZSD .json
```

The class vocabularies (base classes for training, base + novel for evaluation) are in `class_text_dict/eval_detail_v1.5/`.

**Open-vocabulary.** Download LAE-1M (LAE-FOD + LAE-COD) and LAE-80C from the [LAE-DINO release](https://github.com/jaychempan/LAE-DINO) into `datasets/LAE-1M/` (original layout) and run `python scripts/remap_lae1m_category_id.py --lae-root datasets/LAE-1M` (see above). The training subsets and annotation files are listed in `configs/itc-ovad/dataset/lae1m.yml`.

### 3. Train

```bash
# zero-shot: DIOR / DOTA / xView (4 GPUs)
torchrun --nproc_per_node=4 train.py -c configs/itc-ovad/train_zsd.yml \
    -t weights/rtdetr_r50vd_1x_objects365_from_paddle.pth -l

# open-vocabulary: LAE-1M (8 GPUs)
torchrun --nproc_per_node=8 train.py -c configs/itc-ovad/train_lae1m.yml \
    -t weights/rtdetr_r50vd_1x_objects365_from_paddle.pth -l
```

- `-t` loads the RT-DETR weights (missing / shape-mismatched keys are skipped), `-l` replaces the backbone with CLIP-RN50 weights.
- Checkpoints are written to `output_dir` every epoch (`checkpoint.pth` + `checkpointXXXX.pth`); the validation sets in the config are evaluated every `eval_epoch_interval` (default 5) epochs. Override the output directory with `-o`.
- Resume an interrupted run with `-r output/.../checkpoint.pth` (instead of `-t`).
- The per-GPU batch size is set in `configs/itc-ovad/dataset/*.yml`; keep the total batch (8 for zero-shot, 32 for LAE-1M) when using a different number of GPUs.

### 4. Evaluate a trained checkpoint

`eval.py` / `demo.py` accept training checkpoints directly and use their EMA weights (the same weights as the released files):

```bash
python eval.py -c configs/itc-ovad/eval.yml       -r output/itc_ovad_zsd/checkpoint0035.pth
python eval.py -c configs/itc-ovad/eval_lae1m.yml -r output/itc_ovad_lae1m/checkpoint0079.pth
```

Released-weight files only keep the EMA model; to export one from a training checkpoint:

```bash
python -c "import torch; c=torch.load('output/itc_ovad_zsd/checkpoint0035.pth', map_location='cpu'); torch.save({'model': c['ema']['module']}, 'weights/my_itc_ovad.pth')"
```


---

## 🔍 Abstract

Aerial object detection plays a crucial role in numerous applications. However, most existing methods focus on detecting predefined object categories, limiting their applicability in real-world open scenarios. In this paper, we extend aerial object detection to open scenarios through image-text collaboration and propose ITC-OVAD, an end-to-end open-vocabulary detector for aerial imagery.
Specifically, we first introduce an image-to-text alignment loss to replace the conventional category regression loss, thereby eliminating category constraints.
Next, we propose a lightweight image–text collaboration strategy with bidirectional modulation between visual and textual modalities. Specifically, this strategy comprises three modules: Text-Guided Feature Enhancement (TG-FE) and Visual-Guided Text Refinement (VG-TR) in the encoder, and Text-Guided Query Enhancement (TG-QE) in the decoder, which together enrich visual features with class semantics and refine class embeddings with visual context, improving detection accuracy without incurring significant computational overhead.
Extensive experiments demonstrate that ITC-OVAD consistently outperforms existing state-of-the-art methods across open-vocabulary, zero-shot, and traditional closed-set detection tasks. For instance, on the open-vocabulary aerial detection benchmarks DIOR, DOTA-v2.0, and LAE-80C, ITC-OVAD achieves 87.7 AP₅₀, 53.8 mAP, and 23.7 mAP, respectively, surpassing the previous state-of-the-art (LAE-DINO) by 2.2, 7.0, and 3.5 points. Meanwhile, ITC-OVAD achieves real-time inference at 34 FPS on an RTX 4090 GPU, approximately three times faster than LAE-DINO (10 FPS).

<p align="center">
  <img src="./assets/architecture.png" alt="ITC-OVAD architecture" width="880"/><br>
  <sub>Overview of ITC-OVAD. An image-to-text alignment objective replaces category regression to lift the closed-set constraint, and a lightweight image–text collaboration — TG-FE &amp; VG-TR in the encoder, TG-QE in the decoder — bidirectionally enriches visual features with class semantics and refines class embeddings with visual context.</sub>
</p>

---

## ✨ Highlights

- 🏷️ **Open-vocabulary detection** enabled by an image-to-text alignment loss.
- 🔁 **Image–text collaboration** with bidirectional modulation via three lightweight modules (TG-FE, VG-TR, TG-QE).
- ⚡ **Real-time inference**: 34 FPS on RTX 4090.
- 📈 **SOTA performance** across Open-Vocabulary Aerial Detection, Zero-Shot Detection, and Closed-set Detection tasks.

---

## 📊 Results

### Qualitative Results

Open-vocabulary detection across DIOR / DOTA / xView:

<p align="center">
  <img src="./assets/showcase/showcase_1.jpg" alt="ITC-OVAD qualitative results 1" width="900"/>
</p>
<p align="center">
  <img src="./assets/showcase/showcase_2.jpg" alt="ITC-OVAD qualitative results 2" width="900"/>
</p>

Zero-shot detection of **novel** categories (basketball court, ground-track field, helicopter, barge):

<p align="center">
  <img src="./assets/showcase/novel_detections.jpg" alt="ITC-OVAD novel-class detections" width="640"/>
</p>

### 1. Open-Vocabulary Aerial Detection

<p align="center">
  <img src="./assets/Table1.png" alt="Open-Vocabulary Detection Table" width="1000"/>
</p>

### 2. Zero-shot Aerial Detection

<p align="center">
  <img src="./assets/Table2.png" alt="xView Zero-Shot Table" width="1000"/>
</p>

<p align="center">
  <img src="./assets/Table3.png" alt="DIOR and DOTA GZSD/ZSD Table" width="1000"/>
</p>

### 3. Closed-Set Aerial Detection

<p align="center">
  <img src="./assets/Table45.png" alt="VisDrone Table" width="800"/>
</p>


---

## 📦 Datasets

ITC-OVAD is trained and evaluated on the datasets below. The processed DIOR / DOTA / xView data for the zero-shot setting are released on Hugging Face (see [Reproduce the Metrics](#reproduce-the-metrics) and [Training](#training)); LAE-1M / LAE-80C are available from the [LAE-DINO release](https://github.com/jaychempan/LAE-DINO).

### 1. Open-Vocabulary Aerial Detection
- **Training**: LAE-1M
- **Evaluation**: DIOR, DOTA-v2.0, LAE-80C

### 2. Zero-Shot Aerial Detection
- Training: DIOR, DOTA, xView Base data
- GZSD & ZSD evaluation: DIOR, DOTA, xView (Base/novel split)

### 3. Closed-Set Aerial Detection
- VisDrone, UAVDT

> **Data sources & licensing.** The images provided for training and reproducing the
> metrics are **processed (cropped/tiled) derivatives** of DIOR, DOTA and xView,
> released here for research reproducibility only. They are not the original
> imagery — please follow each dataset's original license (xView is **CC BY-NC-SA
> 4.0, non-commercial**; DOTA is **academic-use only**). See [DATASETS.md](DATASETS.md)
> for full attribution and terms.

---

## 📖 Citation

If you find ITC-OVAD helpful for your research, please consider citing our paper:

```bibtex
@article{wei2026itcovad,
  author  = {Wei, Guoting and Yuan, Xia and Liu, Yu and Shang, Zhenhao and Xue, Xizhe and Wang, Peng and Yao, Kelu and Zhao, Chunxia and Zhang, Haokui and Xiao, Rong},
  journal = {IEEE Transactions on Geoscience and Remote Sensing},
  title   = {{ITC-OVAD}: An Image--Text Collaborative Strategy for Open-Vocabulary Aerial Detection},
  year    = {2026},
  volume  = {64},
  pages   = {5645314},
  doi     = {10.1109/TGRS.2026.3736036}
}
```

---

## 📄 License

The **code** in this repository is released under the [Apache-2.0 License](LICENSE). The released **validation data** are processed derivatives of DIOR, DOTA and xView and remain under their original licenses (xView: CC BY-NC-SA 4.0, non-commercial; DOTA / DIOR: academic use only) — see [DATASETS.md](DATASETS.md).

---

## 🤝 Contact

- 📧 Guoting Wei (weiguoting@njust.edu.cn)
- 📧 Haokui Zhang (hkzhang@nwpu.edu.cn)

---
