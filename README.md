# CM²

**[Learning Paired Image–Text Modes for Multimodal Dataset Distillation](https://arxiv.org/abs/2612.38161)**

Sahar Rahimi Malakshan, Mohammad Saeed Ebrahimi Saadabadi, Ali Dabouei, Nasser Nasrabadi, Jeremy M. Dawson

[![arXiv](https://img.shields.io/badge/arXiv-2612.38161-b31b1b.svg)](https://arxiv.org/abs/2612.38161)

Distill an image–text dataset down to K pairs by learning the **modes** of a frozen
vision–language embedding space, with the two modalities tied to a shared index
during optimization rather than matched afterwards.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/overview_dark.gif">
    <img src="assets/overview_light.gif" width="900" alt="The four steps of CM²: embed pairs with a frozen CLIP, learn K paired modes by swapped prediction, anchor each mode to its samples, decode each mode pair into a distilled image–caption pair.">
  </picture>
</p>

> **Dataset Condensation Atlas.** I also maintain the
> [Dataset Condensation Atlas](https://saharr1372.github.io/dc-atlas/), a living,
> citation-checked map of dataset condensation research. It groups more than 300 papers
> by method family, setting and design choice, and is updated every week. If you work in
> this area, it is a quick way to find related methods and where they stand.

---

## What it does

```
image–text pairs  ->  frozen CLIP  ->  filter (D_rho)  ->  learn K paired modes
                                                                    |
                          K distilled pairs  <-  unCLIP + caption retrieval
```

The generator is never fine-tuned and no synthetic pixels are optimized, so
distillation is one pass over the embeddings plus one diffusion pass per output pair.

`K` is simultaneously the number of modes, the equipartition constraint the modes are
trained under, and the size of the distilled set.

## Results

Mean retrieval recall (mean of IR@{1,5,10} and TR@{1,5,10}) on the real test split, for a
distilled set of `K` image–text pairs, scored with two frozen image backbones never used
during distillation. Evaluation follows the PDS protocol, with the image backbone frozen;
each entry is the mean over five downstream runs. Δ is the gain of CM² over PDS.
Validation-based checkpoint selection is also available (`eval.selection` in
`configs/base.yaml`).

**Flickr30K**

| K    | NF-ResNet50: PDS | NF-ResNet50: CM² | Δ         | ViT-T/16: PDS | ViT-T/16: CM² | Δ         |
|-----:|-----------------:|-----------------:|----------:|--------------:|--------------:|----------:|
| 100  | 24.73            | **29.97**        | **+5.24** | 17.58         | **19.07**     | **+1.49** |
| 300  | 37.57            | **40.14**        | **+2.57** | 24.68         | **26.54**     | **+1.86** |
| 500  | 40.91            | **44.61**        | **+3.70** | 28.00         | **29.41**     | **+1.41** |
| 1000 | 44.47            | **48.48**        | **+4.01** | 31.41         | **31.92**     | **+0.51** |

**MS-COCO**

| K    | NF-ResNet50: PDS | NF-ResNet50: CM² | Δ         | ViT-T/16: PDS | ViT-T/16: CM² | Δ         |
|-----:|-----------------:|-----------------:|----------:|--------------:|--------------:|----------:|
| 100  | 11.67            | **12.67**        | **+1.00** | 8.08          | **9.46**     | **+1.38** |
| 300  | 18.00            | **20.00**        | **+2.00** | 12.47         | **13.48**     | **+1.01** |
| 500  | 19.75            | **22.80**        | **+3.05** | 13.79         | **14.88**     | **+1.09** |
| 1000 | 22.61            | **25.48**        | **+2.87** | 16.12         | **16.61**     | **+0.49** |

CM² improves over PDS in all 16 settings: by +2.60 on average on Flickr30K and +1.61 on
MS-COCO.

The CM² rows are reproduced by `configs/cm2/`. The PDS rows are the published numbers at
K = 100 and 300 and our reproduction at K = 500 and 1000. `configs/pds/` reruns the baseline
with this code under the same filter, decoder and evaluation protocol; decoder sampling
moves mean recall by a point or more, so a rerun will not match these PDS values exactly.

## Install

```bash
pip install -r requirements.txt      # Python 3.9, torch 2.7.1
```

## Datasets

Download Flickr30K
[[train](https://storage.googleapis.com/sfr-vision-language-research/datasets/flickr30k_train.json)]
[[val](https://storage.googleapis.com/sfr-vision-language-research/datasets/flickr30k_val.json)]
[[test](https://storage.googleapis.com/sfr-vision-language-research/datasets/flickr30k_test.json)]
[[images](https://www.kaggle.com/datasets/hsankesara/flickr-image-dataset)]
and MS-COCO
[[train](https://storage.googleapis.com/sfr-vision-language-research/datasets/coco_karpathy_train.json)]
[[val](https://storage.googleapis.com/sfr-vision-language-research/datasets/coco_karpathy_val.json)]
[[test](https://storage.googleapis.com/sfr-vision-language-research/datasets/coco_karpathy_test.json)]
[[images](https://cocodataset.org/#download), 2014 train and val],
and lay them out as:

```
./datasets/
├── Flickr30k/  flickr30k-images/  flickr30k_{train,val,test}.json
└── COCO/       train2014/ val2014/  coco_karpathy_{train,val,test}.json
```

The Karpathy splits draw from both `train2014` and `val2014`; `test2014` is not used.
Symbolic links are fine if the datasets live elsewhere.

On first use, the frozen CLIP ViT-L/14 embeddings of each dataset are computed and
cached under `data/embed/` (about 0.9 GB for Flickr30K and 3.5 GB for MS-COCO). To build
the cache once, before launching several jobs:

```bash
python scripts/cache_embeddings.py --config configs/cm2/flickr_500.yaml
python scripts/cache_embeddings.py --config configs/cm2/coco_500.yaml
```

Pretrained weights (CLIP ViT-L/14, the unCLIP decoder, and the `timm` evaluation
backbones) are downloaded from the Hugging Face Hub on first use.

## Usage

Everything is one command with one config file.

```bash
# the method
python train.py --config configs/cm2/flickr_500.yaml

# the PDS baseline, same budget, same protocol, same decoder seed
python train.py --config configs/pds/flickr_500.yaml

# an ablation: CM-squared without mode anchoring
python train.py --config configs/ablation/no_anchor_flickr_500.yaml

# score a distilled set that already exists, without paying for the decoder again
python evaluate.py --config configs/cm2/flickr_500.yaml
```

Anything in a config can be overridden for a quick experiment:

```bash
python train.py --config configs/cm2/flickr_500.yaml \
    --set data.num_pairs=100 modes.iters=2000 output.save_path=runs/quick
```

A run writes its resolved config, log, and a `results.json` / `results.txt` pair into
`output.save_path`. The distilled artifacts themselves land under `data/center/` and
`data/syn_data/`, keyed by a tag that names every knob that changes the output.

## Configs

```
configs/
    base.yaml       defaults shared by everything
    pds/            the k-means + Hungarian baseline
    cm2/            the method, per dataset and budget
    ablation/       one component at a time:
                      no_anchor_*                without mode anchoring
                      no_anchor_direct_*         learned modes decoded directly, no anchoring
                      anchor_optim_only_*        anchored initialization and learning rate, no L_anc
                      swap_only_*                without the mode-contrastive term
                      cm_positives_only_*        mode-contrastive term without negatives
                      learned_modes_hungarian_*  learned modes, post-hoc Hungarian pairing
```

Configs compose with `inherit:`, so a method config states only what it changes and
every ablation is a readable diff.

Budgets: `data.num_pairs` ∈ {100, 300, 500, 1000}. Datasets: `flickr`, `coco`.
Mode miners: `modes.method` ∈ {`xmodal`, `kmeans`, `dual`}.

**`xmodal` is the method**: the image representation predicts the text-side code and
vice versa, so the two mode banks share an index by construction, and mode anchoring
(`loss.anchor_lambda`) makes the learned modes directly decodable. `kmeans` is the PDS
baseline and `dual` is the "learned modes, post-hoc Hungarian" ablation.

Every config uses the same decoder seed (`synth.decode_seed` in `base.yaml`), so
methods are compared under the same decoder sampling noise.

## Repository layout

```
train.py              build a distilled set from a config, then score it
evaluate.py           score a distilled set that already exists
cm2/
    config.py         YAML loading, inheritance, --set overrides, validation
    data/             datasets, the CLIP embedding cache, the weak-pair filter
    modes/
        kmeans.py     per-modality k-means/GMM + Hungarian -- the PDS baseline
        mode_learning.py  online clustering: xmodal (ours) and the `dual` ablation
        sinkhorn.py   equipartition projection -- what makes K a constraint
        refine.py     mode bank -> the pairs that get decoded
    losses/
        swap.py         the swapped-prediction objective
        contrastive.py  L_CM, InfoNCE between the two mode banks
        anchoring.py    L_anc, the mode-anchoring term
    synth/
        unclip.py     decoding a mode into an image
        captions.py   caption read-out by nearest-neighbor retrieval
    models/           the two-tower evaluation model
    engine/           the distillation and evaluation loops
configs/              one YAML file per run
scripts/              smoke test, embedding cache
```

## Checks

```bash
python scripts/smoke_test.py     # configs, tag uniqueness, miners, losses, evaluation loop
```

No dataset, no GPU, no decoder. Run it after touching anything in `cm2/`.

## Citation

```bibtex
@misc{malakshan2026learning,
  title         = {Learning Paired Image--Text Modes for Multimodal Dataset Distillation},
  author        = {Rahimi Malakshan, Sahar and Ebrahimi Saadabadi, Mohammad Saeed and Dabouei, Ali and Nasrabadi, Nasser and Dawson, Jeremy M.},
  year          = {2026},
  eprint        = {2612.38161},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.38161}
}
```

## Acknowledgement

The data filtering, unCLIP decoding and evaluation code builds on
[PDS](https://github.com/junhyeok9712/PDS) (Choi et al., *Multimodal Dataset Distillation
Made Simple by Prototype-Guided Data Synthesis*, ICLR 2026), which is itself built on
[LoRS](https://github.com/silicx/LoRS_Distill). The PDS baseline is included so both
methods run under the same protocol. The online-clustering formulation
follows [SwAV](https://github.com/facebookresearch/swav) (Caron et al., NeurIPS 2020).
The dataset classes and retrieval scoring are adapted from
[BLIP](https://github.com/salesforce/BLIP).

## License

Released under the [MIT License](LICENSE).
