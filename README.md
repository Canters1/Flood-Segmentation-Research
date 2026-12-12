# Flood Zone Segmentation with U-Net Using Blended Loss Functions

**Yan Sharma & Oleg Ponyatyshyn**, Science Engineering Research Program (SERP), Staten Island Technical High School, 2025–26
Mentor: Vaibhav Dixit, MS · Program director: Dr. John Davis

> This is my copy of a project Oleg and I built together. The original repository is
> **[olegponyat/flood-segmentation](https://github.com/olegponyat/flood-segmentation)**.

📄 **Paper:** [Flood Zone Segmentation with U-Net Using Blended Loss Functions (PDF)](paper/Flood_Zone_Segmentation_UNet_Blended_Loss.pdf)
📓 **Notebook:** [`newserp.ipynb`](newserp.ipynb) ([open in Colab](https://colab.research.google.com/github/olegponyat/flood-segmentation/blob/main/newserp.ipynb))

---

## TL;DR

We trained a U-Net to label every pixel of Sentinel-2 satellite images as **land, water, or cloud**.
Switching from pure Dice loss to a Dice + Focal blend weighted mostly toward Dice
raised **water IoU from 0.52 to 0.68**. Most of that gain came from cutting the
false-positive "flooded" pixels that Dice loss alone kept predicting.

## The problem

Flood response depends on knowing *where* the water is, quickly. Ground surveys and hand-drawn
maps are too slow. Satellites cover the area, but someone still has to interpret thousands of images.
Pixel-level segmentation with a CNN can do that automatically.

The catch is **class imbalance**. In flood imagery most pixels are land, and water and cloud are
comparatively rare. A model trained with Dice loss alone scored high on *accuracy* for water,
but it over-painted water around real flood regions and even dotted water onto all-land tiles.
Accuracy doesn't penalize those false positives. IoU does, and water IoU was only **0.52**.

Blended Dice + Focal losses help with imbalance in medical imaging. We found little work testing
them on flood segmentation, and almost none comparing **weighting ratios**. Our research question:

> *Does blending Dice loss with Focal loss improve flood segmentation, and which ratio works best?*

## Method

| | |
|---|---|
| **Data** | [WorldFloods](https://github.com/spaceml-org/ml4floods) Sentinel-2 multispectral imagery with manually labeled flood masks. Resampled to 10 m/pixel and split 68% train / 12% val / 20% test |
| **Bands** | RGB (B2, B3, B4), NIR (B8), SWIR1 (B11): the bands that best separate water from land |
| **Model** | U-Net (~7–8M parameters) via `ml4floods` + PyTorch Lightning, trained on a Colab GPU |
| **Classes** | land, water, cloud |
| **Control** | Pure Dice loss |
| **Experiments** | Blended `L = a·Dice + b·Focal` with (a, b) = (0.5, 0.5), (0.75, 0.25), (0.9, 0.1) |
| **Metrics** | Per-class accuracy, per-class IoU, plus visual inspection of predicted masks |

- **Dice loss** optimizes region-level overlap between the predicted and true masks.
- **Focal loss** is a reweighted cross-entropy. It down-weights easy, confident pixels so training
  focuses on the hard, misclassified ones, which are usually water and cloud.
- The blend keeps Dice's good overall shapes and adds a push toward the pixels the model gets wrong.

## Results

| Loss | Accuracy (land / water / cloud) | IoU (land / water / cloud) |
|---|---|---|
| Dice only (control) | 90.8% / 91.8% / 73.4% | 0.87 / **0.52** / 0.68 |
| 0.5 Dice + 0.5 Focal | 65.9% / 97.1% / 69.6% | 0.68 / 0.23 / 0.68 |
| 0.75 Dice + 0.25 Focal | 95.1% / 92.0% / 78.9% | 0.91 / 0.66 / 0.75 |
| **0.9 Dice + 0.1 Focal** | 95.9% / 91.4% / 78.5% | **0.92 / 0.68 / 0.75** |

**Takeaways**

- **A small amount of Focal loss helps a lot.** Both the 0.75/0.25 and 0.9/0.1 blends improved IoU on
  all three classes. Water IoU went from 0.52 to 0.66–0.68 and cloud from 0.68 to 0.75, while land
  accuracy also went up.
- **Too much Focal loss backfires.** At 0.5/0.5 the model became oversensitive to the rare classes.
  It flooded the map with water (97% water "accuracy", but water IoU fell to 0.23) and land collapsed.
- **Accuracy alone is misleading for this task.** The Dice-only model looked strong on accuracy
  but was systematically overestimating floods, which IoU exposed.
- 0.75/0.25 and 0.9/0.1 performed almost the same. The paper treats 0.75/0.25 as the most balanced
  configuration, and 0.9/0.1 had the best raw IoU numbers. Beyond a modest Focal weight, the gains level off.

### Before / after

**Dice loss only.** Water (blue) bleeds past the true flood boundaries, and an all-land tile (4th column) gets water predicted on it:

![Predicted masks, Dice-only loss](figures/masks_dice_only.png)

**0.75 Dice + 0.25 Focal.** Water regions are tighter, with cleaner land/water boundaries and better cloud detection:

![Predicted masks, 0.75 Dice + 0.25 Focal loss](figures/masks_dice075_focal025.png)

*Rows in each figure: original RGB image, ground-truth mask, model prediction.*

<details>
<summary>Confusion matrix for the Dice-only baseline</summary>

![Confusion matrix, Dice-only loss](figures/confusion_dice_only.jpg)

</details>

### Limitations and next steps

Cloud remains the hardest class, and clouds are common right after the storms that cause floods.
The model was also trained on a limited set of regions and flood types. Ideas from the paper:
oversampling or augmenting water and cloud examples, more geographically diverse data,
post-processing such as morphological ops or CRFs to clean up boundaries, using before/after image
sequences to separate permanent water from new flooding, and measuring inference speed for real-time use.

## My part

Oleg and I did this research together as a two-person team, working in shared Colab notebooks rather
than through Git. He uploaded the finished work to GitHub afterward as a public record of the project,
so the commit history mostly shows his name. My contributions included:

- **Data & preprocessing:** setting up the WorldFloods data pipeline and band selection
- **Blended loss code:** implementing the Dice + Focal loss functions and the loss-ratio experiments
- **Training & evaluation:** training the models and producing the IoU and confusion-matrix results
- **Paper writing:** co-writing the research paper

---

## Running it

> [!IMPORTANT]
> The full WorldFloods dataset needs **30+ GB of storage**, and training needs an NVIDIA GPU.
> The notebook is set up for **Google Colab**, which provides a free GPU.

```bash
pip install gdown ml4floods torch pytorch-lightning geopandas matplotlib pandas numpy
# For local GPU training, install PyTorch with CUDA: https://pytorch.org/get-started/locally/
```

Open [`newserp.ipynb`](newserp.ipynb) and run the cells in order. The notebook downloads the
WorldFloods sample, trains the U-Net with the custom loss, evaluates IoU/recall per flood event,
and turns predicted water masks into GeoPandas polygons for GIS use.

## References

- Ronneberger et al. (2015). *U-Net: Convolutional Networks for Biomedical Image Segmentation.*
- Azad et al. (2023). *Loss Functions in the Era of Semantic Segmentation: A Survey and Outlook.*
- Yeung et al. (2021). *Unified Focal loss: Generalising Dice and cross entropy-based losses to handle class imbalanced medical image segmentation.*
- [ml4floods / WorldFloods](https://github.com/spaceml-org/ml4floods) · [PyTorch Lightning](https://lightning.ai/) · [Sentinel-2](https://sentiwiki.copernicus.eu/web/s2-mission)

Full citations are in the [paper](paper/Flood_Zone_Segmentation_UNet_Blended_Loss.pdf).
