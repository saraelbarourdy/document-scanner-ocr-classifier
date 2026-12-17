# Document Scanner and OCR Classifier

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-classical%20CV-green)
![OCR](https://img.shields.io/badge/OCR-Tesseract-orange)
![ML](https://img.shields.io/badge/ML-TF--IDF%20%2B%20Logistic%20Regression-lightgrey)

An end-to-end computer vision pipeline that takes a photo of a document, finds and flattens the page, cleans it into a scan-like image, reads the text with OCR, and classifies the document as an **invoice, receipt, form or medical document**.

## Pipeline

1. **Pre-processing**: grayscale, Gaussian blur, sharpening kernel
2. **Edge detection**: Canny
3. **Document detection**: largest contours, polygon approximation, keep the first 4-corner candidate
4. **Perspective correction**: order the corners, then `getPerspectiveTransform` and `warpPerspective` to a top-down view
5. **Segmentation and clean-up**: adaptive thresholding (text vs. background) and a binarised "final" scan
6. **OCR**: Tesseract (`pytesseract`) on the cleaned scan
7. **Classification**: TF-IDF (1-2 grams, 5,000 features) and Logistic Regression on the OCR text

<p align="center">
  <img src="docs/images/pipeline_stages.png" width="85%" alt="Pipeline stages: original, gray, blur, sharpened, edges, contours, warped, segmentation, final">
</p>

## Results

Measured on the validation split in the notebook:

| Metric | Value |
|---|---|
| Mean segmentation IoU (document region) | **0.997** |
| Mean boundary IoU | **0.996** |
| Corner detection accuracy | **100 %** |
| Document-type classification accuracy | **100 %** (60 validation documents: 22 invoices, 16 receipts, 14 forms, 8 medical) |

Caveats: the validation set is small and appears to be clean, synthetically generated documents on a plain background, so these numbers show that the pipeline works on that data and not that it generalises to arbitrary phone photos. The sample predictions at the end of the notebook (invoices and a form, including a `.tif`) are correct. Cluttered backgrounds, strong perspective or glare are the natural next tests.

## Repository structure

```
notebooks/document_pipeline.ipynb   # full pipeline, training and evaluation
docs/images/pipeline_stages.png
requirements.txt
```

## How to run

1. Install [Tesseract](https://github.com/tesseract-ocr/tesseract) on your machine (on Colab it is available via `apt-get install tesseract-ocr`).
2. `pip install -r requirements.txt`
3. Provide the dataset in the layout the notebook expects: `train/` and `val/` image folders, a `metadata.json` with `filename` and `document_type`, and `Eval_GT/` with ground-truth masks and `gt_corners.json`. These were supplied as course material and are not included here.
4. Update the paths at the top of the notebook (it was written for Colab's `/content/` directory) and run all cells.

`predict_document_type(path)` runs the full pipeline on a single image and returns the predicted type.

## Possible improvements

- Replace the 4-corner contour heuristic with a learned document segmenter for cluttered backgrounds
- Try a layout-aware or transformer model (e.g. LayoutLM) next to the TF-IDF baseline
- Evaluate on a larger, real-world test set
