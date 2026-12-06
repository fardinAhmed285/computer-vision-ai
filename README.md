# ForensicsApp

**An extensible computer vision workbench for exploring image analysis and modern AI models.**

ForensicsApp is a Python desktop application that brings classical computer vision and deep learning workflows into one practical interface. It is built around a small, plug-in-style tool system, making it straightforward to explore algorithms, compare approaches, and add new capabilities.

This project documents a hands-on progression from image processing and visual features to CNN classification, object detection, zero-shot vision-language models, and semantic segmentation.

![CNN feature embeddings projected with t-SNE and UMAP](./Screenshot%202026-11-22%20223020.png)

*Example output: two-dimensional projections of CNN image features using t-SNE and UMAP.*

## Highlights

- **Classical computer vision:** filtering, convolution, edge and corner detection, image histograms, template matching, HOG, SIFT/ORB descriptors, feature matching, and face tools.
- **Visual recognition:** Bag of Visual Words (BoVW) with a K-Means visual vocabulary and an SVM classifier.
- **Deep learning workflows:** CNN training and inference, model feature projections, YOLO object detection and training, CLIP zero-shot image classification, and U-Net binary segmentation.
- **Practical model workflows:** dataset conversion, evaluation and comparison utilities, model/checkpoint loading, and visual result inspection.
- **Usable desktop experience:** open and export images, inspect results, and use undo, redo, and reset while experimenting.
- **Modular design:** tools implement a shared contract and register into categorized groups, keeping the interface separate from algorithm implementations.

## AI and computer vision work

| Area | What you can explore |
| --- | --- |
| CNN classification | Train and run image classifiers, inspect model information, and project learned features with t-SNE or UMAP. |
| Object detection | Run YOLO inference, convert COCO annotations to YOLO format, train a detector, and compare predictions with ground truth. |
| Vision-language models | Perform CLIP zero-shot image classification with candidate labels and prompts. |
| Semantic segmentation | Train and evaluate a U-Net model for binary food-versus-background segmentation, with mask overlays. |
| Classical recognition | Build visual vocabularies from local descriptors and train an SVM-based image classifier. |

The repository also includes the exploratory notebooks [`image_classification_using_cnn.ipynb`](./image_classification_using_cnn.ipynb) and [`object_detection_with_YOLO.ipynb`](./object_detection_with_YOLO.ipynb).

## Quick start

### Requirements

- Python 3.10 or newer
- Tkinter, which is included with standard Windows and macOS Python installers. On Debian or Ubuntu, install the system package with `sudo apt install python3-tk` if it is missing.
- The Python packages in [`requirements.txt`](./requirements.txt)

### Install and launch

**Windows (PowerShell)**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python run.py
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python run.py
```

You can also launch the package with `python -m forensics_app`.

## Model and dataset notes

The general application and classical vision tools use the dependencies listed in `requirements.txt`. Some model workflows need additional packages or external files:

- **CNN:** TensorFlow is used for CNN training and inference. It is listed in `requirements.txt`.
- **YOLO:** Ultralytics is listed in `requirements.txt`. The pretrained weights can be downloaded by Ultralytics when first needed; training and comparison workflows require a compatible dataset.
- **CLIP and U-Net:** these tools use PyTorch; CLIP also uses Hugging Face Transformers. Install the PyTorch build appropriate for your system, then install Transformers for CLIP (`python -m pip install transformers`).
- **Datasets and trained weights:** datasets and model artifacts may be large or subject to separate licenses, so they are not required for the basic app launch. Provide the relevant dataset or checkpoint when using a workflow that needs one. Model downloads may require an internet connection the first time.

Availability of hardware acceleration depends on the installed framework build and the machine. Inference and training can also run on CPU, though larger workloads may be slower.

## Project structure

```text
forensics_app/
├── app.py                 Application startup
├── core/
│   └── image_document.py  Image state, history, loading, and saving
├── tools/
│   ├── base.py            Shared tool contract and result type
│   ├── registry.py        Tool registration and categories
│   └── ...                Classical vision and AI features
└── ui/
    ├── main_window.py     Main interface and tool coordination
    └── image_view.py      Resizable image preview
tests/                     Automated tests
docs/STUDENT_GUIDE.md      Setup, architecture, and extension guide
```

## Extending the application

Each feature is implemented as a `ForensicsTool` with a stable ID, display name, category, description, and `run` method. Register a new tool in `forensics_app/tools/__init__.py` to make it available in the application sidebar. The shared `ToolResult` type lets a tool return an updated image, result details, or both.

The image document owns the working image and its history, while tools contain the feature logic and the UI coordinates execution and display. This separation keeps features easier to inspect, maintain, and test. See the [student guide](./docs/STUDENT_GUIDE.md) for the architecture and a complete example tool.

## Development

Run the test suite with:

```bash
python -m unittest discover -s tests -v
```

Compile the application modules with:

```bash
python -m compileall forensics_app
```

## Tech stack

Python · Tkinter · Pillow · NumPy · OpenCV · scikit-image · scikit-learn · TensorFlow · PyTorch · Ultralytics YOLO · Hugging Face Transformers · Matplotlib...

## Project context

ForensicsApp began as an MSc Computer Vision course project and has grown into an extensible workbench for image analysis and applied AI. It is intended for learning and experimentation; model outputs depend on the selected model, data, and configuration.
