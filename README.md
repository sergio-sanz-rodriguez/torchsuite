<div align="center">
  <img src="images/logo/logo_tochsuite_1_resized_1.jpg" alt="Into Picture" width="450"/>
</div>

# PyTorch Deep Learning Framework for Multimedia
TorchSuite is a versatile, feature-rich, and PyTorch-based library designed to simplify and accelerate deep learning development for multimedia applications — including audio, image, and video processing — and medical imaging segmentation.

It provides essential modules and utilities for training, inference, data handling, and model optimization, making it a valuable tool for researchers, engineers, and practitioners.

## Features

Key highlights of the framework include:

- Simplified model training and evaluation
- CPU and GPU acceleration
- Support for knowledge distillation for classification and regression
- Easily customizable architectures: ViTs, U-Net, ConvNeXt, R-CNNs, YOLO, Wav2Vec2
- Extensive set of loss functions and schedulers
- Intuitive API for rapid experimentation

TorchSuite is currently optimized for:
- Image and audio classification 
- Image and audio regression 
- Object detection
- Image segmentation, including medical imaging

Additional capabilities:
- Augmentation scheduling for training stabilization
- Automatic Mixed Precision (AMP) for faster training
- Gradient accumulation for memory-efficient learning
- In-notebook live monitoring
- Training resume and checkpointing

Future versions will include support for other data types, such as video and text.

## Modules  
- **CPU and GPU-accelerated computation:** optimized for both CPU and GPU, enabling flexible model training and inference.
- **Training and inference engines:** `classification.py`, `regression.py`, `obj_detection.py`, `segmentation.py` for training and evaluation workflows.
- **Flexible data loading:** loaders for image, audio, detection, and segmentation (`*_dataloaders.py`) to streamline dataset preparation and augmentation.
- **Utility functions:** helper scripts (`*_utils.py`) for productivity and experiment reproducibility.
- **Vision Transformer (ViT) support:** `vision_transformer.py` for implementing ViTs with PyTorch.
- **Data-efficient Image Transformer (DeiT) support:** `deit.py` for implementing DeiTs with PyTorch.
- **Swin Transformer (Swin) support:** `swiin.py` for implementing Swins with PyTorch.
- **ConvNeXT support:**  `convnext.py`, the [original implementation](https://github.com/facebookresearch/ConvNeXt) by Meta Platforms, Inc.
- **Wav2Vec2 support:** `wav2vec2.py` includes a Transformer-based acoustic model for audio classification.
- **Region-based CNN (R-CNN) support:** `faster_rcnn.py` to create deep learning networks for object detection.
- **U-Net support:** `unet.py` for a flexible design of U-Net models tailored to image segmentation. Pretrained U-Net modeling is taken from [mberkay0](https://github.com/mberkay0/pretrained-backbones-unet). The library includes the canonical vanilla U-Net architecture as well.
- **Learning rate scheduling:** `schedulers.py` provides adaptive learning rate strategies. Some classes have been taken from [kamrulhasanrony](https://github.com/kamrulhasanrony/Vision-Transformer-based-Food-Classification/tree/master). 
- **Custom loss functions:** `loss_functions.py` including various loss formulations for different tasks.
- **Code examples:** a series of notebooks demonstrating Python code for training deep learning models.

## Installation

Clone TorchSuite and create a Python 3.11 virtual environment:

```bash
git clone https://github.com/sergio-sanz-rodriguez/torchsuite.git
cd torchsuite
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
```

Install one matching PyTorch stack before installing the other dependencies.
Choose one option:

```bash
# CPU
python -m pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cpu

# NVIDIA GPU with a driver compatible with CUDA 12.4
python -m pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124
```

Then run:

```bash
python -m pip install -r requirements.txt
python -m pip check
python -c "import torch; print(torch.__version__, 'CUDA available:', torch.cuda.is_available())"
```

## Dependencies

See [`requirements.txt`](requirements.txt) for the pinned package versions. The PyTorch
packages are listed once; the command above selects their CPU or CUDA builds.

## Running the CPU tests

The checks in [`tests/`](tests/) catch regressions in specific behaviors, such as
YOLO label alignment, learning-rate schedules, and keeping model state unchanged
during detection validation.

With the dependencies installed, run from the repository root in WSL or Linux:

```bash
CUDA_VISIBLE_DEVICES="" python -m unittest discover -s tests -p 'test_*.py' -v
```

To run one test file, replace `test_*.py` with its filename, for example
`test_detection_validation.py`. Check that the summary reports at least one test
and ends with `OK`. These checks use small CPU examples; they do not run the
notebooks or validate GPU training.

## Code Examples

**Image classification and distillation**

- [Image classification](image_classification.ipynb): Train a Vision Transformer to recognize 101 food categories in Food-101.
- [Image distillation (Swin)](image_distillation.ipynb): Train a Swin Transformer student on Food-101 using a pretrained ViT teacher.
- [Image distillation (DeiT)](image_distillation_DeiT.ipynb): Train a DeiT student with a distillation token using a ViT teacher on Food-101.

**Audio classification**

- [Waveform classification](audio_waveform_classification.ipynb): Recognize spoken commands directly from audio waveforms using M5 or Wav2Vec2.
- [Spectrogram classification](audio_spectrogram_classification.ipynb): Convert spoken commands into spectrograms and classify them with a Vision Transformer.

**Image quality regression**

- [Image quality regression](image_regression.ipynb): Train ConvNeXt-Large to predict quality scores for filtered images without a reference image.

**Object detection**

- [Standard Faster R-CNN](object_detection_rcnn_standard.ipynb): Detect pedestrians in Penn-Fudan images using Faster R-CNN with a pretrained ResNet-50 backbone.
- [Custom Faster R-CNN](object_detection_rcnn_custom.ipynb): Detect pedestrians on the same dataset while customizing the backbone, anchors, and RoI pooling.
- [YOLO object detection](object_detection_yolo.ipynb): Train a YOLO people detector and monitor experiments with 3LC.

**Semantic segmentation**

- [Organ segmentation](image_segmentation_organs.ipynb): Prepare 2D or 2.5D slices from the UW–Madison GI Tract dataset and train a U-Net to segment digestive organs.
- [Vehicle segmentation](image_segmentation_vehicles.ipynb): Prepare COCO masks and train a U-Net to segment cars, buses, and trucks.

**Related demo:** [DeepCount](demos/deep_count) is a Gradio app that uses YOLO to detect people in images.

### Notebook DataLoader workers

The classification and distillation notebooks pass `NUM_WORKERS` to each
TorchSuite loader factory, including retraining and evaluation sections.
Their default is `min(4, os.cpu_count() or 1)`. The image regression notebook
keeps its existing default of zero. Tune the setting using measured training
throughput.

If the loader hangs after an interruption, restart the notebook kernel,
set `NUM_WORKERS = 0`, then rerun the setup cells that build the loaders
before resuming. Zero loads data in the notebook process and is useful for
troubleshooting or compatibility. Changing the variable does not update
existing loaders: recreate them after each change. Inspect
`train_dataloader.num_workers` or `test_dataloader.num_workers` to confirm the
setting. Library defaults and direct loaders in the detection and segmentation
examples are unchanged.

### Segmentation inference memory

`SegmentationEngine.predict(loader)` returns a CPU tensor with one row per loader
batch. Its defaults are unchanged: float32 one-hot masks, int64 class indices
with `output_type="argmax"`, and the usual softmax dtype with
`output_type="softmax"`. Short batches are zero-padded. The complete result must
still fit in RAM. For smaller masks:

```python
# Use one byte per element instead of four for binary one-hot masks.
masks = engine.predict(loader, num_classes=4, output_dtype=torch.bool)
# Use one integer per pixel rather than one value per class per pixel.
labels = engine.predict(loader, output_type="argmax", output_dtype=torch.uint8)
```

For large datasets, process or save each unpadded batch before moving to the
next. Use `closing` if you might stop early or if the loop body can raise:

```python
from contextlib import closing

with closing(engine.predict_iter(loader, num_classes=4, output_dtype=torch.bool)) as batches:
    for masks in batches:
        # Consume this batch here. Do not retain all batches in a list.
        print(masks.shape)
```

## Best Practices for Deep Learning Training

### Image Data Augmentation
Data augmentation is of paramount importance to ensure the model's generalization. `TrivialAugmentWide()` is an efficient method that applies diverse image transformations with a single command. This method should be applied during preprocessing of the image dataset to adjust its format (e.g., image resolution, torch.tensor format, color normalization, etc.) to match the network's requirements.

```bash
# Specify transformations
from torchvision.transforms import v2
transform_train = v2.Compose([    
    v2.TrivialAugmentWide(), # Data augmentation
    v2.Resize(256),
    v2.RandomCrop((224, 224)),    
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]) 
])
```

### Audio Data Augmentation
Similar to image recognition tasks, generalization in audio recognition can be improved by applying augmentation techniques to the audio signal. Whether pattern recognition is performed in the time domain (waveform) or the frequency domain (spectrograms), the following transformations can be applied:
* Time domain

 ```bash
import torch
import torchaudio
import librosa
# Load audio file
waveform, sample_rate = torchaudio.load("wave.wav", normalize=True)
# Apply pitch shifting
waveform = librosa.effects.pitch_shift(
    waveform.numpy(),           # Audio waveform
    sr=sample_rate,             # Sample rate of the waveform
    n_steps=2                   # Number of semitones to shift the pitch
)
# Add random noise
waveform = waveform + torch.randn_like(waveform) * 0.005

 ```
 * Frequency domain
 ```bash
import torchaudio
# Compute spectrogram to get an image with shape [1, 384, 381]
stride = round(len(waveform) / (384 - 1))
transform = torchaudio.transforms.MelSpectrogram(
    sample_rate=sample_rate,    # Sample rate of the waveform
    n_fft=1024,                 # Number of FFT bins       	
    win_length=1024,            # Window length of the waveform for FFT analysis
    hop_length=stride,          # Stride in samples between two analysis windows
    n_mels=384,                 # Number of mel filter banks
    power=2                     # Exponent for the magnitude spectrogram
)
spectrogram = transform(waveform)
# Define 10% masking in the frequency domain
freq_mask_param = int(0.10 * 384)
spectrogram = torchaudio.transforms.FrequencyMasking(
    freq_mask_param=freq_mask_param)(spectrogram)
# Define 10% masking in the time domain
time_mask_param = int(0.10 * 381)
spectrogram = torchaudio.transforms.TimeMasking(
    time_mask_param=time_mask_param)(spectrogram)
 ```

### Reuse deterministic validation spectrograms (optional)

When repeatedly validating the same WAV files, opt in to an in-memory cache for
the built-in spectrogram transform. Use the same options you would otherwise pass
to your non-augmented test transform. Omit `test_transform` when enabling the cache:

```python
from dataloaders.audio_dataloaders import create_dataloaders_spectrogram

train_loader, validation_loader, class_names = create_dataloaders_spectrogram(
    train_dir, validation_dir, train_transform=train_transform,
    num_workers=0,
    test_spectrogram_cache_bytes=128 * 1024**2,
    test_spectrogram_options={"fft_analysis_method": "single", "img_size": (384, 384)},
)
```

Training and its augmentation are unchanged. Only the test loader's deterministic
CPU transform is cached. The first epoch populates the cache, so it can be slower.
For reuse across epochs, use `num_workers=0` as shown, or use a positive
`num_workers` and set `test_persistent_workers=True` to keep **only the validation
workers** alive across epochs. Worker persistence is off by default and this
option does not change the training loader's worker settings. The cache limit
is for retained tensor storage **per process**, excluding DataLoader batches
and working memory. With two validation workers and a 128 MiB cache limit,
the two caches can hold up to 256 MiB in total. A 384×384 float32 RGB
spectrogram uses about 1.69 MiB, and the cache evicts
least-recently-used tensors as needed. For a sequential validation pass, size
the cache for the whole split (or each worker's batches) to avoid evicting each
item before it is reused. When the built-in RGB output shape is known, the
factory logs an advisory if the cache cannot retain all selected validation
samples, accounting for whole batches assigned to workers. The estimate covers
only tensor storage and does not read WAV files. A smaller cache is still valid;
the advisory does not change the budget or stop loading. Changed WAV file
metadata invalidates the saved tensor. Rebuild the dataset to change
spectrogram parameters. Nothing is written to disk.

### Training a Classifier
The AdamW optimizer has been shown to improve generalization. Additionally, `CrossEntropyLoss` is the most commonly used loss function in classification tasks, where a certain level of label smoothing (e.g., 0.1) can further enhance generalization. Adding a scheduler for learning rate regulation is also a good practice to optimize parameter updates. An initial learning rate between `1e-4` and `1e-5` and a final learning rate up to `1e-7` are recommended. Optionally, the custom `FixedLRSchedulerWrapper` scheduler can be used to maintain a fixed learning rate in the final epochs, helping stabilize the model parameters.

```bash
# Create AdamW optimizer
optimizer = torch.optim.AdamW(
    params=model.parameters(),
    lr=LR,
    betas=(0.9, 0.999),
    weight_decay=0.01
)

# Create loss function
loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=0.1)

# Set scheduler: from epoch #1 to #10 use CosinAnnealingRL, from epoch #11 to #20 a fixed learning rate
scheduler = FixedLRSchedulerWrapper(
    scheduler=CosineAnnealingLR(optimizer, T_max=10, eta_min=1e-6),
    fixed_lr=1e-6,
    fixed_epoch=10)
```

### Resuming with best-model selection

Keep the training checkpoint together with its saved per-criterion model files.
A resumed run retains each selected best score and its original artifact; a tied
or worse epoch cannot replace it. With in-memory best models enabled, their
weights are restored from those same files rather than copied from the last
epoch. For older checkpoints, the engine infers the expected best epoch from the
saved metric history. If the matching artifact is missing or incompatible, it
stops instead of silently selecting the last model. Before resuming, keep a
separate backup of the checkpoint and model files.

### Training a Classifier Using Distillation
Distillation is a technique where a smaller, lightweight model (the "student") is trained to mimic the behavior of a larger, pre-trained model (the "teacher"). This approach can significantly reduce complexity and speed up inference while maintaining comparable accuracy.

A custom cross-entropy-based distillation loss function has been created. This loss function consists of a weighted combination of two components:
* Soft Loss (KL divergence): Encourages the student model to match the teacher model’s probability distribution, allowing it to learn fine-grained relationships between classes.
* Hard Loss (cross-entropy): Ensures the student model learns directly from the ground truth labels for correct classification.

A good starting point for configuring this loss function is:

```bash
# Create loss function
loss_fn = DistillationLoss(alpha=0.4, temperature=2, label_smoothing=0.1)
```
where `alpha` controls the weighting between soft and hard losses, `temperature` smooths the teacher’s probability distribution, making it easier for the student to learn from, and `label_smoothing` prevents overconfidence by redistributing a small portion of the probability mass to all classes.


## Contributing
If you want to contribute to this project, contact me via email at **sergio.sanz.rodriguez@gmail.com**.

## License
This project is licensed under the MIT License - see the LICENSE file for details.

## Contact
For any questions, feel free to contact me via email at **sergio.sanz.rodriguez@gmail.com** or connect with me on LinkedIn: [linkedin.com/in/sergio-sanz-rodriguez/](https://www.linkedin.com/in/sergio-sanz-rodriguez/).  



### Resuming a training checkpoint

Use the original model and optimizer setup and call `train` with the same
`target_dir`, `model_name` and `enable_resume=True`. A named run reads its own
`ckpt_<model_name>.gz`, including when the output folder is outside the current
working directory. If no such checkpoint exists, training starts from the first
epoch; if it exists but cannot be loaded, the error shows its path and cause.

On PyTorch 2.6+, TorchSuite uses restricted loading and recognizes the built-in
losses used in its notebooks, including cross-entropy with label smoothing.
Legacy custom criteria outside the supported list may not be loadable. The
loader never falls back to unrestricted pickle. Only resume checkpoints you
created or obtained from a trusted source; the PyTorch 2.5.1 compatibility
test does not make that older PyTorch release a security boundary.

Use the matching model, optimizer and scheduler when resuming. New checkpoints
record training-engine, optimizer and scheduler identities, including nested
scheduler types. The default unnamed run looks only for `ckpt_unnamed.pth.gz`
in the selected output directory (default: `outputs`); there is no recursive
search. Copy a legacy checkpoint and its model artifacts to the intended output
directory before resuming on a different computer. The current device and
output destination are retained. If restoration fails, start with a fresh engine
instance rather than retrying on potentially partially restored state. This
does not checkpoint random generators or the AMP scaler.
