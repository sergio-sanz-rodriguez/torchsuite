"""
Provides utility functions for processing the COCO dataset for object detection and segmentation.
Includes functions to convert COCO metadata into folder structures: `images` for the original 
images and `masks` for the corresponding segmentation masks.
"""

# Generic libraries
import os
import shutil
import random
from pathlib import Path
from typing import List
from PIL import Image, ImageDraw
from .common_utils import theme_presets

# Torchvision libraries
from torchvision import datasets
from torchvision.transforms import v2 as T

# Import custom libraries
from .common_utils import set_seeds

# Warnings
import warnings
os.environ['TORCH_USE_CUDA_DSA'] = "1"
warnings.filterwarnings("ignore", category=UserWarning, module="torch.autograd.graph")
warnings.filterwarnings("ignore", category=FutureWarning, module="onnxscript.converter")

# Create target model directory
MODEL_DIR = Path("outputs")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Set seeds
set_seeds(42)


def _coco_annotations(dataset, image_id):
    """Read annotations in CocoDetection order without decoding the image."""
    return dataset.coco.loadAnns(dataset.coco.getAnnIds(imgIds=[image_id]))


def _load_coco_image(dataset, image_id):
    """Decode a selected input as RGB, matching CocoDetection's image loading."""
    filename = dataset.coco.loadImgs(image_id)[0]["file_name"]
    with Image.open(os.path.join(dataset.root, filename)) as image:
        return image.convert("RGB")


def COCO_2_PennFudanPed(coco_images_path, coco_annotations_path, output_images_dir, output_masks_dir, label=""):
    
    """
    Converts the COCO dataset to match the PennFudanPed dataset format.
    - Saves only pedestrian images.
    - Creates instance masks: background is 0 and each pedestrian has its own ID.
      All polygon parts of one annotation share that ID. Images with up to 255
      instances use 8-bit PNG masks; larger counts use 16-bit PNG (up to 65535).
    - Converts polygon annotations; COCO RLE/crowd masks are not converted.
    - Images without supported pedestrian polygons are not opened.
    - Ensures a 1:1 correspondence between images and masks.
    - Optionally adds a label to the filename.

    Parameters:
    - coco_images_path (str): Path to the COCO images directory.
    - coco_annotations_path (str): Path to the COCO annotation JSON file.
    - output_images_dir (str): Directory to save converted images.
    - output_masks_dir (str): Directory to save corresponding masks.
    - label (str): Optional label to append to filenames.
    """

    # Ensure output directories exist
    os.makedirs(output_images_dir, exist_ok=True)
    os.makedirs(output_masks_dir, exist_ok=True)

    # Load COCO dataset
    dataset = datasets.CocoDetection(root=coco_images_path, annFile=coco_annotations_path)

    # CocoDetection already parsed the annotation file. Keep its file order.
    category_mapping = {cat["id"]: cat["name"] for cat in dataset.coco.dataset["categories"]}

    # Find pedestrian category ID
    pedestrian_category_id = next(k for k, v in category_mapping.items() if "person" in v.lower())

    image_count = 0  # Counter to ensure consistent filenames

    for image_id in dataset.ids:
        annotations = _coco_annotations(dataset, image_id)

        # Filter only pedestrian annotations
        pedestrian_annotations = [ann for ann in annotations if ann["category_id"] == pedestrian_category_id]

        # Keep polygon components together so disconnected parts of one person
        # remain one instance. Unsupported RLE annotations do not get an ID.
        instance_polygons = []
        for ann in pedestrian_annotations:
            segmentation = ann.get("segmentation")
            if not isinstance(segmentation, list):
                continue
            polygons = [
                seg for seg in segmentation
                if isinstance(seg, list) and len(seg) >= 6 and len(seg) % 2 == 0
            ]
            if polygons:
                instance_polygons.append(polygons)

        if not instance_polygons:
            continue
        if len(instance_polygons) > 65535:
            raise ValueError("A PNG instance mask supports at most 65535 pedestrians")

        # Only decode images with at least one supported pedestrian polygon.
        img = _load_coco_image(dataset, image_id)

        # Define consistent filenames with the optional label
        base_filename = f"{image_count:06d}"
        filename = f"{base_filename}_{label}.png" if label else f"{base_filename}.png"

        # A distinct mask value lets ProcessDataset recover each person's box.
        mask_mode = "L" if len(instance_polygons) <= 255 else "I;16"
        mask = Image.new(mask_mode, img.size, 0)
        draw = ImageDraw.Draw(mask)
        for instance_id, polygons in enumerate(instance_polygons, start=1):
            for seg in polygons:
                polygon = [tuple(map(int, seg[i:i + 2])) for i in range(0, len(seg), 2)]
                draw.polygon(polygon, outline=instance_id, fill=instance_id)

        img.convert("RGBA").save(os.path.join(output_images_dir, filename))
        mask.save(os.path.join(output_masks_dir, filename))
        image_count += 1

    print(f"Dataset conversion completed: {image_count} images and masks saved.")


def COCO_2_ImgMsk(coco_images_path, coco_annotations_path, output_images_dir, output_masks_dir, 
                  class_dictionary="all", label=""):
    """
    Converts the COCO dataset to a folder format with images and segmentation masks.
    Allows filtering specific categories via a dictionary, or 'all' to use all categories.
    Images without supported polygons in the selected categories are not opened.

    Parameters:
    - coco_images_path (str): Path to the COCO images directory.
    - coco_annotations_path (str): Path to the COCO annotation JSON file.
    - output_images_dir (str): Directory to save converted images.
    - output_masks_dir (str): Directory to save corresponding masks.    
    - class_dictionary (dict or "all"): A dictionary mapping category IDs to class names, or "all" for all categories.
    - label (str): Optional label to append to filenames.
    """

    os.makedirs(output_images_dir, exist_ok=True)
    os.makedirs(output_masks_dir, exist_ok=True)

    dataset = datasets.CocoDetection(root=coco_images_path, annFile=coco_annotations_path)

    # Reuse the parsed category list, preserving its original order.
    categories = dataset.coco.dataset["categories"]

    # If "all" is selected, include all available categories
    if class_dictionary  == "all":
        class_dictionary = {cat["id"]: cat["name"] for cat in categories}
    
    # Check if class_dictionary is actually a dictionary
    if not isinstance(class_dictionary, dict):
        raise ValueError("`class_dictionary` must be a dictionary or 'all'.")

    # Map the ids n class_dictionary with the original ids in the coco dataset
    selected_category_ids = {cat["id"]: cat["name"] for cat in categories if cat["name"] in class_dictionary.values()}
    category_id_mapping = {
        coco_id: key
        for key, value in class_dictionary.items()
        for coco_id, coco_name in selected_category_ids.items()        
        if coco_name == value
    }

    print(f"Category ID Mapping: {category_id_mapping}")

    # Initialize counter for filenames
    image_count = 0  

    for image_id in dataset.ids:
        annotations = _coco_annotations(dataset, image_id)

        # Preserve annotation and polygon order: later polygons paint over
        # earlier polygons when they overlap. RLE/crowd masks are not decoded.
        polygons = []
        for annotation in annotations:
            category_id = annotation["category_id"]
            if category_id not in category_id_mapping:
                continue
            segmentation = annotation["segmentation"]
            if segmentation:
                polygons.extend(
                    (category_id_mapping[category_id], seg)
                    for seg in segmentation
                    if isinstance(seg, list) and len(seg) >= 6
                )
        if not polygons:
            continue

        base_filename = f"{image_count:06d}"
        filename = f"{base_filename}_{label}.png" if label else f"{base_filename}.png"

        img = _load_coco_image(dataset, image_id).convert("RGBA")
        mask = Image.new("L", img.size, 0)
        draw = ImageDraw.Draw(mask)

        for internal_key, seg in polygons:
            polygon = [tuple(map(int, seg[i:i + 2])) for i in range(0, len(seg), 2)]
            draw.polygon(polygon, outline=internal_key, fill=internal_key)

        img.save(os.path.join(output_images_dir, filename))
        mask.save(os.path.join(output_masks_dir, filename))
        image_count += 1

    print(f"Dataset conversion completed: {image_count} images and masks saved.")

    return category_id_mapping # Return the mapping of COCO category IDs to internal category IDs




def select_and_copy_samples(input_images_dir, input_masks_dir, output_images_dir, output_masks_dir, num_samples, seed=42):
    
    """
    Randomly selects a specified number of image-mask pairs and copies them to new directories.
    
    Parameters:
    - input_images_dir (str): Directory containing original images.
    - input_masks_dir (str): Directory containing original masks.
    - output_images_dir (str): Directory to save sampled images.
    - output_masks_dir (str): Directory to save sampled masks.
    - num_samples (int): Number of image-mask pairs to select.
    - seed (int): Random seed for reproducibility.
    """

    # Ensure output directories exist
    os.makedirs(output_images_dir, exist_ok=True)
    os.makedirs(output_masks_dir, exist_ok=True)

    # Get list of image filenames
    images = sorted(os.listdir(input_images_dir))
    masks = sorted(os.listdir(input_masks_dir))

    # Ensure image-mask pairing consistency (without file extensions)
    images_set = {os.path.splitext(img)[0] for img in images}
    masks_set = {os.path.splitext(mask)[0] for mask in masks}

    # Ensure enough samples exist
    if len(images_set) < num_samples or len(masks_set) < num_samples:
        raise ValueError(f"Requested {num_samples} samples, but fewer images are available.")

    # Set random seed and select samples
    random.seed(seed)
    selected_files = random.sample(list(images_set), num_samples)  # Convert set to list

    # Copy selected images and masks to new directories
    for file in selected_files:
        img_path = os.path.join(input_images_dir, file + ".png")
        mask_path = os.path.join(input_masks_dir, file + ".png")

        if os.path.exists(img_path) and os.path.exists(mask_path):
            shutil.copy(img_path, os.path.join(output_images_dir, file + ".png"))
            shutil.copy(mask_path, os.path.join(output_masks_dir, file + ".png"))

    print(f"Successfully copied {num_samples} image-mask pairs to new folders.")

def move_samples(input_images_dir, input_masks_dir, output_val_dir, output_test_dir, num_samples_to_move, seed=42):

    """
    Move image-mask pairs into separate validation and test directory trees.

    Input directories must be flat and contain exactly one image and one mask
    per filename stem. The extensions may differ. Original filenames are kept
    under ``output_val_dir/images``, ``output_val_dir/masks``,
    ``output_test_dir/images`` and ``output_test_dir/masks``. A move count of
    zero puts every pair in the validation split.

    Pairing, move count and destination collisions are checked before any
    source file is moved. Filesystem failures during the moves are not rolled
    back automatically.

    - input_images_dir: Directory containing the images.
    - input_masks_dir: Directory containing the masks.
    - output_val_dir: Output directory for the validation dataset.
    - output_test_dir: Output directory for the testing dataset.
    - num_samples_to_move: The number of samples to move from validation to testing.
    - seed: Random seed for reproducibility.
    """

    if isinstance(num_samples_to_move, bool) or not isinstance(num_samples_to_move, int):
        raise ValueError("num_samples_to_move must be a non-negative integer")

    image_dir = Path(input_images_dir).resolve()
    mask_dir = Path(input_masks_dir).resolve()

    def files_by_stem(directory, kind):
        if not directory.is_dir():
            raise ValueError(f"{kind} directory does not exist: {directory}")
        files = {}
        for path in sorted(directory.iterdir()):
            if not path.is_file():
                raise ValueError(f"{kind} directory must contain only files: {path}")
            if path.stem in files:
                raise ValueError(f"duplicate {kind} stem {path.stem!r} in {directory}")
            files[path.stem] = path
        return files

    images = files_by_stem(image_dir, "image")
    masks = files_by_stem(mask_dir, "mask")
    missing_masks = sorted(images.keys() - masks.keys())
    extra_masks = sorted(masks.keys() - images.keys())
    if missing_masks or extra_masks:
        raise ValueError(
            f"image/mask mismatch: missing masks: {missing_masks}; "
            f"masks without images: {extra_masks}"
        )
    if not 0 <= num_samples_to_move <= len(images):
        raise ValueError(
            f"num_samples_to_move must be between 0 and {len(images)}, "
            f"got {num_samples_to_move}"
        )

    combined = [(images[stem], masks[stem]) for stem in sorted(images)]
    random.Random(seed).shuffle(combined)
    split_at = len(combined) - num_samples_to_move
    val_samples = combined[:split_at]
    test_samples = combined[split_at:]

    destinations = [
        (Path(output_val_dir) / "images").resolve(),
        (Path(output_val_dir) / "masks").resolve(),
        (Path(output_test_dir) / "images").resolve(),
        (Path(output_test_dir) / "masks").resolve(),
    ]
    directories = [image_dir, mask_dir, *destinations]
    for i, directory in enumerate(directories):
        for other in directories[:i]:
            if directory == other or directory in other.parents or other in directory.parents:
                raise ValueError(f"source and destination directories must not overlap: {directory}, {other}")

    moves = []
    for samples, image_dest, mask_dest in [
        (val_samples, destinations[0], destinations[1]),
        (test_samples, destinations[2], destinations[3]),
    ]:
        for image_path, mask_path in samples:
            moves.extend([
                (image_path, image_dest / image_path.name),
                (mask_path, mask_dest / mask_path.name),
            ])

    for _, destination in moves:
        if os.path.lexists(destination):
            raise ValueError(f"destination already exists: {destination}")

    # Create all output directories before moving any source files.
    for directory in destinations:
        directory.mkdir(parents=True, exist_ok=True)
    for source, destination in moves:
        shutil.move(str(source), str(destination))

    print(f"Moved {num_samples_to_move} samples to the test dataset. {len(val_samples)} samples remain in the validation dataset.")


def copy_files(src, dst):
    
    """
    Copy files and directories from src to dst, adding new files to the existing folder.
    
    Parameters:
    - src: Path to the source directory containing files to copy.
    - dst: Path to the destination directory where files will be copied.
    """
    
    if not os.path.exists(dst):
        os.makedirs(dst)  # Make sure the destination folder exists
    
    # Get all files in the source folder
    for item in os.listdir(src):
        src_item = os.path.join(src, item)
        dst_item = os.path.join(dst, item)
        
        # If it's a file, copy it to the destination
        if os.path.isfile(src_item):
            shutil.copy2(src_item, dst_item)
        
        # If it's a folder, recursively copy its contents
        elif os.path.isdir(src_item):
            copy_files(src_item, dst_item)

def split_dataset(src_images, src_masks, dst_train_images, dst_train_masks, dst_val_images, dst_val_masks, dst_test_images, dst_test_masks, train_pct, val_pct, test_pct, seed=42):
    
    """
    Split the dataset into training, validation, and test sets, and move the corresponding images and masks to their respective directories.
    It is required that the image and the associated mask have the same name.
    
    Parameters:
    - src_images: Path to the source images.
    - src_masks: Path to the source mask files.
    - dst_train_images: Destination folder for training images.
    - dst_train_masks: Destination folder for training masks.
    - dst_val_images: Destination folder for validation images.
    - dst_val_masks: Destination folder for validation masks.
    - dst_test_images: Destination folder for test images.
    - dst_test_masks: Destination folder for test masks.
    - train_pct: Percentage of the dataset to be used for training.
    - val_pct: Percentage of the dataset to be used for validation.
    - test_pct: Percentage of the dataset to be used for testing.
    - seed: Random seed for reproducibility.
    """

    # Ensure directories exist
    os.makedirs(dst_train_images, exist_ok=True)
    os.makedirs(dst_train_masks, exist_ok=True)
    os.makedirs(dst_val_images, exist_ok=True)
    os.makedirs(dst_val_masks, exist_ok=True)
    os.makedirs(dst_test_images, exist_ok=True)
    os.makedirs(dst_test_masks, exist_ok=True)
    
    # Get list of all image files
    image_files = [f for f in os.listdir(src_images) if os.path.isfile(os.path.join(src_images, f))]
    random.seed(seed)
    random.shuffle(image_files)  # Shuffle the files

    # Calculate the number of files for each set
    total_files = len(image_files)
    train_end = int(total_files * train_pct)
    val_end = train_end + int(total_files * val_pct)

    # Split into train, val, and test sets
    train_files = image_files[:train_end]
    val_files = image_files[train_end:val_end]
    test_files = image_files[val_end:]

    # Move files while ensuring masks exist
    for file in train_files:        
        shutil.copy2(os.path.join(src_images, file), os.path.join(dst_train_images, file))
        shutil.copy2(os.path.join(src_masks, file), os.path.join(dst_train_masks, file))

    for file in val_files:        
        shutil.copy2(os.path.join(src_images, file), os.path.join(dst_val_images, file))
        shutil.copy2(os.path.join(src_masks, file), os.path.join(dst_val_masks, file))

    for file in test_files:
        shutil.copy2(os.path.join(src_images, file), os.path.join(dst_test_images, file))
        shutil.copy2(os.path.join(src_masks, file), os.path.join(dst_test_masks, file))

    print("Dataset split successfully.")

