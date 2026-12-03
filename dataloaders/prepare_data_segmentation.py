# Import required libraries
import os
import re
from collections import OrderedDict
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.model_selection import train_test_split
 
VALID_PAT = "['2', '6', '7', '9', '11', '15', '16', '140', '145', '146', '147', '148', '149', '154', '156']"

# Define regular expressions to extract case, date, slice number, and image shape from file paths
GET_CASE_AND_DATE = re.compile(r"case[0-9]{1,3}_day[0-9]{1,3}")
GET_SLICE_NUM = re.compile(r"slice_[0-9]{1,4}")
SCAN_SLICE_NAME = re.compile(
    r"(?:(?P<case_day>case[0-9]{1,3}_day[0-9]{1,3})_)?"
    r"(?P<slice_id>slice_(?P<number>[0-9]{1,4}))(?=[_.])"
)
IMG_SHAPE = re.compile(r"_[0-9]{1,3}_[0-9]{1,3}_")
 
# Define classes for image segmentation
CLASSES = ["large_bowel", "small_bowel", "stomach"]
 
# Create a mapping of class ID to RGB value
color2id = {
    (0, 0, 0): 0,  # background pixel
    (0, 0, 255): 1,  # Blue - Stomach
    (0, 255, 0): 2,  # Green - Small bowel
    (255, 0, 0): 3,  # Red - Large bowel
}
 
# Reverse map from id to color
id2color = {v: k for k, v in color2id.items()}
 
 
# Function to get all relevant image files in a given directory
def get_folder_files(folder_path, only_IDS):
    all_relevant_imgs_in_case = []
    img_ids = []

    # images\train\case11\case11_day0\scans ['slice_0001_360_310_1.50_1.50.png', 'slice_0002_360_310_1.50_1.50.png',  
    #'slice_0003_360_310_1.50_1.50.png', 'slice_0004_360_310_1.50_1.50.png',...]
    for dir, _, files in os.walk(folder_path):
        if not len(files):
            continue
        # goes over the list of image names
        for file_name in files:
            src_file_path = os.path.join(dir, file_name)

            # creates the file_name of the preprocessed images
            case_day = GET_CASE_AND_DATE.search(src_file_path).group()
            slice_id = GET_SLICE_NUM.search(src_file_path).group()
            image_id = case_day + "_" + slice_id

            # checks if the image_id is present in the only_IDS list
            if image_id in only_IDS:
                all_relevant_imgs_in_case.append(src_file_path)
                img_ids.append(image_id)
                
    # It returns the lists all_relevant_imgs_in_case (containing paths to relevant image files) and img_ids (containing corresponding image IDs).
    return all_relevant_imgs_in_case, img_ids
 
def get_folder_files_2p5d(folder_path, only_IDS, stride=1):
    """Return anchor and forward-neighbor paths in numeric slice order.

    Each directory and case/day is one scan. Stride counts positions among
    its PNG slices, including unlabeled ones. The last slice is repeated at
    the end; only the first slice supplies the annotation ID.
    """
    if stride < 0:
        raise ValueError("2.5D stride must be non-negative")
    selected_ids = only_IDS if type(only_IDS) is set else set(only_IDS)
    image_paths = []
    image_ids = []

    for directory, subdirs, files in os.walk(folder_path):
        subdirs.sort()
        directory_case_day = next(
            (part for part in reversed(os.path.normpath(directory).split(os.sep))
             if GET_CASE_AND_DATE.fullmatch(part)),
            None,
        )
        scans = {}
        for name in files:
            match = SCAN_SLICE_NAME.match(name) if name.lower().endswith(".png") else None
            if match is None:
                continue
            case_day = match["case_day"] or directory_case_day
            if case_day is None:
                continue
            image_id = f"{case_day}_{match['slice_id']}"
            scans.setdefault(case_day, []).append(
                (int(match["number"]), image_id, os.path.join(directory, name))
            )

        for case_day, slices in sorted(scans.items()):
            if not any(image_id in selected_ids for _, image_id, _ in slices):
                continue
            slices.sort(key=lambda entry: entry[0])
            for left, right in zip(slices, slices[1:]):
                if left[0] == right[0]:
                    raise ValueError(f"{directory} ({case_day}): duplicate slice number {left[0]}")

            last = len(slices) - 1
            for index, (_, image_id, _) in enumerate(slices):
                if image_id in selected_ids:
                    image_paths.append([
                        slices[min(index + offset * stride, last)][2] for offset in range(3)
                    ])
                    image_ids.append(image_id)

    return image_paths, image_ids


# Function to decode Run-Length Encoding (RLE) into an image mask
# ref: https://www.kaggle.com/paulorzp/run-length-encode-and-decode
def rle_decode(mask_rle, shape):
    """
    mask_rle: run-length as string formated (start length)
    shape: (height,width) of array to return
    Returns numpy array, 1 - mask, 0 - background
 
    """
    s = np.asarray(mask_rle.split(), dtype=int)
    starts = s[0::2] - 1
    lengths = s[1::2]
    ends = starts + lengths
    img = np.zeros(shape[0] * shape[1], dtype=np.uint8)
    for lo, hi in zip(starts, ends):
        img[lo:hi] = 1
    return img.reshape(shape)  # Needed to align to RLE direction
 
 
# Function to load and convert image from a uint16 to uint8 datatype.
def load_img(img_path):
    # reads the image file specified in img_path.
    # cv2.IMREAD_UNCHANGED indicates that the image is loades as-is
    # The result is stored in img and then coverted to float32.
    img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED).astype(np.float32)
    # pefroms mix-max normalization on the image array.
    # this normalization ensure that the pixel values are withing the range of 8-bit grayscale or RGB mages
    img = (img - img.min()) / (img.max() - img.min()) * 255.0
    # conversion to unit8 (8-bits)
    img = img.astype(np.uint8)
    # checks if the image is grayscale and, if so, converts it to an RGB image by replicating the single-channel
    # (grayscale) image to three channels (R, G, B) using np.tile()
    img = np.tile(img[..., None], [1, 1, 3])  # gray to rgb
  
    return img

# Bound both the pixel data and the number of Python objects retained.
_SLICE_CACHE_BYTES = 8 * 1024 * 1024
_SLICE_CACHE_ENTRIES = 32


def _read_normalized_slice(img_path, anchor_shape=None):
    """Decode one grayscale PNG and apply the existing per-slice scaling."""
    pixels = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
    if pixels is None or pixels.ndim != 2:
        raise ValueError(f"cannot read grayscale 2.5D slice: {img_path}")
    if anchor_shape is not None and pixels.shape != anchor_shape:
        raise ValueError(f"2.5D slice shape differs from its anchor: {img_path}")

    ch = pixels.astype(np.float32)
    lo, hi = ch.min(), ch.max()
    if hi > lo:
        ch = (ch - lo) / (hi - lo) * 255.0
    else:
        ch.fill(0)
    return ch.astype(np.uint8)


class _NormalizedSliceCache:
    """Scan-local LRU for immutable source PNGs during dataset generation."""

    def __init__(self, max_bytes=_SLICE_CACHE_BYTES, max_entries=_SLICE_CACHE_ENTRIES):
        self._max_bytes = max_bytes
        self._max_entries = max_entries
        self._items = OrderedDict()
        self._bytes = 0

    def read(self, img_path, anchor_shape):
        if img_path in self._items:
            ch = self._items[img_path]
            if anchor_shape is not None and ch.shape != anchor_shape:
                raise ValueError(f"2.5D slice shape differs from its anchor: {img_path}")
            self._items.move_to_end(img_path)
            return ch

        ch = _read_normalized_slice(img_path, anchor_shape)
        # Oversized arrays are usable for stacking, but never retained.
        if ch.nbytes <= self._max_bytes and self._max_entries > 0:
            while (self._bytes + ch.nbytes > self._max_bytes
                   or len(self._items) >= self._max_entries):
                _, old = self._items.popitem(last=False)
                self._bytes -= old.nbytes
            self._items[img_path] = ch
            self._bytes += ch.nbytes
        return ch


def _stack_2p5d(img_paths, read_slice):
    if len(img_paths) != 3:
        raise ValueError("2.5D stacking expects exactly three slice paths")

    channels = []
    for img_path in img_paths:
        shape = channels[0].shape if channels else None
        channels.append(read_slice(img_path, shape))
    # stack allocates the output; writing it cannot mutate the cached slices.
    return np.stack(channels, axis=-1)


def load_img_2p5d(img_paths):
    """Load the anchor and its two forward neighbors without retaining slices."""
    return _stack_2p5d(img_paths, _read_normalized_slice)


# Function to convert RGB image to one-hot encoded grayscale image based on color map.
def rgb_to_onehot_to_gray(rgb_arr, color_map=id2color):
    num_classes = len(color_map)
    # creates a new tuple named shape that contains the height and width dimensions of the image followed by
    # the num_classes value as the third dimension. 
    shape = rgb_arr.shape[:2] + (num_classes,)
    # creates a new NumPy array arr filled with zeros, with the shape determined by shape.
    # This array will store the one-hot encoded representations of the input RGB image.
    arr = np.zeros(shape, dtype=np.float32)

    # conversion looop: iterates over each class in the color_map
    for i, cls in enumerate(color_map):
        # one-hot encoding for each class. It reshapes the input RGB image into a 2D array wher each row 
        # represent a pixel and its RGB values. It then compared each pixel's RGB values to the RGB values
        # of the current class in the 'color_map'. If the RGB values match, it assigns a value of 1 to the
        # corresponding position in 'arr' for that class. Finally, it reshaps the result to match the height
        # and width dimensions of the input image.
        # Basically, this array is a 3D matrix (W, H, 4) with 0s and 1s
        arr[:, :, i] = np.all(rgb_arr.reshape((-1, 3)) == color_map[i], axis=1).reshape(shape[:2])

    # performs an argmax operation along the last axis of the arr array, effectively converting the one-hot encoded
    # representation back to grayscale. The result is an array where each pixel is represented by a single integer
    # corresponding to the class label with the highest value in the one-hot encoded representation.
    # Basically, this is a 2D matrix, with value 0 for background, 1 for stomach, 2 for small bowel, and 3 for large bowel
    return arr.argmax(-1)
 
 
def _index_annotation_rows(main_df):
    """Group row positions once, retaining original order and duplicate rows."""
    return main_df.groupby("id", sort=False, observed=True).indices


def _rows_for_image(main_df, file_id, annotation_rows):
    """Read an indexed group, or preserve the standalone writer's lookup."""
    if annotation_rows is None:
        return main_df[main_df["id"] == file_id]
    positions = annotation_rows.get(file_id)
    return main_df.iloc[:0] if positions is None else main_df.iloc[positions]


# Function to create and write image-mask pair for each file path in given directories.
def create_and_write_img_msk(file_paths, file_ids, save_img_dir, save_msk_dir, main_df, mask_rgb, desc=None,
                             *, _annotation_rows=None):
    # iterates over each file_path and file_id pair using zip(file_paths, file_ids), while also displaying a progress bar using tqdm.
    for file_path, file_id in tqdm(zip(file_paths, file_ids), ascii=True, total=len(file_ids), desc=desc, leave=True):
        # loads the image corresponding to the current file_path using the load_img function.
        image = load_img(file_path)

        # Only gather this image's rows; the generation run reuses the same index for all folders.
        IMG_DF = _rows_for_image(main_df, file_id, _annotation_rows)

        # extracts the height and width of the image from its file path using a regular expression and stores them in img_shape_H_W
        img_shape_H_W = list(map(int, IMG_SHAPE.search(file_path).group()[1:-1].split("_")))[::-1]
        # initializes an array mask_image filled with zeros, with a shape determined by the image dimensions (img_shape_H_W) and the number of classes (len(CLASSES)).
        mask_image_color = np.zeros(img_shape_H_W + [len(CLASSES)], dtype=np.uint8)

        # iterates over each class label in CLASSES and retrieves the rows from IMG_DF where the "class" column matches the current class label.
        for i, class_label in enumerate(CLASSES):
            class_row = IMG_DF[IMG_DF["class"] == class_label]

            # If there are rows corresponding to the current class label, it retrieves the segmentation mask as run-length
            # encoded string (rle) from the DataFrame and decodes it using the rle_decode function. It then assigns the 
            # decoded mask to the appropriate channel of mask_image.
            if len(class_row):
                rle = class_row.segmentation.squeeze()
                if not(type(rle) == float):
                    mask_image_color[..., i] = rle_decode(rle, img_shape_H_W) * 255

        # converts the multi-channel one-hot encoded mask to a grayscale image using the rgb_to_onehot_to_gray function.
        mask_image_gray = rgb_to_onehot_to_gray(mask_image_color, color_map=id2color)

        # extracts the case and date information from the file path and the file name.
        FILE_CASE_AND_DATE = GET_CASE_AND_DATE.search(file_path).group()
        # splits the file_path into two parts: the directory path and the file name. It returns these two parts as a tuple (directory_path, file_name)
        FILE_NAME = os.path.split(file_path)[-1]

        # constructs new file names for the image and mask files based on the case, date, and original file name.
        # It then creates the destination paths for saving the image and mask files.
        new_name = FILE_CASE_AND_DATE + "_" + FILE_NAME
 
        dst_img_path = os.path.join(save_img_dir, new_name)
        dst_msk_path_gray = os.path.join(save_msk_dir, new_name)
        
        # writes the image and mask arrays to the corresponding destination paths using cv2.imwrite.
        cv2.imwrite(dst_img_path, image)
        cv2.imwrite(dst_msk_path_gray, mask_image_gray)
        if mask_rgb:
            ROOT_MSK_DIR_RGB = save_msk_dir + "_rgb"
            os.makedirs(ROOT_MSK_DIR_RGB, exist_ok=True)
            dst_msk_path_color = os.path.join(ROOT_MSK_DIR_RGB, new_name)
            cv2.imwrite(dst_msk_path_color, cv2.cvtColor(mask_image_color, cv2.COLOR_RGB2BGR))
 
    return
 
# Function to create and write image-mask pair for each file path in given directories.
def create_and_write_img_msk_2p5d(file_paths, file_ids, save_img_dir, save_msk_dir, main_df, mask_rgb, desc=None,
                                  *, _annotation_rows=None):
    # Input PNGs are static during a scan. Start fresh for each scan and writer call.
    scan = None
    cache = None
    for file_path, file_id in tqdm(zip(file_paths, file_ids), ascii=True, total=len(file_ids), desc=desc, leave=True):
        # Keep the existing validation for malformed triplets before indexing the anchor.
        if len(file_path) != 3:
            raise ValueError("2.5D stacking expects exactly three slice paths")
        scan_key = (os.path.dirname(file_path[0]), file_id.rsplit("_slice_", 1)[0])
        if scan_key != scan:
            scan = scan_key
            cache = _NormalizedSliceCache()
        image = _stack_2p5d(file_path, cache.read)

        # Only gather this image's rows; the generation run reuses the same index for all folders.
        IMG_DF = _rows_for_image(main_df, file_id, _annotation_rows)

        # The mask covers the anchor's decoded pixel grid, regardless of filename padding.
        img_shape_H_W = list(image.shape[:2])
        # initializes an array mask_image filled with zeros, with a shape determined by the image dimensions (img_shape_H_W) and the number of classes (len(CLASSES)).
        mask_image_color = np.zeros(img_shape_H_W + [len(CLASSES)], dtype=np.uint8)

        # iterates over each class label in CLASSES and retrieves the rows from IMG_DF where the "class" column matches the current class label.
        for i, class_label in enumerate(CLASSES):
            class_row = IMG_DF[IMG_DF["class"] == class_label]

            # If there are rows corresponding to the current class label, it retrieves the segmentation mask as run-length
            # encoded string (rle) from the DataFrame and decodes it using the rle_decode function. It then assigns the 
            # decoded mask to the appropriate channel of mask_image.
            if len(class_row):
                rle = class_row.segmentation.squeeze()
                if not(type(rle) == float):
                    mask_image_color[..., i] = rle_decode(rle, img_shape_H_W) * 255

        # converts the multi-channel one-hot encoded mask to a grayscale image using the rgb_to_onehot_to_gray function.
        mask_image_gray = rgb_to_onehot_to_gray(mask_image_color, color_map=id2color)

        # extracts the case and date information from the file path and the file name.
        FILE_CASE_AND_DATE = file_id.rsplit("_slice_", 1)[0]
        # splits the file_path into two parts: the directory path and the file name. It returns these two parts as a tuple (directory_path, file_name)
        FILE_NAME = os.path.split(file_path[0])[-1]

        # constructs new file names for the image and mask files based on the case, date, and original file name.
        # It then creates the destination paths for saving the image and mask files.
        new_name = FILE_CASE_AND_DATE + "_" + FILE_NAME
 
        dst_img_path = os.path.join(save_img_dir, new_name)
        dst_msk_path_gray = os.path.join(save_msk_dir, new_name)
        
        # writes the image and mask arrays to the corresponding destination paths using cv2.imwrite.
        cv2.imwrite(dst_img_path, image)
        cv2.imwrite(dst_msk_path_gray, mask_image_gray)
        if mask_rgb:
            ROOT_MSK_DIR_RGB = save_msk_dir + "_rgb"
            os.makedirs(ROOT_MSK_DIR_RGB, exist_ok=True)
            dst_msk_path_color = os.path.join(ROOT_MSK_DIR_RGB, new_name)
            cv2.imwrite(dst_msk_path_color, cv2.cvtColor(mask_image_color, cv2.COLOR_RGB2BGR))
 
    return

import argparse

def main(dimension, stride, csv, input_dir, output_dir, valid_patients, remove_non_seg, mask_rgb):
    
    # Process input parameters
    print("Dimension:", dimension)
    print("Stride:", stride)
    print("CSV:", csv)
    print("Input Dir:", input_dir)
    print("Output Dir:", output_dir)
    print("Valid Patients:", valid_patients)
    print("Remove Non-Segmented Images:", remove_non_seg)
    print("Mask RGB:", mask_rgb) 
    
    # Set random seed for reproducibility
    np.random.seed(42)

    # Define paths for training dataset and image directory
    TRAIN_CSV = csv

    ORIG_IMG_DIR = input_dir
    CASE_FOLDERS = os.listdir(ORIG_IMG_DIR)

    # Define paths for training and validation image and mask directories
    ROOT_DATASET_DIR = output_dir #+ '_dim' + dimension + '_stride' + str(stride)
    ROOT_TRAIN_IMG_DIR = os.path.join(ROOT_DATASET_DIR, "train", "images")
    ROOT_TRAIN_MSK_DIR = os.path.join(ROOT_DATASET_DIR, "train", "masks")
    ROOT_VALID_IMG_DIR = os.path.join(ROOT_DATASET_DIR, "valid", "images")
    ROOT_VALID_MSK_DIR = os.path.join(ROOT_DATASET_DIR, "valid", "masks")
 
    # Create directories if not already present
    os.makedirs(ROOT_TRAIN_IMG_DIR, exist_ok=True)
    os.makedirs(ROOT_TRAIN_MSK_DIR, exist_ok=True)
    os.makedirs(ROOT_VALID_IMG_DIR, exist_ok=True)
    os.makedirs(ROOT_VALID_MSK_DIR, exist_ok=True)

    # Load the main dataframe from csv file and drop rows with null values, in this way, it only contains relevant images
    if remove_non_seg:
        oDF = pd.read_csv(TRAIN_CSV).dropna(axis=0)
    else:
        oDF = pd.read_csv(TRAIN_CSV)
    # The filtered table stays unchanged throughout this generation run. Share
    # row positions and constant-time anchor membership across every patient.
    annotation_rows = _index_annotation_rows(oDF)
    oIDS = set(annotation_rows)
    
    # Main script execution: for each folder, split the data into training and validation sets, and create/write image-mask pairs.
    if dimension != '2.5d':
        if dimension != '2d':
            print("The dimension is different to the specified ones. Using 2d by default")
        for folder in CASE_FOLDERS:
            files, ids = get_folder_files(folder_path=os.path.join(ORIG_IMG_DIR, folder), only_IDS=oIDS)
            if folder[4:] in valid_patients:
                create_and_write_img_msk(files, ids, ROOT_VALID_IMG_DIR, ROOT_VALID_MSK_DIR, main_df=oDF, mask_rgb=mask_rgb,
                                         desc=f"Valid :: {folder}", _annotation_rows=annotation_rows)
            else:
                create_and_write_img_msk(files, ids, ROOT_TRAIN_IMG_DIR, ROOT_TRAIN_MSK_DIR, main_df=oDF, mask_rgb=mask_rgb,
                                         desc=f"Train :: {folder}", _annotation_rows=annotation_rows)
    else:
        for folder in CASE_FOLDERS:
            files, ids = get_folder_files_2p5d(folder_path=os.path.join(ORIG_IMG_DIR, folder), only_IDS=oIDS, stride=stride)
            if folder[4:] in valid_patients:
                create_and_write_img_msk_2p5d(files, ids, ROOT_VALID_IMG_DIR, ROOT_VALID_MSK_DIR, main_df=oDF, mask_rgb=mask_rgb,
                                         desc=f"Valid :: {folder}", _annotation_rows=annotation_rows)
            else:
                create_and_write_img_msk_2p5d(files, ids, ROOT_TRAIN_IMG_DIR, ROOT_TRAIN_MSK_DIR, main_df=oDF, mask_rgb=mask_rgb,
                                         desc=f"Train :: {folder}", _annotation_rows=annotation_rows)

if __name__ == "__main__":

    import argparse
    import ast

    parser = argparse.ArgumentParser()
    # Define input parameters
    parser.add_argument("-dimension", choices=['2d', '2.5d'], default='2d', help="Choose either '2d' or '2.5d'")
    parser.add_argument("-stride", type=int, default=1,
                        help="Forward stride in sorted slices (non-negative, default 1) for 2.5d")
    parser.add_argument("-csv", type=str, default='data/train.csv', help="Path and file name of the csv file with rle data (default 'data/train.csv'")
    parser.add_argument("-input_dir", type=str, default='images', help="Specify the directory where the input images reside (default 'images')")
    parser.add_argument("-output_dir", type=str, default='output', help="Specify the directory where the images will be stored (default 'output')")
    parser.add_argument("-valid_patients", type=str, default=VALID_PAT, help=f"Specify the list of validation images for inference (default \"{VALID_PAT}\")")
    parser.add_argument("-remove_non_seg", type=int, default=1, help="Remove pictures that are not segmented (default 1)")
    parser.add_argument("-mask_rgb", type=int, default=0, help="Generate masks also in RGB format (default 0)")
    
    args = parser.parse_args()

    # Convert valid_patients argument to a list
    args.valid_patients = ast.literal_eval(args.valid_patients)

    # Check if no arguments are provided, then print help
    #if not any(vars(args).values()):
    if not vars(args):
        parser.print_help()
    else:
        # Call the main function with the parsed arguments
        main(args.dimension, args.stride, args.csv, args.input_dir, args.output_dir, args.valid_patients, args.remove_non_seg, args.mask_rgb)