"""
Contains common classes for training and testing a PyTorch models.
"""

import torch
import gc
import numpy as np
import warnings
import sys
import torch.nn.functional as F
from pathlib import Path
from numbers import Integral
from sklearn.metrics import precision_recall_curve, roc_curve, auc

import warnings
warnings.filterwarnings("ignore")

class Colors:
    # Console escape codes
    BLACK = '\033[30m'
    BLUE = '\033[34m'
    ORANGE = '\033[38;5;214m'
    GREEN = '\033[32m'
    RED = '\033[31m'
    YELLOW = '\033[38;2;255;215;0m' #'\033[33m'
    MAGENTA = '\033[35m'
    CYAN = '\033[36m'
    WHITE = '\033[37m'
    LIGHT_GRAY = '\033[37;1m'
    DARK_GRAY = '\033[90m'
    LIGHT_BLUE = '\033[94m'
    LIGHT_GREEN = '\033[92m'
    LIGHT_RED = '\033[91m'
    LIGHT_YELLOW = '\033[93m'
    LIGHT_MAGENTA = '\033[95m'
    LIGHT_CYAN = '\033[96m'

    # Matplotlib compatible color names
    MATPLOTLIB_COLORS = {
        'black': '#000000',
        'off-black': '#1e1e1e',
        'blue': '#1f77b4',
        'orange': '#FFA500',
        'green': '#008000',
        'red': '#FF0000',
        'yellow': '#FFD700',
        'magenta': '#FF00FF',
        'cyan': '#00FFFF',
        'white': '#FFFFFF',
        'light_gray': '#D3D3D3',
        'dark_gray': '#A9A9A9',
        'very_dark_gray': '#1e1e1e',
        'light_blue': '#ADD8E6',
        'light_green': '#32CD32',
        'light_red': '#FF6347',
        'light_yellow': '#FFFACD',
        'light_magenta': '#EE82EE',
        'light_cyan': '#E0FFFF'
    	}
    
    # Linewidth
    LINEWIDTH = 2

    @staticmethod
    def get_console_color(color_name):
        # Return console escape code
        return getattr(Colors, color_name.upper(), '')

    @staticmethod
    def get_matplotlib_color(color_name):
        # Return Matplotlib-compatible hex color
        return Colors.MATPLOTLIB_COLORS.get(color_name.lower(), '#000000')  # Default to black
    
    @staticmethod
    def get_linewidth():
        # Return linewidth
        return Colors.LINEWIDTH

# Logger class
class Logger:

    """
    Logger class to handle console messages with color-coded tags.
    Supports 'light' and 'dark' themes, and verbosity control.

    Attributes:
        theme (str): The current theme, either 'light' or 'dark'.
        log_verbose (bool): If True, messages are printed; otherwise, suppressed.
        info_tag (str): Colored tag for info messages.
        warning_tag (str): Colored tag for warning messages.
        error_tag (str): Colored tag for error messages.
    """

    def __init__(self, theme: str='light', log_verbose: bool=True):
    
        """
        Initializes the Logger with a theme and verbosity setting.

        Args:
            theme (str): Either 'light' or 'dark'. Defaults to 'light'.
            log_verbose (bool): Enable or disable logging. Defaults to True.
        """

        # Ensure theme is valid
        if theme.lower() not in ['light', 'dark']:
            self.theme = 'light'
        else:
            self.theme = theme

        # Reset console color after each tag
        reset = '\033[0m'

        # Define colored tags depending on the theme
        if self.theme == 'light':
            self.info_tag =    f"{Colors.GREEN}[INFO]{Colors.BLACK}{reset}"
            self.warning_tag = f"{Colors.ORANGE}[WARNING]{Colors.BLACK}{reset}"
            self.error_tag =   f"{Colors.RED}[ERROR]{Colors.BLACK}{reset}"
        else:
            self.info_tag =    f"{Colors.GREEN}[INFO]{Colors.WHITE}{reset}"
            self.warning_tag = f"{Colors.ORANGE}[WARNING]{Colors.WHITE}{reset}"
            self.error_tag =   f"{Colors.LIGHT_RED}[ERROR]{Colors.WHITE}{reset}"

        # Verbosity control
        self.log_verbose = log_verbose

    def info(self, message: str):        
        if self.log_verbose:
            print(f"{self.info_tag} {message}")

    def warning(self, message: str):        
        if self.log_verbose:
            print(f"{self.warning_tag} {message}") #, file=sys.stderr)

    def error(self, message: str):        
        if self.log_verbose:
            print(f"{self.error_tag} {message}") #, file=sys.stderr)
        raise ValueError(message)


def _recall_metric_array(values):
    """Accept arrays, tensors and lists of batched tensors from the engines."""
    if isinstance(values, (list, tuple)) and values and all(torch.is_tensor(item) for item in values):
        values = torch.cat(values) if values[0].ndim else torch.stack(values)
    if torch.is_tensor(values):
        return values.detach().cpu().numpy()
    return np.asarray(values)


def _validate_recall_target(target):
    if not 0 <= target <= 1:
        raise ValueError("Recall target must be between 0 and 1.")


def _recall_metric_inputs(y_true, scores, score_ndim):
    y_true = _recall_metric_array(y_true)
    scores = _recall_metric_array(scores)
    if y_true.ndim != 1 or scores.ndim != score_ndim or y_true.shape[0] != scores.shape[0]:
        raise ValueError("Expected one label per row of scores with matching sample counts.")
    num_classes = 2 if score_ndim == 1 else scores.shape[1]
    if not num_classes or not np.isin(y_true, np.arange(num_classes)).all():
        raise ValueError("Labels must be integer class indices within the score columns.")
    if not np.isfinite(scores).all():
        raise ValueError("Scores must be finite.")
    return y_true, scores


def _binary_recall_threshold(positives, scores, recall_target):
    if not positives.any():
        return None
    if recall_target == 0:
        # +inf is above every finite score, so no sample is predicted positive.
        return float("inf")

    _, recall, thresholds = precision_recall_curve(positives, scores)
    # PR appends a terminal recall value without a threshold. The preceding
    # values are already aligned with the ascending thresholds.
    indices = np.flatnonzero(recall[:-1] >= recall_target)
    return float(thresholds[indices[-1]])


# Common utility class
class Common(Logger):

    """
    A class containing utility functions for classification tasks.
    """

    def __init__(self, theme: str='light', log_verbose: bool=True):
        super().__init__(theme=theme, log_verbose=log_verbose)

    def sec_to_min_sec(self, seconds):

        """
        Converts seconds to a formatted string in minutes and seconds.
        """

        if not isinstance(seconds, (int, float)) or seconds < 0:
            self.error("Input must be a non-negative number.")
            return None
                    
        minutes = int(seconds // 60)
        remaining_seconds = int(seconds % 60)

        return f"{str(minutes).rjust(3)}m{str(remaining_seconds).zfill(2)}s"

    def calculate_accuracy(self, y_true, y_pred):

        """
        Calculates accuracy between truth labels and predictions.
        """

        if len(y_true) != len(y_pred):
            self.error(f"Length of y_true and y_pred for accuracy calculation must be the same.")

        return torch.eq(y_true, y_pred).sum().item() / len(y_true)
    
    @staticmethod
    def _f1_cpu_histograms(y_true, y_pred, num_classes, average):
        """Count each CPU label once, retaining the public F1 arithmetic and reductions."""
        truth = y_true.numpy()
        pred = y_pred.numpy()
        matches = truth == pred

        # Ignore out-of-range IDs one side at a time: an invalid prediction still
        # counts as a miss for its in-range target, and the converse still counts
        # as a false positive for an in-range prediction.
        if average == "micro":
            truth_valid = (truth >= 0) & (truth < num_classes)
            pred_valid = (pred >= 0) & (pred < num_classes)
            tp = np.count_nonzero(truth_valid & matches)
            pred_total = np.count_nonzero(pred_valid)
            true_total = np.count_nonzero(truth_valid)
            precision = tp / pred_total if pred_total > 0 else 0
            recall = tp / true_total if true_total > 0 else 0
            return 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

        if num_classes <= 2:
            # At binary scale, direct counts avoid the index copies required by
            # bincount. This also keeps long two-class evaluations fast.
            counts = []
            for label in range(num_classes):
                is_true = truth == label
                counts.append((np.count_nonzero(is_true), np.count_nonzero(pred == label),
                               np.count_nonzero(is_true & matches)))
            true_counts, pred_counts, tp_counts = np.asarray(counts).T
        else:
            truth_valid = (truth >= 0) & (truth < num_classes)
            pred_valid = (pred >= 0) & (pred < num_classes)
            true_counts = np.bincount(truth[truth_valid], minlength=num_classes)
            pred_counts = np.bincount(pred[pred_valid], minlength=num_classes)
            tp_counts = np.bincount(truth[truth_valid & matches], minlength=num_classes)

        # Match the original operation order in float64, then reduce the same
        # float32 per-class scores with PyTorch. Avoid the algebraically equivalent
        # 2*TP/(pred+true): rounding near class-score ties can differ.
        precision = np.divide(tp_counts, pred_counts, out=np.zeros(num_classes), where=pred_counts > 0)
        recall = np.divide(tp_counts, true_counts, out=np.zeros(num_classes), where=true_counts > 0)
        combined = precision + recall
        scores = np.divide(2 * (precision * recall), combined, out=np.zeros(num_classes), where=combined > 0)
        f1_scores = torch.tensor(scores, dtype=torch.float)

        if average == "macro":
            return f1_scores.mean().item()

        class_counts = torch.tensor(true_counts, dtype=torch.float)
        total_samples = class_counts.sum()
        return (f1_scores * (class_counts / total_samples)).sum().item() if total_samples > 0 else 0

    def calculate_f1_score(self, y_true, y_pred, num_classes, average="macro"):

        """
        Calculates the F1 score for multi-class classification.

        Args:
            y_true (torch.Tensor): Ground truth labels (shape: [batch_size]).
            y_pred (torch.Tensor): Predicted labels (shape: [batch_size]).
            num_classes (int): Number of classes.
            average (str): 'macro' for macro-average, 'weighted' for weighted-average, 'micro' for micro-average.

        Returns:
            float: Computed F1 score.
        """

        if len(y_true) != len(y_pred):
            self.error(f"Length of y_true and y_pred for F1-score calculation must be the same.")

        # Convert tensors to integer labels
        y_true = y_true.int()
        y_pred = y_pred.int()
        classes = range(num_classes)
        # Native training/validation already collect 1D CPU labels for metrics.
        # Leave accelerator tensors and legacy broadcasting behavior unchanged.
        if (
            classes.stop > 0 and average in ("macro", "weighted", "micro")
            and type(y_true) is torch.Tensor and type(y_pred) is torch.Tensor
            and y_true.ndim == y_pred.ndim == 1
            and y_true.device.type == y_pred.device.type == "cpu"
            and y_true.layout == y_pred.layout == torch.strided
            and not y_true.is_neg() and not y_pred.is_neg()
        ):
            return self._f1_cpu_histograms(y_true, y_pred, classes.stop, average)

        f1_scores = []

        # Calculate metrics per class
        for class_idx in classes:
            tp = torch.sum((y_true == class_idx) & (y_pred == class_idx)).item()
            fp = torch.sum((y_true != class_idx) & (y_pred == class_idx)).item()
            fn = torch.sum((y_true == class_idx) & (y_pred != class_idx)).item()

            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0

            f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
            f1_scores.append(f1)

        f1_scores = torch.tensor(f1_scores, dtype=torch.float)

        # Calculate the average
        if average == "macro":
            return torch.mean(f1_scores).item()
        elif average == "weighted":
            class_counts = torch.tensor([(y_true == i).sum().item() for i in classes], dtype=torch.float)
            total_samples = class_counts.sum()
            return (f1_scores * (class_counts / total_samples)).sum().item() if total_samples > 0 else 0
        elif average == "micro":
            total_tp = sum(torch.sum((y_true == i) & (y_pred == i)).item() for i in classes)
            total_fp = sum(torch.sum((y_true != i) & (y_pred == i)).item() for i in classes)
            total_fn = sum(torch.sum((y_true == i) & (y_pred != i)).item() for i in classes)

            precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
            recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0

            return 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

        else:
            self.error("Invalid value for 'average'. Choose 'macro', 'weighted', or 'micro'.")

    @staticmethod
    def calculate_threshold_at_recall(y_true, y_probs, recall_target=0.95):
        """Return the highest threshold giving at least the target recall.

        Binary labels use 1 for positives and 0 for negatives. A sample is
        positive when its score is at least the threshold. Return infinity
        for a zero recall target, or None if no positives are available.
        """
        _validate_recall_target(recall_target)
        y_true, y_probs = _recall_metric_inputs(y_true, y_probs, score_ndim=1)
        return _binary_recall_threshold(y_true == 1, y_probs, recall_target)

    @staticmethod
    def calculate_thresholds_at_recall(y_true, y_pred_probs, recall_target=0.95):
        """Return one-vs-rest thresholds in score-column order.

        A class with no positive examples gets None; zero target recall uses
        infinity for classes with positives.
        """
        _validate_recall_target(recall_target)
        y_true, scores = _recall_metric_inputs(y_true, y_pred_probs, score_ndim=2)
        return [
            _binary_recall_threshold(y_true == class_idx, scores[:, class_idx], recall_target)
            for class_idx in range(scores.shape[1])
        ]

    def calculate_fpr_at_recall(self, y_true, y_pred_probs, recall_threshold):
        """Return the macro FPR at or above the target recall.

        Average one-vs-rest classes with both positive and negative examples.
        Return NaN if no class has enough support to define the metric.
        """
        _validate_recall_target(recall_threshold)
        y_true, scores = _recall_metric_inputs(y_true, y_pred_probs, score_ndim=2)
        fpr_per_class = []
        for class_idx in range(scores.shape[1]):
            positives = y_true == class_idx
            negatives = ~positives
            if not positives.any() or not negatives.any():
                continue
            class_scores = scores[:, class_idx]
            threshold = _binary_recall_threshold(positives, class_scores, recall_threshold)
            fpr_per_class.append(np.mean(class_scores[negatives] >= threshold))

        return float(np.mean(fpr_per_class)) if fpr_per_class else float("nan")

    def calculate_pauc_at_recall(self, y_true, y_pred_probs, recall_threshold=0.80, num_classes=None):
        """Return the macro partial ROC area for FPR <= 1 - recall_threshold.

        The parameter name is retained for compatibility. This is the
        unnormalized area over a low false-positive-rate interval, not the
        area above a recall floor. A setting of 1 gives a zero-width interval;
        a setting of 0 gives full ROC AUC. By default all score columns are
        included; an explicit num_classes selects the leading columns.
        Classes without positives or negatives are excluded. Return NaN if
        no class has enough support.
        """
        _validate_recall_target(recall_threshold)
        y_true, scores = _recall_metric_inputs(y_true, y_pred_probs, score_ndim=2)
        if num_classes is None:
            num_classes = scores.shape[1]
        if not isinstance(num_classes, Integral) or not 1 <= num_classes <= scores.shape[1]:
            raise ValueError("num_classes must be an integer between 1 and the number of score columns.")

        max_fpr = 1.0 - recall_threshold
        partial_auc_values = []
        for class_idx in range(num_classes):
            positives = y_true == class_idx
            if not positives.any() or positives.all():
                continue
            if max_fpr == 0:
                partial_auc_values.append(0.0)
                continue

            fpr, tpr, _ = roc_curve(positives, scores[:, class_idx])
            stop = np.searchsorted(fpr, max_fpr, side="right")
            if stop < len(fpr):
                # Keep the historical linear interpolation at the upper FPR bound.
                tpr_at_limit = np.interp(max_fpr, fpr[stop - 1:stop + 1], tpr[stop - 1:stop + 1])
                fpr = np.append(fpr[:stop], max_fpr)
                tpr = np.append(tpr[:stop], tpr_at_limit)
            partial_auc_values.append(auc(fpr, tpr))

        return float(np.mean(partial_auc_values)) if partial_auc_values else float("nan")

    def calculate_r2(self, y_true, y_pred):

        """
        Compute the R² (coefficient of determination) score using PyTorch tensors.

        The R² score indicates how well the predicted values approximate the actual values.
        - R² = 1: perfect prediction
        - R² = 0: predictions are as good as predicting the mean
        - R² < 0: model performs worse than predicting the mean

        Parameters:
        ----------
        y_true : torch.Tensor
            Ground truth values (actual targets).
        y_pred : torch.Tensor
            Predicted values by the model.

        Returns:
        -------
        r2 : float
            The R² score.
        """

        # Residual sum of squares
        ss_res = torch.sum((y_true - y_pred) ** 2)

        # Total sum of squares
        ss_tot = torch.sum((y_true - torch.mean(y_true)) ** 2)

        # R² score
        return 1 - ss_res / ss_tot
    
    def calculate_mask_similarity(self, y_true, y_pred, metric='dice', num_classes=4, from_logits=True, eps=1e-6, reduction='mean'):

        """
        Computes the Dice Coefficient for binary or multi-class segmentation.
        """

        # Check that the dimensions of y_true and y_pred are the same
        if len(y_true) != len(y_pred):
            self.error(f"Length of y_true and y_pred for Dice coefficient calculation must be the same.")
        
        # Ensure the inputs are 4D: [batch_size, channels, height, width]
        if y_true.dim() != 4:
            y_true = y_true.unsqueeze(0)
        
        if y_pred.dim() != 4:
            y_pred = y_pred.unsqueeze(0)

        # Apply softmax for multi-class segmentation
        if from_logits:
            y_pred = torch.softmax(y_pred, dim=1) if self.num_classes > 1 else torch.sigmoid(y_pred)

        # Ensure ground truth is float for stability
        y_true = y_true.float()

        # Binary case (num_classes == 1)
        if num_classes == 1:
            
            # Compute intersection and union
            intersection = torch.sum(y_true * y_pred, dim=(2, 3))
            if metric == 'dice':
                union = torch.sum(y_true, dim=(2, 3)) + torch.sum(y_pred, dim=(2, 3))
            elif metric == 'iou':
                union = torch.sum(y_true, dim=(2, 3)) + torch.sum(y_pred, dim=(2, 3)) - intersection

        # Multi-class case (num_classes > 1)
        else:
            # Convert predictions to one-hot-like representation
            y_pred_one_hot = F.one_hot(torch.argmax(y_pred, dim=1), num_classes=self.num_classes)
            y_pred_one_hot = y_pred_one_hot.permute(0, 3, 1, 2).float()  # Shape (B, C, H, W)

            # Compute intersection and union
            intersection = torch.sum(y_true * y_pred_one_hot, dim=(2, 3))
            if metric == 'dice':
                union = torch.sum(y_true, dim=(2, 3)) + torch.sum(y_pred_one_hot, dim=(2, 3))
            elif metric == 'iou':
                union = torch.sum(y_true, dim=(2, 3)) + torch.sum(y_pred_one_hot, dim=(2, 3)) - intersection

        # Compute metric
        if metric == 'dice':
            output = (2. * intersection + eps) / (union + eps)
        elif metric == 'iou':
            output = (intersection + eps) / (union + eps)
        if torch.any(output < 0) or torch.any(output > 1):
            self.warning(f"Mask similarity: {metric} coefficient out of range for class.")
        output = torch.clamp(output, 0.0, 1.0)
            
        # Reduce across classes
        if reduction == 'mean':
            return output.mean().item()
        elif reduction == 'sum':
            return output.sum().item()
        else:
            return output.cpu()
    
    def get_predictions(self, output):
        if isinstance(output, torch.Tensor):
            return output.contiguous()        
        elif hasattr(output, "logits"):
            return output.logits.contiguous()

        else:
            self.error(f"Unexpected model output type: {type(output)}")

    def _batched_predictions(self, model, dataloader, convert=None):
        """Predict from yielded batches, resolving compatibility on the first one."""
        try:
            total = len(dataloader)
        except TypeError:
            total = None  # Iterable datasets may not have a known size.

        inference_context = torch.inference_mode
        squeeze_audio = False
        predictions = []

        def first_forward(X):
            nonlocal inference_context
            try:
                with inference_context():
                    return model(X)
            except RuntimeError as exc:
                message = str(exc).lower()
                if inference_context is not torch.inference_mode or not any(
                    marker in message for marker in ("inference mode", "inference tensor", "inference_mode")
                ):
                    raise
                self.warning("Model failed in inference mode; retrying with torch.no_grad().")
                inference_context = torch.no_grad
                with inference_context():
                    return model(X)

        def predict_to_cpu(output):
            prediction = self.get_predictions(output)
            return (convert(prediction) if convert is not None else prediction).cpu()

        self.info("Making predictions...")
        with torch.no_grad():
            for _, data in self._progress_bar(dataloader=dataloader, total=total, stage="inference"):
                X = self._squeeze(data[0].to(self.device))
                can_squeeze = X.ndim == 3 and X.shape[1] == 1
                if not predictions:
                    try:
                        output = first_forward(X)
                    except (RuntimeError, ValueError) as exc:
                        message = str(exc).lower()
                        shape_error = any(
                            marker in message for marker in ("shape", "dimension", "input size", "input rank")
                        ) or ("input to conv1d" in message and "got input of size:" in message)
                        if not can_squeeze or not shape_error:
                            raise
                        self.warning("Retrying prediction without the singleton waveform channel.")
                        output = first_forward(X.squeeze(1))
                        squeeze_audio = True
                    with inference_context():
                        predictions.append(predict_to_cpu(output))
                    del output
                else:
                    with inference_context():
                        if squeeze_audio and can_squeeze:
                            X = X.squeeze(1)
                        predictions.append(predict_to_cpu(model(X)))

        if not predictions:
            self.error("Prediction dataloader yielded no batches.")
        return torch.cat(predictions)

    
    def clear_cuda_memory(self, var_names, namespace):
        """Clears listed variable names and empties CUDA cache."""
        if torch.cuda.is_available():
            for name in var_names:
                if name in namespace:
                    del namespace[name]
            gc.collect()
            torch.cuda.empty_cache()

    def save_model(self, model: torch.nn.Module, target_dir: str, model_name: str):

        """Saves a PyTorch model to a target directory.

        Args:
            model: A target PyTorch model to save.
            target_dir: A directory for saving the model to.
            model_name: A filename for the saved model. Should include
            ".pth", ".pt", ".pkl", ".h5", or ".torch" as the file extension.

        Example usage:
            save_model(model=model_0,
                    target_dir="models",
                    model_name="05_going_modular_tingvgg_model.pth")
        """

        # Create target directory
        target_dir_path = Path(target_dir)
        target_dir_path.mkdir(parents=True,
                            exist_ok=True)

        # Define the list of valid extensions
        valid_extensions = [".pth", ".pt", ".pkl", ".h5", ".torch"]

        # Create model save path
        assert any(model_name.endswith(ext) for ext in valid_extensions), f"model_name should end with one of {valid_extensions}"
        model_save_path = Path(target_dir) / model_name

        # Save the model state_dict()
        self.info(f"Saving best model to: {model_save_path}")
        torch.save(obj=model.state_dict(), f=model_save_path)


    def load_model(self, model: torch.nn.Module, target_dir: str, model_name: str):
        
        """Loads a PyTorch model from a target directory.

        Args:
            model: A target PyTorch model to load.
            target_dir: A directory where the model is located.
            model_name: The name of the model to load. Should include
            ".pth", ".pt", ".pkl", ".h5", or ".torch" as the file extension.

        Example usage:
            model = load_model(model=model,
                            target_dir="models",
                            model_name="model.pth")

        Returns:
        The loaded PyTorch model.
        """

        # Define the list of valid extensions
        valid_extensions = [".pth", ".pt", ".pkl", ".h5", ".torch"]

        # Create model save path
        assert any(model_name.endswith(ext) for ext in valid_extensions), f"model_name should end with one of {valid_extensions}"
        model_save_path = Path(target_dir) / model_name

        # Load the model
        self.info(f"Loading model from: {model_save_path}")
        # Read weights on CPU; load_state_dict copies them into the model's existing device.
        model.load_state_dict(torch.load(model_save_path, map_location="cpu", weights_only=True))
        
        return model

    def encode_ordinary_regression(self, label, num_classes=100):
        # label in range 1–100 → target vector of length 99
        return torch.FloatTensor([1 if i < label - 1 else 0 for i in range(num_classes - 1)])
    
    def decode_ordinary_regression(self, logits):
        # logits → sigmoid → binary decisions
        probs = torch.sigmoid(logits)
        return (probs > 0.5).sum(dim=1) + 1

        
