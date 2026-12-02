"""Shared training label mapping for folder-based classification splits."""


def _holdout_label_remap(train_ids, test_ids, test_dir):
    """Match holdout classes by name rather than by their local folder IDs."""
    unseen = sorted(test_ids.keys() - train_ids.keys())
    if unseen:
        raise ValueError(
            f"Found unseen test classes in {test_dir!s}: {', '.join(unseen)}. "
            "Every test class must also appear in the training directory."
        )
    return {test_id: train_ids[name] for name, test_id in test_ids.items()}
