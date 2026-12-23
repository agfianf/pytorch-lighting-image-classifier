import os
import random
from collections import defaultdict

from rich import print

from config.default import TrainingConfig
from src.schema.config import DataConfig
from src.data_controller.image_store import ImageStore, label_conflicts, split_out_copies
from clearml import Task

# not RANDOM_SEED: runs with different seeds must be validated on the same images. 32 is the default of RANDOM_SEED, so the split stays the one of earlier runs
SPLIT_SEED = 32


def __split_dataset_based_class(images_and_cls_idx, train_ratio, val_ratio, rng):
    """
    Split the dataset into train, validation, and test sets.
    """
    rng.shuffle(images_and_cls_idx)
    num_images = len(images_and_cls_idx)
    train_count = int(train_ratio * num_images)
    val_count = int(val_ratio * num_images)

    train = images_and_cls_idx[:train_count]
    val = images_and_cls_idx[train_count : train_count + val_count] #becare ful
    test = images_and_cls_idx[train_count + val_count :]
    return train, val, test

def __splitting_and_get_metadata(data_mapped:dict, train_ratio:float, val_ratio:float, metadata:dict, is_test_dataset_exist:bool):
    ls_train_dataset, ls_val_dataset, ls_test_dataset = [], [], []
    rng = random.Random(SPLIT_SEED)

    for label_class, ls_images_file_cls_index in data_mapped.items():
        train, val, test = __split_dataset_based_class(ls_images_file_cls_index, train_ratio, val_ratio, rng)

        if is_test_dataset_exist:
            val.extend(test)
            test = []
            
        ls_train_dataset.extend(train)
        ls_val_dataset.extend(val)
        ls_test_dataset.extend(test) # if is_test_dataset_exist `test` will be []
            
        metadata["count"]["train"][label_class] = len(train)
        metadata["count"]["val"][label_class] = len(val)
        metadata["count"]["test"][label_class] = len(test)
    return ls_train_dataset, ls_val_dataset, ls_test_dataset

def __mapping_data_dict(path_dir_section:str, class_names_train:list, store:ImageStore):
    data = defaultdict(list)
    print('🔨 Mapping data...')
    print(class_names_train)
    for index, single_class in enumerate(class_names_train):
        single_class_dir = os.path.join(path_dir_section, single_class)
        if not os.path.isdir(single_class_dir):
            continue  # a test set does not have to hold every class
        # sorted: os.listdir order depends on the filesystem, so without it the seeded shuffle gives a different split on another host or after a fresh download
        ls_img_path = [os.path.join(single_class_dir, f) for f in sorted(os.listdir(single_class_dir))]
        data[single_class] = [(img_path, index) for img_path in store.check_all(ls_img_path)]
    return data


def splitter_dataset(d_dataset:DataConfig, path_dir_train, path_dir_test, store:ImageStore, remove_copies:bool=True):
    """
    Get the list of images and labels.
    return
    - data,
    - train_set, val_set, test_set,
        the_set = [
            (image_path, label),
            (image_path, label),
            (image_path, label),
        ]
    - metadata,
    - class_names_train v
    """
    # vars from config
    train_ratio = d_dataset.ratio_train
    val_ratio = d_dataset.ratio_val
    test_ratio = d_dataset.ratio_test

    ls_class_test = os.listdir(path_dir_test)
    ls_class_train = os.listdir(path_dir_train)

    is_test_dataset_exist = True if len(ls_class_test) > 0 else False    
    if is_test_dataset_exist:
        val_ratio += test_ratio
        test_ratio = 0.0

    class_names_train = sorted([lbl.lower() for lbl in ls_class_train])
    print(f"class_names_train -> {class_names_train}")
    Task.current_task().set_parameter("_autoset/class_names", class_names_train)
    Task.current_task().set_parameter("_autoset/num_class", len(class_names_train))
    # claxss_naxmes_t = sorted([lbl.lower() for lbl in ls_class_test])
    # checking datatest all class is in datatrain
    for lbl in ls_class_test:
        if lbl.lower() not in class_names_train:
            raise ValueError(
                f"⛔⛔ Class {lbl} in test dataset is not in train dataset. Please check your dataset. ⛔⛔"
            )
    print("✅✅ All class in test dataset is in train dataset. ✅✅")

    metadata = {
        "class_names": class_names_train,
        "ratio": [train_ratio, val_ratio, test_ratio],
        "count": {
            "train": {},
            "val": {},
            "test": {},
        },
        "count_section": {
            "train": 0,
            "val": 0,
            "test": 0,
        },
    }

    # check all images can be read and collect them
    data_train_mapped = __mapping_data_dict(
        path_dir_section=path_dir_train, 
        class_names_train=class_names_train,
        store=store
    )
    ls_train_dataset, ls_val_dataset, ls_test_dataset = __splitting_and_get_metadata(
        data_mapped=data_train_mapped,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        metadata=metadata, # ❗ be careful here metadata just updated
        is_test_dataset_exist=is_test_dataset_exist
    ) 


    if is_test_dataset_exist:
        data_test_mapped = __mapping_data_dict(path_dir_test, class_names_train, store)
        for label_class, ls_images_file_cls_index in data_test_mapped.items():
            metadata["count"]["test"][label_class] = len(ls_images_file_cls_index)
            ls_test_dataset.extend(ls_images_file_cls_index)

    # an image in both training and validation/test makes the result look better than the model is
    ls_train_dataset, copies = split_out_copies(ls_train_dataset, ls_val_dataset + ls_test_dataset, store.digests)
    ls_train_dataset, metadata["copies_removed"] = (ls_train_dataset, copies) if remove_copies else (ls_train_dataset + copies, [])
    metadata["copies_found"] = len(copies)
    metadata["label_conflicts"] = label_conflicts(ls_train_dataset + copies + ls_val_dataset + ls_test_dataset, store.digests)
    metadata["classes_emptied"] = []
    for label_class, before in metadata["count"]["train"].items():
        index = class_names_train.index(label_class)
        left = sum(1 for _, label in ls_train_dataset if label == index)
        metadata["count"]["train"][label_class] = left
        if before and not left:
            metadata["classes_emptied"].append(label_class)
    if copies:
        print(f"⚠️ {len(copies)} training images are identical to a validation or test image: " + ("removed from training" if remove_copies else "KEPT, so the results are too good (4_Custom/remove_copies is off)"))
    if metadata["label_conflicts"]:
        print(f"⚠️ {len(metadata['label_conflicts'])} images appear with more than one label, see the table 'Data check'")

    # metadata
    metadata["count_section"]["train"] = len(ls_train_dataset)
    metadata["count_section"]["val"] = len(ls_val_dataset)
    metadata["count_section"]["test"] = len(ls_test_dataset)

    print({k: metadata[k] for k in ("class_names", "ratio", "count", "count_section", "copies_found")})
    return data_train_mapped, ls_train_dataset, ls_val_dataset, ls_test_dataset, metadata
