import random
import sys
import traceback

import albumentations as al
import lightning.pytorch as pl
import plotly.graph_objects as go
import torch
import torchvision.transforms as transforms
from clearml import Task
from PIL import Image
from rich import print
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import transforms as tr

from src.augment.autosegment import ClassificationPresetTrain
from src.augment.custom import CustomAugmentation
from src.data_controller.downloader.manager import DownloaderManager
from src.data_controller.eager_loader import EagerDataLoader
from src.data_controller.image_store import ImageStore
from src.data_controller.manipulator.splitter_dataset import splitter_dataset
from src.schema.config import DataConfig, ModelConfig, TrainConfig, CustomConfig
import os

import cv2

# One OpenCV thread per process: many DataLoader workers already run in parallel. Set it here, before any OpenCV call: calling it inside a forked worker after the parent has used OpenCV crashes the worker (segfault, seen on Server 3 2026-12-18).
cv2.setNumThreads(1)


def _env_number(name: str, default: float, cast=float):
    """Read a numeric env override; a malformed value falls back to the default with a warning instead of crashing."""
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return cast(raw.strip())
    except ValueError:
        print(f"⚠️ ignoring {name}={raw!r}: not a number, using the default")
        return default


def _dataloader_workers() -> int:
    """Train workers: env DATALOADER_WORKERS, else up to 12, leaving 2 CPUs free."""
    env = _env_number("DATALOADER_WORKERS", None, int)
    if env is not None:
        return max(0, env)
    try:
        n_cpu = len(os.sched_getaffinity(0))
    except AttributeError:
        n_cpu = os.cpu_count() or 1
    return max(1, min(12, n_cpu - 2))


def _worker_init(worker_id: int) -> None:
    """Undo the CPU pinning that forked workers inherit after `import torch`.

    On Server 3 (torch 2.0 + libiomp5/libgomp) every forked child is pinned to CPU 0-1, which is one physical core, so all workers shared one core. Give each worker the CPUs of the main process, not every CPU, so a job confined with taskset or a cpuset stays inside it.
    """
    if hasattr(os, "sched_setaffinity"):
        try:
            os.sched_setaffinity(0, os.sched_getaffinity(os.getppid()))
        except OSError:
            pass


def _decode_cache_max_bytes() -> int:
    return int(_env_number("DECODE_CACHE_MAX_GB", 8.0) * 1024**3)


class ImageDatasetBinsho(Dataset):
    def __init__(self, data, transform, classes, aug_type, store: ImageStore):
        self.data = data
        self.classes = classes
        self.aug_type = aug_type
        self.store = store
        self.transform = al.Compose(transform) if aug_type == 'custom' else tr.Compose(transform)

    def __len__(self):
        return len(self.data)

    def __read_data(self, fp_img):
        x_image = self.store.get(fp_img)  # RGB, already input_size x input_size
        if self.aug_type == 'custom':
            return self.transform(image=x_image)["image"]
        return self.transform(Image.fromarray(x_image))

    def __getitem__(self, index):
        fp_img, y = self.data[index]
        y_label = torch.tensor(int(y))
        x_image = self.__read_data(fp_img=fp_img)
        return x_image, y_label


class ImageDataModule(pl.LightningDataModule):
    def __init__(self, d_train:TrainConfig, d_dataset:DataConfig, d_model:ModelConfig, d_custom:CustomConfig=None):
        super().__init__()
        self.prepare_data_has_downloaded = False
        self.d_dataset:DataConfig = d_dataset
        self.d_train:TrainConfig = d_train
        self.d_model:ModelConfig = d_model
        self.d_custom_config:CustomConfig = d_custom

        self.data_dir = d_dataset.dir_dataset_train
        
        self.batch_size = d_train.batch
        self._mean_std = None
        self.store = ImageStore(
            input_size=d_model.input_size,
            max_bytes=_decode_cache_max_bytes(),
            enabled=os.environ.get("DECODE_CACHE", "1") != "0",
        )
        self.num_workers = _dataloader_workers()
        self.num_workers_eval = max(1, self.num_workers // 2) if self.num_workers else 0
        print(f"dataloader workers: train={self.num_workers} eval={self.num_workers_eval}")
        self.path_yaml_dataset = d_dataset.yaml_path
        self.test_local_path = "/workspace/current_dataset_test"
        self.ls_test_map_dedicated = None
    
    def __select_augment(self, viz_mode=False):
        if self.d_dataset.augment_type not in ['custom', 'ra', 'ta_wide', 'augmix', 'imagenet', 'cifar10', 'svhn']:
            raise Exception("your augment type not provide")

        if self.d_dataset.augment_type == 'custom':
            return CustomAugmentation(
                input_size=self.d_model.input_size,
                viz_mode=viz_mode
            )
        else:
            d_params = self.d_dataset.augment_preset_train.dict()
            d_params["input_size"] = self.d_model.input_size
            return ClassificationPresetTrain(
                viz_mode=viz_mode,
                auto_augment_policy=self.d_dataset.augment_type,
                **d_params
            )



    # -------------------------- Main Function --------------------------
    def prepare_data(self) -> None:
        # set clearml and download the data
        self.augment = self.__select_augment(viz_mode=False)

        if not self.prepare_data_has_downloaded:
            # self.__cleaning_old_data()

            try:
                """
                    purpose:
                    1. download data as dir tree
                    2. self.data_dir = self.conf.data.dir
                    self.ls_train_set = [(fp_img, y), ..., ...]
                    self.ls_val_set  = [(fp_img, y), ..., ...]
                    self.ls_test_set  = [(fp_img, y), ..., ...]
                    there 4 type of dataset input will fetch:
                    1. single link s3
                    2. dict data (coming from pipeline) [NOT YET DONE]
                    3. yaml file
                    4. id dataset clearml
                """
                
                # Download
                from src.utils.utils import read_yaml
                print("yaml_path:", self.d_dataset.yaml_path)

                output_dir_train, output_dir_test = DownloaderManager().fetch(
                    input_dataset=self.d_dataset.yaml_path,
                    output_dir=self.d_dataset.dir_dataset_train,
                    exclude_tags=self.d_custom_config.tags_exclude,
                    tags_to_class=self.d_custom_config.tags_to_class
                )
                
                (
                    self.data_train_mapped, 
                    self.ls_train_dataset, 
                    self.ls_val_dataset, 
                    self.ls_test_dataset, 
                    self.d_metadata
                ) =  splitter_dataset(
                    d_dataset=self.d_dataset,
                    path_dir_train=output_dir_train,
                    path_dir_test=output_dir_test,
                    store=self.store,
                    remove_copies=self.d_custom_config.remove_copies,
                )
                
                self.classes_name = self.d_metadata.get('class_names')
                self.__log_distribution_data_clearml(self.d_metadata)
                self.__log_data_check(self.d_metadata)
                emptied = self.d_metadata["classes_emptied"]
                if emptied and self.d_custom_config.mode == "training":
                    raise ValueError(f"every training image of {', '.join(emptied)} is a copy of a validation or test image, so nothing is left to learn from. Is the same folder under dataset-train and dataset-test? (4_Custom/remove_copies = False trains on the copies anyway)")
                self.prepare_data_has_downloaded = True

            except Exception as e:
                print(traceback.format_exc())
                print("🚨 Error:", e)
                print("⛔ Exit Programs")
                # non-zero, so ClearML marks the task failed instead of completed
                sys.exit(1)
        else:
            print("we has_downloaded your data")

    def setup(self, stage: str):
        # get list of data
        # Assign train/val datasets for use in dataloaders
        if stage == "fit":
            self.data_train = ImageDatasetBinsho(
                self.ls_train_dataset,
                transform=self.augment.get_list_train(),
                classes=self.d_dataset.classes,
                aug_type=self.d_dataset.augment_type,
                store=self.store,
            )
            self.data_val = ImageDatasetBinsho(
                self.ls_val_dataset,
                transform=self.augment.get_list_test(),
                classes=self.d_dataset.classes,
                aug_type=self.d_dataset.augment_type,
                store=self.store,
            )
        # Assign test dataset for use in dataloader(s)
        if stage == "test":
            self.data_test = ImageDatasetBinsho(
                self.ls_test_dataset,
                transform=self.augment.get_list_test(),
                classes=self.d_dataset.classes,
                aug_type=self.d_dataset.augment_type,
                store=self.store,
            )

    def on_after_batch_transfer(self, batch, dataloader_idx):
        """Normalize uint8 batches on the device. Same result as albumentations' Normalize in the workers, for less CPU time and memory traffic."""
        if isinstance(batch, torch.Tensor):
            return batch  # to_onnx sends its sample input through this hook too; it is normalized already
        images, labels = batch
        if images.dtype == torch.uint8:
            if self._mean_std is None or self._mean_std[0].device != images.device:
                # made once: copying even these few numbers to the GPU makes the CPU wait for all work queued there
                self._mean_std = [torch.tensor(v, device=images.device).view(1, 3, 1, 1) * 255 for v in (self.d_dataset.mean, self.d_dataset.std)]
            mean, std = self._mean_std
            images = (images.float() - mean) / std
        return images.contiguous(memory_format=torch.channels_last), labels

    def _eval_batch_size(self) -> int:
        """Validation and test keep no gradients, so they fit a larger batch than training; the results do not depend on it."""
        return max(32, int(self.batch_size) * 2)

    def train_dataloader(self):
        print("\nbatch_size_train:", self.batch_size)
        return EagerDataLoader(
            self.data_train,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
            worker_init_fn=_worker_init,
        )

    def val_dataloader(self):
        batch_size_val = self._eval_batch_size()
        print("\nbatch_size_val:", batch_size_val)
        return EagerDataLoader(
            self.data_val,
            batch_size=batch_size_val, 
            num_workers=self.num_workers_eval,
            pin_memory=True,
            persistent_workers=self.num_workers_eval > 0,
            worker_init_fn=_worker_init,
        )

    def test_dataloader(self):
        print("batch_size_test:", self._eval_batch_size())
        return DataLoader(
            self.data_test, 
            batch_size=self._eval_batch_size(),
            num_workers=self.num_workers_eval,
            pin_memory=True,
            worker_init_fn=_worker_init,
        )


    # --------------------- LOG DATA ---------------------
    def __log_data_check(self, d_metadata):
        """Copies between the splits and images with two labels, as a table and as tags on the task."""
        def short(path):
            return "/".join(path.split(os.sep)[-3:])

        rows = [["copy of a validation/test image, removed from training", short(path), self.classes_name[label]] for path, label in d_metadata["copies_removed"]]
        for number, group in enumerate(d_metadata["label_conflicts"], start=1):
            rows += [[f"same image, different labels (group {number})", short(path), self.classes_name[label]] for path, label in group]
        task = Task.current_task()
        task.get_logger().report_single_value("data: copies of val/test in train", d_metadata["copies_found"])
        task.get_logger().report_single_value("data: images with two labels", len(d_metadata["label_conflicts"]))
        if d_metadata["copies_found"] and not d_metadata["copies_removed"]:
            task.add_tags(["⚠️ test images in training"])
        if rows:
            task.get_logger().report_table("Data check", "problems", iteration=0, table_plot=[["Problem", "Image", "Label"]] + rows[:500])

    def __log_distribution_data_clearml(self, d_metadata):
        """
        Log distribution data to clearml.
        """
        labels_pie = ["train", "val", "test"]
        values_pie = [
            d_metadata["count_section"]["train"],
            d_metadata["count_section"]["val"],
            d_metadata["count_section"]["test"],
        ]
        fig_dist_train_val_test = go.Figure(
            data=[go.Pie(labels=labels_pie, values=values_pie)]
        )

        Task.current_task().get_logger().report_plotly(
            title="_Data Distribution Section",
            series="Train/Val/Test",
            figure=fig_dist_train_val_test,
            iteration=1,
        )

        # Sample data
        x_values = [value for value in d_metadata["count"]["train"].keys()]
        y_train = [value for value in d_metadata["count"]["train"].values()]
        y_val = [value for value in d_metadata["count"]["val"].values()]
        y_test = [value for value in d_metadata["count"]["test"].values()]

        # Create three bar chart traces, one for each section
        trace1 = go.Bar(
            x=x_values,
            y=y_train,
            name="Train",
            text=y_train,
            textposition="auto",
        )
        trace2 = go.Bar(
            x=x_values,
            y=y_val,
            name="Validation",
            text=y_val,
            textposition="auto",
        )
        trace3 = go.Bar(
            x=x_values, y=y_test, name="Test", text=y_test, textposition="auto"
        )

        # Create a layout for the chart
        layout = go.Layout(
            title="Data Distribution",
            xaxis=dict(title="Class Name", showticklabels=True),
            yaxis=dict(title="Counts", showticklabels=True),
            barmode="group",
            legend=dict(x=0, y=1),
        )

        # Create a figure object that contains the traces and layout
        fig_bar_class = go.Figure(data=[trace1, trace2, trace3], layout=layout)

        Task.current_task().get_logger().report_plotly(
            title="_Data Distribution Section",
            series="Class View",
            figure=fig_bar_class,
            iteration=1,
        )

    # --------------------- Vizualisation Augmentation ---------------------
    def visualize_augmented_images(self, section: str, num_images=5):
        print(f"vizualizing sample {section}...")
        augment_viz = self.__select_augment(viz_mode=True)
        ls_viz_data = []
        for label, ls_fp_image in self.data_train_mapped.items():
            ls_viz_data.extend(ls_fp_image[0:num_images])

        random.shuffle(ls_viz_data)
        if "train" in section:
            dataset_viz = ImageDatasetBinsho(
                ls_viz_data,
                transform=augment_viz.get_list_train(),
                classes=self.classes_name,
                aug_type=self.d_dataset.augment_type,
                store=self.store,
            )

        if "val" in section or "test" in section:
            dataset_viz = ImageDatasetBinsho(
                ls_viz_data,
                transform=augment_viz.get_list_test(),
                classes=self.classes_name,
                aug_type=self.d_dataset.augment_type,
                store=self.store,
            )

        for i in range(len(ls_viz_data)):
            image_array, label = dataset_viz[i]
            label_name = self.classes_name[label]
            if type(image_array) == torch.Tensor:
                to_pil = transforms.ToPILImage()
                image_array = to_pil(image_array)

            Task.current_task().get_logger().report_image(
                f"{section}-{self.d_dataset.augment_type}",
                f"{label_name}_{i}",
                iteration=1,
                image=image_array,
            )
