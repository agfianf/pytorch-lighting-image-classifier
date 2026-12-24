# Image classifier + ClearML template

Train an image classifier from folders of images, with every setting editable in the [ClearML](https://clear.ml/) UI and the training on a GPU agent. PyTorch Lightning, any [timm](https://github.com/huggingface/pytorch-image-models) architecture, export to TorchScript and ONNX.

## Quick start

1. In ClearML, clone the template task (or an earlier task).
2. **Check the commit.** A clone keeps the commit of the task it came from, even when the branch says `new/v2`. Under Execution > Source code, set the commit you want, or clear it to get the newest one.
3. Under Configuration > `datasets.yaml`, list the image folders.
4. Set the parameters below and enqueue the task on a GPU queue.
5. When it is done, open **Artifacts > training_report**: one page with the results, what to check, and the images the model got wrong.

From a checkout, `make run-train` creates such a task and stops; the agent does the training.

## Data

```yaml
dataset-train:
- bucket/path/to/folder-1      # holds one folder per class: folder-1/yes, folder-1/no
- bucket/path/to/folder-2
dataset-test:                  # leave empty to train without a test set
- bucket/path/to/test-folder
```

- An entry is one folder. `folder-1` does not include `folder-10`. An entry without images stops the run.
- The training folders are split per class into training and validation (`1_Data/ratio_train`), the same way on every run.
- **Copies are taken out.** A training image that is identical to a validation or test image is left out of training (`4_Custom/remove_copies`). A model scores too well on images it has learned from.
- Images that carry two different labels are listed under Plots > "Data check".
- Images that cannot be read are skipped and named in the console.

## Parameters

| Parameter | Default | What it does |
|---|---|---|
| `1_Data/augment_type` | `custom` | `custom` (flips, rotation, blur, noise, rain), or `ra`, `ta_wide`, `augmix`, `imagenet`, `cifar10`, `svhn` |
| `2_Model/architecture` | `tf_efficientnet_b1` | Any timm model name |
| `2_Model/input_size` | 224 | Images are resized to this square |
| `3_Training/batch` | 64 | **Biggest effect on speed.** See below |
| `3_Training/lr` | 0.001 | Learning rate. Right for `adamw` with a batch of about 64 to 128 |
| `3_Training/optimizer` | `adamw` | Any timm optimizer |
| `3_Training/weight_decay`, `momentum` | 0, 0.9 | Reach the optimizer. Weight decay skips biases and norm layers; `adamw` does not use momentum |
| `3_Training/lr_scheduler` | `none` | `none`, `cosine` (with `lr_warmup_epochs`), `step`, `reduce_on_plateau` (both with `lr_step_size` and `lr_decay_rate`) |
| `3_Training/ema_decay` | 0.995 | Validate and save the average of about the last 200 steps instead of the weights of one step. Steadier results, and usually a slightly better model. 0 is off |
| `3_Training/tuner/batch_size` | True | Look for the largest batch that fits. On a GPU shared with other jobs, set a batch yourself and turn this off |
| `3_Training/tuner/learning_rate` | False | Look for a learning rate. When the curve is too noisy to read, which is common with a small batch, `lr` is kept |
| `3_Training/early_stopping/patience` | 15 | Stop after this many epochs without improvement. 0 is off |
| `4_Custom/mode` | `training` | `testing` only runs the test set |

### Batch size and learning rate

A small batch is slow: with 6,090 images, a batch of 8 takes 762 steps per epoch and a batch of 108 takes 57. Start with **batch 108, `adamw`, lr 0.001, precision 16**. When you make the batch much smaller, make the learning rate smaller too.

### Environment variables

Set them in the task's Docker arguments, such as `-e DATALOADER_WORKERS=8`.

| Variable | Default | What it does |
|---|---|---|
| `DATALOADER_WORKERS` | up to 12 | Processes that prepare the training batches |
| `DECODE_CACHE`, `DECODE_CACHE_MAX_GB` | 1, 8 | Keep the resized images in RAM, up to this size |
| `ALLOW_PARTIAL_DOWNLOAD` | off | Go on when some images could not be downloaded |
| `RANDOM_SEED` | 32 | Seed of the training. The split between training and validation does not depend on it |
| `DEBUG` | no | `yes` skips the export and the upload of models, for a test run |

## Reading the results

| Where | What |
|---|---|
| Artifacts > `training_report` | The whole run on one page. Start here |
| Scalars, single values | Accuracy, macro F1 and recall per class, for comparing runs in a table |
| Scalars > "Epoch time (s)" | Where the time goes. A high *data wait* means the data loader is the limit; a high *gpu step* means the GPU is, or is shared with other jobs |
| Models | `best-raw`, `lastest-raw`, `torchscript`, `onnx`. The best model so far is uploaded every 5 minutes, so a stopped run still leaves one |

**Do not judge a model by its accuracy alone.** With 212 "no" and 6 "yes" test images, a model that always says "no" is 97 % accurate. The report points this out and shows how many of each class were found.

## Code

| Path | Role |
|---|---|
| `src/train.py` | Entry point |
| `config/config.py` | Every parameter with its default |
| `src/data.py` | Splits, augmentation, data loaders |
| `src/data_controller/` | Download, `ImageStore` (each image decoded once), copy check, `EagerDataLoader` |
| `src/net_v2.py`, `src/utils/optim.py` | Model, optimizer and learning rate schedule |
| `src/utils/callbacks.py`, `epoch_timer.py`, `best_model.py`, `ema.py` | Metrics to ClearML, time per epoch, upload of the best model, weight average |
| `src/report/` | The training report |
| `src/utils/export.py` | TorchScript and ONNX, with a check that ONNX gives the same answers |

## Tests

```bash
CLEARML_OFFLINE_MODE=1 PYTHONPATH=.:src python -m pytest test/test_*report.py test/test_optim.py test/test_ema.py test/test_lr_suggestion.py test/test_image_store.py test/test_eager_loader.py test/test_batch_normalize.py test/test_s3_download.py test/test_splitter.py test/test_export.py
```

The other files in `test/` are scripts that need a ClearML server.
