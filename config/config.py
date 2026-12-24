from config.list_optimizer import ListOptimizer

# ClearML reads a value from the UI as the type of the default here. A default of 0 turns 0.05 down and keeps 0, so write 0.0 where decimals make sense.
args_data = {
    "ratio_train": 0.8,
    "ratio_val": 0.1,
    "ratio_test": 0.0,
    "augment_type": "custom",
    "augment_preset_train": {
        "hflip_prob": 0.8,
        "ra_magnitude": 9.0,
        "augmix_severity": 3.0,
        "random_erase_prob": 0.0
    },

}

args_train = {
    "epoch": 100,
    "batch": 64,
    "optimizer": "adamw",
    "weight_decay": 0.0,
    "momentum": 0.9,
    "lr": 1.0e-3,
    "lr_scheduler": "none", # none/cosine/step/reduce_on_plateau
    "lr_warmup_epochs": 1.0, # cosine only
    "lr_step_size": 7, # step: every n epochs; reduce_on_plateau: after n epochs without a lower val_loss
    "lr_decay_rate": 0.5, # step and reduce_on_plateau multiply the learning rate by this
    "ema_decay": 0.995, # validate and save the average of about the last 1 / (1 - ema_decay) steps; 0 is off
    "precision": 16,
    "early_stopping": {
        "patience": 15,
        "min_delta": 0.01,
        "mode": "max",
        "monitor": "val_acc"
    },
    "tuner": {
        "batch_size": True,
        "learning_rate": False
    }
}

args_model = {
    "input_size": 224,
    # "architecture": "timm/tf_mobilenetv3_small_minimal_100.in1k",
    "architecture": "tf_efficientnet_b1",
    "dropout": 0.2,
    "resume": ""
}

args_custom = {
    "tags_exclude": ["drop"],
    "mode": "training",
    # take training images out that are identical to a validation or test image
    "remove_copies": True,
    # "tags_to_class": {
    #     "keep": ["keep"],
    #     "drop": ["drop", "background", "skip", "blur", "remove"]
    # }
}