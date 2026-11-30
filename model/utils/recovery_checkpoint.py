"""Full-state checkpoint retention independent of validation/epoch boundaries."""

from datetime import timedelta

from pytorch_lightning.callbacks import ModelCheckpoint


def build_recovery_checkpoint(checkpoint_dir, config):
    steps = int(config.get("recovery_checkpoint_every_n_train_steps", 0))
    minutes = float(config.get("recovery_checkpoint_interval_minutes", 0))
    keep = int(config.get("recovery_checkpoint_save_top_k", 1))
    if steps < 0 or minutes < 0 or (steps > 0 and minutes > 0):
        raise ValueError("Choose one non-negative recovery checkpoint interval: steps or minutes")
    if keep not in (-1, 1):
        raise ValueError("recovery_checkpoint_save_top_k must be 1 (rolling) or -1 (keep all)")
    if steps == 0 and minutes == 0:
        return None
    interval = {"every_n_train_steps": steps} if steps else {"train_time_interval": timedelta(minutes=minutes)}
    directory = checkpoint_dir / "recovery"
    callback = ModelCheckpoint(
        dirpath=str(directory), filename="step{step:08d}", monitor=None,
        save_top_k=keep, save_last="link", save_on_exception=True,
        save_weights_only=False, every_n_epochs=None, save_on_train_epoch_end=False,
        auto_insert_metric_name=False, **interval,
    )
    print(f"[checkpoint] recovery interval={interval}; keep={'all' if keep == -1 else 'latest'}; dir={directory}", flush=True)
    return callback
