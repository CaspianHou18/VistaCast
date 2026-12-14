import os
import argparse
from pathlib import Path
import yaml

import torch
import lightning.pytorch as pl
from lightning.pytorch import loggers as pl_loggers
from lightning.pytorch.callbacks import ModelCheckpoint

torch.backends.cudnn.benchmark = True
torch.backends.cudnn.allow_tf32 = True

torch.set_float32_matmul_precision('medium')

def _select_checkpoint_file(checkpoint_dir: Path, prefer_last: bool) -> str:
    checkpoint_files = list(checkpoint_dir.glob('*.ckpt'))
    if not checkpoint_files:
        raise FileNotFoundError(f"No checkpoint files found in: {checkpoint_dir}")

    last_checkpoint = checkpoint_dir / 'last.ckpt'
    if prefer_last and last_checkpoint.exists():
        return str(last_checkpoint)

    checkpoint_files = [ckpt for ckpt in checkpoint_files if ckpt.name != 'last.ckpt']
    if not checkpoint_files:
        return str(last_checkpoint)
    checkpoint_files.sort(key=lambda ckpt: ckpt.stat().st_mtime, reverse=True)
    return str(checkpoint_files[0])

def main(args):
    """
    Training script given .yaml config
    Example usage:
        `python train.py --config_filepath vistacast/configs/vistacast_deterministic.yaml`
    """
    
    with open(args.config_filepath, 'r') as config_filepath:
        hyperparams = yaml.load(config_filepath, Loader=yaml.FullLoader)

    seed = int(hyperparams.get('seed', 3407))
    pl.seed_everything(seed, workers=True)
    print(f"Training seed: {seed}")

    config_resolution = hyperparams.get('resolution')
    if config_resolution:
        env_resolution = os.environ.get('ACTIVE_RESOLUTION')
        if env_resolution and env_resolution != config_resolution:
            raise ValueError(
                f"Config resolution '{config_resolution}' conflicts with "
                f"ACTIVE_RESOLUTION='{env_resolution}'."
            )
        os.environ['ACTIVE_RESOLUTION'] = config_resolution

    from vistacast import config, model

    model_args = dict(hyperparams['model_args'])
    data_args = dict(hyperparams['data_args'])
    model_args['model_name'] = config.qualify_model_name(model_args['model_name'])
    max_steps = int(model_args.get('max_steps', -1))
    val_check_interval = model_args.get('val_check_interval', 1.0)
    if max_steps > 0 and isinstance(val_check_interval, float) and 0 < val_check_interval <= 1:
        val_check_interval = max(1, int(max_steps * val_check_interval))

    is_flow_residual = hyperparams.get('module', 'deterministic') == 'flow_residual'
    is_rollout_finetune = is_flow_residual and data_args.get('training_mode') == 'rollout'
    if is_rollout_finetune and max_steps <= 0:
        raise ValueError("Online flow fine-tuning requires model_args.max_steps > 0.")
    if is_flow_residual:
        from vistacast import flow_matching
        module_cls = flow_matching.FlowResidualModel
    else:
        module_cls = model.VistaCastDeterministic

    log_dir = Path('logs') / model_args['model_name']

    tb_logger = pl_loggers.TensorBoardLogger(save_dir=log_dir)
    if is_rollout_finetune:
        save_every = min(max_steps, val_check_interval) if isinstance(val_check_interval, int) else max_steps
        checkpoint_callbacks = [ModelCheckpoint(save_last=True, save_top_k=-1, every_n_train_steps=save_every)]
        if max_steps % save_every:
            # the periodic saves miss the last step when max_steps is not a multiple of the interval
            checkpoint_callbacks.append(ModelCheckpoint(save_top_k=-1, every_n_train_steps=max_steps))
    else:
        checkpoint_callbacks = [ModelCheckpoint(monitor='val_loss', mode='min', save_last=True)]

    trainer = pl.Trainer(
        devices='auto',
        accelerator='gpu',
        strategy='auto',
        max_epochs=model_args['epochs'],
        max_steps=max_steps,
        val_check_interval=val_check_interval,
        check_val_every_n_epoch=None if max_steps > 0 else 1,
        logger=tb_logger,
        callbacks=checkpoint_callbacks,
        enable_progress_bar=True,
        precision='bf16-mixed',
        accumulate_grad_batches=model_args.get('accumulate_grad_batches', 1),
        gradient_clip_val=float(model_args.get('gradient_clip_val', 0.0)) or None,
        limit_val_batches=0 if is_rollout_finetune else 1.0,
        num_sanity_val_steps=0 if is_rollout_finetune else 2,
     )

    if args.resume_from_version_ckpt:
        resume_model_name = config.qualify_model_name(
            args.resume_from_model_name or model_args['model_name']
        )
        checkpoint_dir = f"logs/{resume_model_name}/lightning_logs/version_{args.resume_from_version_ckpt}/checkpoints"
        if not os.path.exists(checkpoint_dir):
            raise FileNotFoundError(f"Checkpoint directory not found: {checkpoint_dir}")
        
        resume_from_checkpoint = _select_checkpoint_file(
            Path(checkpoint_dir),
            prefer_last=not args.reset_training,
        )
        
        if args.reset_training:
            print(f"Loading weights from checkpoint: {resume_from_checkpoint} and starting a new training run.")
            benchmark_model = module_cls.load_from_checkpoint(
                resume_from_checkpoint,
                model_args=model_args,
                data_args=data_args,
                strict=not is_rollout_finetune,
            )
            trainer.fit(benchmark_model)
        else:
            print(f"Resuming training from checkpoint: {resume_from_checkpoint}")
            benchmark_model = module_cls(model_args=model_args, data_args=data_args)
            trainer.fit(benchmark_model, ckpt_path=resume_from_checkpoint)
    else:
        print("Starting training from scratch.")
        benchmark_model = module_cls(model_args=model_args, data_args=data_args)
        trainer.fit(benchmark_model)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--config_filepath', help='Provide the filepath string to the model config...')
    parser.add_argument('--resume_from_version_ckpt', default=None, 
                       help='Version number of the checkpoint to resume training from. If not provided, training starts from scratch.')
    parser.add_argument('--resume_from_model_name', default=None,
                       help='Optional source model name when initializing a differently named experiment.')
    parser.add_argument('--reset_training', action='store_true', 
                       help='If provided, will load weights from checkpoint but reset the training epoch and learning rate scheduler.')

    args = parser.parse_args()
    main(args)
