"""
Main LPWM training function for multi-GPU machines.
We use HuggingFace Accelerate: https://huggingface.co/docs/accelerate/index
1. Set visible GPUs under: `os.environ["CUDA_VISIBLE_DEVICES"] = "0, 1, 2, 3"`
2. Set "num_processes": NUM_GPUS in `accel_conf.json/yaml`
NUM_GPUS = len(GPUS)
"""
GPUS = ["0", "1", "2", "3"]
# GPUS = ["0", "1", "2", "3", "4", "5", "6", "7"]
# imports
import os

# os.environ["NCCL_P2P_LEVEL"] = "NVL"  # uncomment if torch-distributed/accelerate hangs because old linux kernel
if "CUDA_VISIBLE_DEVICES" not in os.environ:  # a scheduler (e.g. Slurm) that already set it decides the GPUs
    os.environ["CUDA_VISIBLE_DEVICES"] = ", ".join(GPUS)  # "0, 1, 2, 3"
import numpy as np
import os
import hashlib
import random
import time
import matplotlib.pyplot as plt
from tqdm import tqdm
import matplotlib
import argparse
# torch
import torch
from utils.loss_functions import calc_reconstruction_loss, LossLPIPS
from torch.utils.data import DataLoader
import torchvision.utils as vutils
import torch.optim as optim
# modules
import lpwm_stn
from models import DLP
# datasets
from datasets.get_dataset import get_video_dataset
# util functions
from utils.util_func import plot_keypoints_on_image_batch, prepare_logdir, save_config, log_line, \
    plot_bb_on_image_batch_from_z_scale_nms, plot_bb_on_image_batch_from_masks_nms, create_segmentation_map, get_config, \
    LinearWithWarmupScheduler, format_epoch_summary, plot_training_metrics, save_metrics_data, save_code_backup
from eval.eval_model import evaluate_validation_elbo_dyn, animate_trajectory_lpwm
from eval.eval_gen_metrics import eval_lpwm_im_metric
from accelerate import Accelerator, DistributedDataParallelKwargs
from accelerate.utils import gather_object
from utils.compile_utils import compile_for_training, compile_mode_from_config

matplotlib.use("Agg")
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True


def train_ddlp(config_path='./configs/balls.json'):
    # load config
    try:
        config = get_config(config_path)
    except FileNotFoundError:
        raise SystemExit("config file not found")
    find_unused_parameters = False
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=find_unused_parameters)
    accelerator = Accelerator(kwargs_handlers=[ddp_kwargs])
    # in conf: "num_processes": num_visible_gpus
    hparams = config  # to save a copy of the hyper-parameters
    # optional keys (same as train_lpwm.py); when absent the behaviour is exactly the previous one
    seed = config.get('seed')  # fixes initial weights, data order and sampling noise (same seed on every process)
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    stn_backend = config.get('stn_backend')  # 'reference' (the default) or 'triton'
    if stn_backend is not None:
        lpwm_stn.set_backend(stn_backend)
    fused_composite = bool(config.get('fused_composite', False))  # fused paste + composite in the decoder
    log_step_timing = bool(config.get('log_step_timing', False))  # per-epoch step time and peak memory
    # torch.compile of the training forward: false/absent = eager (default), true or "default", "reduce-overhead", ...
    compile_mode = compile_mode_from_config(config)
    # TF32 tensor cores for fp32 matmul/linear (a precision change; cuDNN convs already use TF32 by torch default)
    tf32_matmul = bool(config.get('tf32_matmul', False))
    if tf32_matmul:
        torch.backends.cuda.matmul.allow_tf32 = True
    # cuDNN conv algorithm selection (module defaults above: benchmark off, deterministic on)
    cudnn_benchmark = bool(config.get('cudnn_benchmark', False))
    cudnn_deterministic = bool(config.get('cudnn_deterministic', True))
    torch.backends.cudnn.benchmark = cudnn_benchmark
    torch.backends.cudnn.deterministic = cudnn_deterministic
    max_steps_per_epoch = config.get('max_steps_per_epoch')  # cap training steps per epoch (short runs); None = all
    # resume_dir (opt-in, as train_lpwm.py): fixed run directory instead of a new timestamped one; the full training
    # state (model, optimizer, scheduler, counters, history, RNG states of every process) is saved to
    # <resume_dir>/saves/resume.pth after every epoch and loaded at start if present (preemption / requeue).
    # Resuming needs the same number of processes.
    resume_dir = config.get('resume_dir')
    # keep_every_steps (opt-in, needs resume_dir): also keep the model weights whenever the iteration count at the end
    # of an epoch is a multiple of it, in saves/keep/ (written before resume.pth, see the end of the epoch loop)
    keep_every_steps = config.get('keep_every_steps')
    num_workers = int(config.get('num_workers', 4))  # DataLoader workers per process

    # data and general
    ds = config['ds']
    ch = config['ch']  # image channels
    image_size = config['image_size']
    n_views = config.get('n_views', 1)
    root = config['root']  # dataset root
    run_prefix = config['run_prefix']
    load_model = config['load_model']
    pretrained_path = config['pretrained_path']  # path of pretrained model to load, if None, train from scratch

    # model
    timestep_horizon = config['timestep_horizon']
    pad_mode = config['pad_mode']
    n_kp_per_patch = config['n_kp_per_patch']  # kp per patch in prior, best to leave at 1
    n_kp_prior = config['n_kp_prior']  # number of prior kp to filter for the kl
    n_kp_enc = config['n_kp_enc']  # total posterior kp
    patch_size = config['patch_size']  # prior patch size
    anchor_s = config['anchor_s']  # posterior patch/glimpse ratio of image size

    # visual latent features
    features_dist = config.get('features_dist', 'gauss')
    learned_feature_dim = config['learned_feature_dim']
    learned_bg_feature_dim = config.get('learned_bg_feature_dim', learned_feature_dim)
    n_fg_categories = config.get('n_fg_categories', 8)  # Number of foreground feature categories (if categorical)
    n_fg_classes = config.get('n_fg_classes', 4)  # Number of foreground feature classes per category
    n_bg_categories = config.get('n_bg_categories', 4)  # Number of background feature categories
    n_bg_classes = config.get('n_bg_classes', 4)

    # latent context
    context_dist = config.get('context_dist', 'gauss')
    context_dim = config['context_dim']
    ctx_pool_mode = config.get("ctx_pool_mode", "none")
    n_ctx_categories = config.get('n_ctx_categories', 8)  # Number of context feature categories (if categorical)
    n_ctx_classes = config.get('n_ctx_classes', 4)  # Number of context feature classes per category

    dropout = config['dropout']
    use_resblock = config['use_resblock']

    # optimization
    batch_size = config['batch_size']
    lr = config['lr']
    num_epochs = config['num_epochs']
    start_epoch = config.get('start_epoch', 0)
    weight_decay = config['weight_decay']
    adam_betas = config['adam_betas']
    adam_eps = config['adam_eps']
    use_scheduler = config['use_scheduler']
    scheduler_gamma = config['scheduler_gamma']
    warmup_epoch = config['warmup_epoch']
    recon_loss_type = config['recon_loss_type']
    beta_kl = config['beta_kl']
    beta_dyn = config['beta_dyn']
    beta_rec = config['beta_rec']
    beta_dyn_rec = config['beta_dyn_rec']
    beta_obj = config.get('beta_obj', 0.0)  # beta_reg in the paper
    kl_balance = config['kl_balance']  # balance between visual features and the other particle attributes
    num_static_frames = config['num_static_frames']  # frames for which kl is calculated w.r.t constant prior params

    # priors
    scale_std = config['scale_std']
    offset_std = config['offset_std']
    obj_on_alpha = config['obj_on_alpha']  # transparency beta distribution "a"
    obj_on_beta = config['obj_on_beta']  # transparency beta distribution "b"

    # evaluation
    eval_epoch_freq = config['eval_epoch_freq']
    eval_im_metrics = config['eval_im_metrics']
    cond_steps = config['cond_steps']  # conditional frames for the dynamics module during inference
    ctx_for_eval = config.get('ctx_for_eval', False)

    # visualization
    iou_thresh = config['iou_thresh']  # threshold for NMS for plotting bounding boxes
    topk = min(config['topk'], config['n_kp_enc'])  # top-k particles to plot
    animation_horizon = config['animation_horizon']

    # transformer - PINT
    pint_enc_layers = config['pint_enc_layers']
    pint_enc_heads = config['pint_enc_heads']
    pint_ctx_layers = config['pint_ctx_layers']
    pint_ctx_heads = config['pint_ctx_heads']
    pint_dyn_layers = config['pint_dyn_layers']
    pint_dyn_heads = config['pint_dyn_heads']
    pint_dim = config['pint_dim']

    predict_delta = config['predict_delta']  # dynamics module predicts the delta from previous step

    normalize_rgb = config['normalize_rgb']
    obj_res_from_fc = config["obj_res_from_fc"]
    obj_ch_mult = config["obj_ch_mult"]
    obj_ch_mult_prior = config.get("obj_ch_mult_prior", obj_ch_mult)
    obj_base_ch = config["obj_base_ch"]
    obj_final_cnn_ch = config["obj_final_cnn_ch"]
    bg_res_from_fc = config["bg_res_from_fc"]
    bg_ch_mult = config["bg_ch_mult"]
    bg_base_ch = config["bg_base_ch"]
    bg_final_cnn_ch = config["bg_final_cnn_ch"]
    num_res_blocks = config["num_res_blocks"]
    cnn_mid_blocks = config.get('cnn_mid_blocks', False)
    mlp_hidden_dim = config.get('mlp_hidden_dim', 256)
    use_ep_done_mask = config.get('ep_done_mask', False)  # original
    # use_ep_done_mask = config.get('use_ep_done_mask', False)  # correct

    # actions
    action_condition = config.get('action_condition', False)
    action_dim = config.get('action_dim', 0)
    null_action_embed = config.get('null_action_embed', False)

    random_action_condition = config.get('random_action_condition', False)
    random_action_dim = config.get('random_action_dim', 0)

    # language
    language_condition = config.get('language_condition', False)
    language_embed_dim = config.get('language_embed_dim', 0)
    language_max_len = config.get('language_max_len', 32)

    # image goal condition
    img_goal_condition = config.get('image_goal_condition', False)

    # load data
    dataset = get_video_dataset(ds, root, seq_len=timestep_horizon + 1, mode='train', image_size=image_size)
    loader_kwargs = {}
    if seed is not None:
        loader_kwargs['generator'] = torch.Generator().manual_seed(seed)  # same shuffling order in every run
    # batch_size is per process: the global batch is batch_size * accelerator.num_processes
    dataloader = DataLoader(dataset, shuffle=True, batch_size=batch_size, num_workers=num_workers, pin_memory=True,
                            drop_last=True, **loader_kwargs)
    # model
    model = DLP(cdim=ch,  # Number of input image channels
                image_size=image_size,  # Input image size (assumed square)
                normalize_rgb=normalize_rgb,  # If True, normalize RGB to [-1, 1], else keep [0, 1]
                n_views=n_views,  # number of input views (e.g., multiple cameras)

                # Keypoint and patch configuration
                n_kp_per_patch=n_kp_per_patch,  # Number of proposal/prior keypoints to extract per patch
                patch_size=patch_size,  # Size of patches for keypoint proposal network
                anchor_s=anchor_s,  # Glimpse size ratio relative to image size
                n_kp_enc=n_kp_enc,  # Number of posterior keypoints to learn
                n_kp_prior=n_kp_prior,  # Number of keypoints to filter from prior proposals

                # Network configuration
                pad_mode=pad_mode,  # Padding mode for CNNs ('zeros' or 'replicate')
                dropout=dropout,  # Dropout rate for transformers

                # Feature representation
                features_dist=features_dist,  # Distribution type for features ('gauss' or 'categorical')
                learned_feature_dim=learned_feature_dim,  # Dimension of learned visual features
                learned_bg_feature_dim=learned_bg_feature_dim,
                # Background feature dimension (if None, equals learned_feature_dim)
                n_fg_categories=n_fg_categories,  # Number of foreground feature categories (if categorical)
                n_fg_classes=n_fg_classes,  # Number of foreground feature classes per category
                n_bg_categories=n_bg_categories,  # Number of background feature categories
                n_bg_classes=n_bg_classes,  # Number of background feature classes per category

                # Prior distributions parameters
                scale_std=scale_std,  # Prior standard deviation for scale
                offset_std=offset_std,  # Prior standard deviation for offset
                obj_on_alpha=obj_on_alpha,  # Alpha parameter for transparency Beta distribution
                obj_on_beta=obj_on_beta,  # Beta parameter for transparency Beta distribution

                # Object decoder architecture
                obj_res_from_fc=obj_res_from_fc,  # Initial resolution for object encoder-decoder
                obj_ch_mult_prior=obj_ch_mult_prior,  # Channel multipliers for prior patch encoder (kp proposals)
                obj_ch_mult=obj_ch_mult,  # Channel multipliers for object encoder-decoder
                obj_base_ch=obj_base_ch,  # Base channels for object encoder-decoder
                obj_final_cnn_ch=obj_final_cnn_ch,  # Final CNN channels for object encoder-decoder

                # Background decoder architecture
                bg_res_from_fc=bg_res_from_fc,  # Initial resolution for background encoder-decoder
                bg_ch_mult=bg_ch_mult,  # Channel multipliers for background encoder-decoder
                bg_base_ch=bg_base_ch,  # Base channels for background encoder-decoder
                bg_final_cnn_ch=bg_final_cnn_ch,  # Final CNN channels for background encoder-decoder

                # Network architecture options
                use_resblock=use_resblock,  # Use residual blocks in encoders-decoders
                num_res_blocks=num_res_blocks,  # Number of residual blocks per resolution
                cnn_mid_blocks=cnn_mid_blocks,  # Use middle blocks in CNN
                mlp_hidden_dim=mlp_hidden_dim,  # Hidden dimension for MLPs

                # Particle interaction transformer (PINT) configuration
                pint_enc_layers=pint_enc_layers,  # Number of PINT encoder layers
                pint_enc_heads=pint_enc_heads,  # Number of PINT encoder attention heads

                # Dynamics configuration
                timestep_horizon=timestep_horizon,  # Number of timesteps to predict ahead
                n_static_frames=num_static_frames,  # Number of initial frames for static KL optimization
                predict_delta=predict_delta,  # Predict position deltas instead of absolute positions
                context_dim=context_dim,  # Context latent dimension (if None, equals learned_feature_dim)
                ctx_dist=context_dist,  # Context distribution type ('gauss' or 'categorical')
                n_ctx_categories=n_ctx_categories,  # Number of context categories (if categorical)
                n_ctx_classes=n_ctx_classes,  # Number of context classes per category
                ctx_pool_mode=ctx_pool_mode,  # Context pooling mode ('none' = per-particle context)

                # Context and dynamics transformer configuration
                pint_dyn_layers=pint_dyn_layers,  # Number of dynamics transformer layers
                pint_dyn_heads=pint_dyn_heads,  # Number of dynamics transformer heads
                pint_dim=pint_dim,  # Hidden dimension for PINT
                pint_ctx_layers=pint_ctx_layers,  # Number of context transformer layers
                pint_ctx_heads=pint_ctx_heads,

                # external conditioning
                action_condition=action_condition,  # condition on actions
                action_dim=action_dim,  # dimension of input actions
                null_action_embed=null_action_embed,
                random_action_condition=random_action_condition,
                random_action_dim=random_action_dim,
                # learn a "no-input-action" embedding, to learn on action-free videos as well
                language_condition=language_condition,  # condition on language embedding
                language_embed_dim=language_embed_dim,  # embedding dimension for each token
                language_max_len=language_max_len,  # maximum tokens per prompt
                img_goal_condition=img_goal_condition,  # condition the future on image goal
                temporal_pos=config.get('temporal_pos', 'abs_adaln'),  # time position (opt-in, see models.py)
                temporal_window=config.get('temporal_window', None),  # banded temporal attention (opt-in)
                temporal_rope=config.get('temporal_rope', False),  # rotary time position (opt-in)
                temporal_vgain=config.get('temporal_vgain', False),  # per-offset value gain (opt-in)
                temporal_memory=config.get('temporal_memory', False),  # recurrent memory (opt-in)
                lang_time_cap=config.get('lang_time_cap', None),  # language-token time embedding (opt-in)
                # opt-in optimization (default off = original path)
                fused_composite=fused_composite,
                )
    model_info = model.info()
    if accelerator.is_main_process:
        print(model_info)
    # prepare saving location
    run_name = f'{ds}_gddlp' + run_prefix
    if resume_dir is None:
        log_dir = prepare_logdir(runname=run_name, src_dir='./', accelerator=accelerator)
    else:
        log_dir = resume_dir
        if accelerator.is_main_process:
            for d in ('figures', 'saves'):
                os.makedirs(os.path.join(log_dir, d), exist_ok=True)
        accelerator.wait_for_everyone()
    fig_dir = os.path.join(log_dir, 'figures')
    save_dir = os.path.join(log_dir, 'saves')
    resume_path = os.path.join(save_dir, 'resume.pth') if resume_dir is not None else None
    resume_state = None
    if resume_path is not None and os.path.exists(resume_path):
        # every process loads the same state (weights before prepare(), the rest below)
        resume_state = torch.load(resume_path, map_location='cpu', weights_only=False)
        if resume_state['num_processes'] != accelerator.num_processes:
            raise ValueError(f"{resume_path} was saved with {resume_state['num_processes']} processes, "
                             f"this run has {accelerator.num_processes}")
        model.load_state_dict(resume_state['model'])
        resume_info = f"resuming from {resume_path}: epoch {resume_state['epoch']} done, " \
                      f"iteration {resume_state['iteration']}"
        accelerator.print(resume_info)
        if accelerator.is_main_process:
            log_line(log_dir, resume_info + '\n')
    if accelerator.is_main_process:
        save_config(log_dir, hparams)
        log_line(log_dir, model_info)
        # save a backup of the code for this run
        backup_info = save_code_backup('.', backup_dir=os.path.join(log_dir, 'saves', 'code_backup'))
        log_line(log_dir, backup_info)
        print(backup_info)

    # get the range of the keypoints, it is [-1, 1] by default
    kp_range = model.kp_range
    # prepare loss functions
    if recon_loss_type == "vgg":
        recon_loss_func = LossLPIPS(normalized_rgb=normalize_rgb).to(accelerator.device)
    else:
        recon_loss_func = calc_reconstruction_loss

    # optimizer and scheduler
    optimizer = optim.Adam(model.parameters(), lr=lr, betas=adam_betas, eps=adam_eps, weight_decay=weight_decay)
    # accelerate baking
    # verbose = accelerator.is_local_main_process
    if seed is not None:  # before prepare(): lets separate runs prove they started from identical weights
        weights_hash = hashlib.sha256(b"".join(p.detach().cpu().numpy().tobytes() for p in model.parameters()))
    model, optimizer, dataloader = accelerator.prepare(model, optimizer, dataloader)
    # compile the DDP-wrapped model (Dynamo splits the graph at DDP's gradient buckets); `model` stays uncompiled
    # for validation, plotting and checkpoints, as in train_lpwm.py
    train_model = model if compile_mode is None else compile_for_training(model, compile_mode)
    path_info = (f"temporal_pos: {config.get('temporal_pos', 'abs_adaln')} | temporal_window: {config.get('temporal_window', None)} | temporal_rope: {config.get('temporal_rope', False)} | temporal_vgain: {config.get('temporal_vgain', False)} | temporal_memory: {config.get('temporal_memory', False)} | lang_time_cap: {config.get('lang_time_cap', None)} | STN backend: {lpwm_stn.get_backend_name()} | fused_composite: {fused_composite}"
                 f" | seed: {seed} | log_step_timing: {log_step_timing}"
                 f" | torch_compile: {compile_mode}"
                 f" | tf32_matmul: {torch.backends.cuda.matmul.allow_tf32}"
                 f" | cudnn_benchmark: {torch.backends.cudnn.benchmark}"
                 f" | cudnn_deterministic: {torch.backends.cudnn.deterministic}"
                 f" | max_steps_per_epoch: {max_steps_per_epoch}"
                 f" | num_processes: {accelerator.num_processes} | batch_size per process: {batch_size}"
                 f" (global {batch_size * accelerator.num_processes})")
    if seed is not None:
        weights_label = "init_weights_sha256" if resume_state is None else "resumed_weights_sha256"
        path_info += f" | {weights_label}: {weights_hash.hexdigest()[:16]}"
    if accelerator.is_main_process:
        print(path_info)
        log_line(log_dir, path_info + '\n')
    if use_scheduler:
        scheduler = LinearWithWarmupScheduler(optimizer, gamma=scheduler_gamma, verbose=False,
                                              steps=(max(warmup_epoch, 1), max(warmup_epoch, 1) + 1),
                                              factors=(1.0, 1.0, 1.0 * scheduler_gamma))
    else:
        scheduler = None

    if load_model and pretrained_path is not None:
        try:
            unwrapped_model = accelerator.unwrap_model(model)
            unwrapped_model.load_state_dict(torch.load(pretrained_path, map_location=accelerator.device))
            print("loaded model from checkpoint")
        except:
            print("model checkpoint not found")

    # log statistics
    losses = []
    losses_rec = []
    losses_kl = []
    losses_kl_kp = []
    losses_kl_feat = []
    losses_kl_dyn = []
    losses_kl_scale = []
    losses_kl_depth = []
    losses_kl_obj_on = []
    losses_kl_context = []

    # initialize validation statistics
    valid_loss = best_valid_loss = 1e8
    valid_losses = []
    best_valid_epoch = 0

    # save PSNR values of the reconstruction
    psnrs = []

    # image metrics
    if eval_im_metrics:
        val_lpipss = []
        best_val_lpips_epoch = 0
        val_lpips = best_val_lpips = 1e8

    # iteration counter for discounting, optional
    iter_per_epoch = 1 * len(dataloader)
    iteration = 0  # initialize iterations counter
    warmup_iteration = 0
    max_warmup_iterations = int(0.8 * iter_per_epoch)

    log_step_timing = log_step_timing and accelerator.device.type == 'cuda'
    path_checked = False
    first_epoch = start_epoch
    if resume_state is not None:
        optimizer.load_state_dict(resume_state['optimizer'])
        if scheduler is not None:
            scheduler.load_state_dict(resume_state['scheduler'])
        h = resume_state['history']
        (losses, losses_rec, losses_kl, losses_kl_kp, losses_kl_feat, losses_kl_dyn, losses_kl_scale,
         losses_kl_depth, losses_kl_obj_on, losses_kl_context, valid_losses, psnrs) = (
            h['losses'], h['losses_rec'], h['losses_kl'], h['losses_kl_kp'], h['losses_kl_feat'],
            h['losses_kl_dyn'], h['losses_kl_scale'], h['losses_kl_depth'], h['losses_kl_obj_on'],
            h['losses_kl_context'], h['valid_losses'], h['psnrs'])
        valid_loss, best_valid_loss, best_valid_epoch = h['valid_loss'], h['best_valid_loss'], h['best_valid_epoch']
        if eval_im_metrics:
            val_lpipss, val_lpips = h['val_lpipss'], h['val_lpips']
            best_val_lpips, best_val_lpips_epoch = h['best_val_lpips'], h['best_val_lpips_epoch']
        iteration, warmup_iteration = resume_state['iteration'], resume_state['warmup_iteration']
        rng = resume_state['rng'][accelerator.process_index]  # this process's own RNG states
        random.setstate(rng['python'])
        np.random.set_state(rng['numpy'])
        torch.set_rng_state(rng['torch'].cpu())
        if rng['cuda'] is not None and accelerator.device.type == 'cuda':
            torch.cuda.set_rng_state(rng['cuda'].cpu(), accelerator.device)
        if rng['loader'] is not None and 'generator' in loader_kwargs:
            loader_kwargs['generator'].set_state(rng['loader'].cpu())
        first_epoch = resume_state['epoch'] + 1
    for epoch in range(first_epoch, num_epochs):
        model.train()
        if log_step_timing:
            torch.cuda.reset_peak_memory_stats(accelerator.device)
            step_events = []
            epoch_t0 = time.perf_counter()
        batch_losses = []
        batch_losses_rec = []
        batch_losses_kl = []
        batch_losses_kl_kp = []
        batch_losses_kl_feat = []
        batch_losses_kl_dyn = []
        batch_losses_kl_scale = []
        batch_losses_kl_depth = []
        batch_losses_kl_obj_on = []
        batch_losses_kl_context = []
        batch_psnrs = []

        # decided once per epoch: the post-loop plotting block below reuses the
        # LAST batch's tensors, so only that batch needs the per-particle masks
        plot_this_epoch = (epoch % eval_epoch_freq == 0 or epoch == num_epochs - 1)
        pbar = tqdm(iterable=dataloader, disable=not accelerator.is_local_main_process)
        for batch_idx, batch in enumerate(pbar):
            x = batch[0].to(accelerator.device)
            actions = None if not action_condition else batch[1].to(accelerator.device)
            lang_str = None if not language_condition else batch[2]
            lang_embed = None if not language_condition else batch[3].to(accelerator.device)
            ep_done_mask = None if not use_ep_done_mask else batch[-1].to(accelerator.device)
            x_goal = None if not img_goal_condition else batch[3].to(accelerator.device)
            warmup = (epoch < warmup_epoch)
            discount = None
            if n_views > 1:
                # expect: [bs, T, n_views, ...]
                x = x.permute(0, 2, 1, 3, 4, 5)
                x = x.reshape(-1, *x.shape[2:])  # [bs * n_views, T, ...]
                if x_goal is not None:
                    x_goal = x_goal.reshape(-1, *x_goal.shape[2:]) # [bs * n_views, ...]
                if actions is not None:
                    actions = actions.permute(0, 2, 1, 3)
                    actions = actions.reshape(-1, *actions.shape[2:])
                if ep_done_mask is not None:
                    ep_done_mask = ep_done_mask.permute(0, 2, 1)
                    ep_done_mask - ep_done_mask.reshape(-1, *ep_done_mask.shape[2:])
            # alpha_masks are consumed only by the post-loop plotting block, which
            # reads the last batch's value; every other batch can skip materializing
            # the [bs, n_kp, 1, h, w] stack (see docs/stn_alpha_masks_api_plan.md)
            need_masks = plot_this_epoch and batch_idx == len(dataloader) - 1
            if max_steps_per_epoch is not None:  # the capped epoch's last step is the plotting batch
                need_masks = plot_this_epoch and batch_idx == min(len(dataloader), max_steps_per_epoch) - 1
            if log_step_timing:
                step_start = torch.cuda.Event(enable_timing=True)
                step_start.record()
            if compile_mode == 'reduce-overhead':
                torch.compiler.cudagraph_mark_step_begin()  # CUDA graphs: a new training iteration starts
            model_output = train_model(x, actions=actions, lang_embed=lang_embed, warmup=warmup, with_loss=True,
                                 return_alpha_masks=need_masks,
                                 beta_kl=beta_kl,
                                 beta_dyn=beta_dyn, beta_rec=beta_rec, kl_balance=kl_balance,
                                 dynamic_discount=discount, recon_loss_type=recon_loss_type,
                                 recon_loss_func=recon_loss_func, beta_dyn_rec=beta_dyn_rec, beta_obj=beta_obj,
                                 done_mask=ep_done_mask, x_goal=x_goal)
            if not path_checked:
                # a config that asks for an optimized path must actually take it (and only then), on every process;
                # in LPWM the decoder may run more than once per step, so the count is checked as > 0
                fused_calls = accelerator.unwrap_model(model).decoder_module.fused_composite_calls
                problems = []
                if stn_backend is not None and lpwm_stn.get_backend_name() != stn_backend:
                    problems.append(f"backend={lpwm_stn.get_backend_name()} (requested {stn_backend})")
                if (fused_calls > 0) != fused_composite:
                    problems.append(f"fused_composite_calls={fused_calls} (requested {fused_composite})")
                if tf32_matmul and not torch.backends.cuda.matmul.allow_tf32:
                    problems.append("matmul TF32 is off (requested tf32_matmul=True)")
                if (torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic) != (cudnn_benchmark, cudnn_deterministic):
                    problems.append(f"cudnn benchmark/deterministic = {torch.backends.cudnn.benchmark}/"
                                    f"{torch.backends.cudnn.deterministic} (requested {cudnn_benchmark}/{cudnn_deterministic})")
                if problems:
                    raise RuntimeError(f"process {accelerator.process_index}: requested optimization path not in "
                                       f"effect: " + "; ".join(problems))
                check_info = (f"path check (first step) ok on process {accelerator.process_index}: "
                              f"backend={lpwm_stn.get_backend_name()}, fused_composite_calls={fused_calls}, "
                              f"first_batch_sha256={hashlib.sha256(x.detach().cpu().numpy().tobytes()).hexdigest()[:16]}, "
                              f"first_step_loss={model_output['loss_dict']['loss'].item():.9f}, "
                              f"matmul_tf32={torch.backends.cuda.matmul.allow_tf32}, "
                              f"cudnn_benchmark={torch.backends.cudnn.benchmark}, "
                              f"cudnn_deterministic={torch.backends.cudnn.deterministic}")
                print(check_info)
                if accelerator.is_main_process:
                    log_line(log_dir, check_info + '\n')
                path_checked = True
            # calculate loss
            all_losses = model_output['loss_dict']
            iteration += 1

            loss = all_losses['loss']
            optimizer.zero_grad()
            accelerator.backward(loss)
            optimizer.step()
            if log_step_timing:
                step_end = torch.cuda.Event(enable_timing=True)
                step_end.record()
                step_events.append((step_start, step_end))

            # output for logging and plotting
            mu_p = model_output['kp_p']
            z_base = model_output['z_base']
            mu_offset = model_output['mu_offset']
            logvar_offset = model_output['logvar_offset']
            rec_x = model_output['rec_rgb']
            mu_scale = model_output['mu_scale']
            mu_depth = model_output['mu_depth']
            # object stuff
            dec_objects_original = model_output['dec_objects_original']
            cropped_objects_original = model_output['cropped_objects_original']
            obj_on = model_output['obj_on']  # [batch_size, n_kp]
            alpha_masks = model_output['alpha_masks']  # [batch_size, n_kp, 1, h, w]

            psnr = all_losses['psnr']
            obj_on_l1 = all_losses['obj_on_l1']

            loss_kl = all_losses['kl']
            loss_kl_dyn = all_losses['kl_dyn']
            loss_rec = all_losses['loss_rec']
            loss_kl_kp = all_losses['loss_kl_kp']
            loss_kl_feat = all_losses['loss_kl_feat']
            loss_kl_scale = all_losses['loss_kl_scale']
            loss_kl_depth = all_losses['loss_kl_depth']
            loss_kl_obj_on = all_losses['loss_kl_obj_on']
            loss_kl_context = all_losses['loss_kl_context']

            # for plotting, confidence calculation
            mu_tot = z_base + mu_offset
            mu_tot = mu_tot.view(-1, *mu_tot.shape[2:])
            logvar_tot = logvar_offset
            logvar_tot = logvar_tot.view(-1, *logvar_tot.shape[2:])

            # for progress bar
            a_mean = model_output['obj_on_a'].mean()  # the mean value of the "a" param in transparency Beta(a,b) dist
            b_mean = model_output['obj_on_b'].mean()  # the mean value of the "b" param in transparency Beta(a,b) dist
            mu_scale_mean = torch.sigmoid(model_output['mu_scale']).mean()  # the mean bounding-box size

            # log
            batch_psnrs.append(psnr.data.cpu().item())
            batch_losses.append(loss.data.cpu().item())
            batch_losses_rec.append(loss_rec.data.cpu().item())
            batch_losses_kl.append(loss_kl.data.cpu().item())
            batch_losses_kl_kp.append(loss_kl_kp.data.cpu().item())
            batch_losses_kl_feat.append(loss_kl_feat.data.cpu().item())
            batch_losses_kl_dyn.append(loss_kl_dyn.data.cpu().item())
            batch_losses_kl_scale.append(loss_kl_scale.data.cpu().item())
            batch_losses_kl_depth.append(loss_kl_depth.data.cpu().item())
            batch_losses_kl_obj_on.append(loss_kl_obj_on.data.cpu().item())
            batch_losses_kl_context.append(loss_kl_context.data.cpu().item())

            # progress bar
            if epoch < warmup_epoch:
                pbar.set_description_str(f'epoch #{epoch} (warmup)')
            else:
                pbar.set_description_str(f'epoch #{epoch}')

            pbar.set_postfix(loss=loss.data.cpu().item(), rec=loss_rec.data.cpu().item(),
                             kl=loss_kl.data.cpu().item(), on_l1=obj_on_l1.cpu().item(),
                             kl_dyn=loss_kl_dyn.data.cpu().item(),
                             a=a_mean.data.cpu().item(), b=b_mean.data.cpu().item(),
                             smu=mu_scale_mean.data.cpu().item())
            if warmup:
                warmup_iteration += 1
                if warmup_iteration > max_warmup_iterations:
                    warmup_iteration = 0
                    break
            if max_steps_per_epoch is not None and batch_idx + 1 >= max_steps_per_epoch:
                break

            # break  # for debug
        pbar.close()
        if log_step_timing and step_events:  # main process's GPU; every process runs the same synchronized steps
            torch.cuda.synchronize(accelerator.device)
            step_ms = sorted(a.elapsed_time(b) for a, b in step_events)
            median_ms = step_ms[len(step_ms) // 2]
            timing_info = (f"[step-timing] epoch={epoch} iters={len(step_ms)} median_ms={median_ms:.3f} "
                           f"mean_ms={sum(step_ms) / len(step_ms):.3f} "
                           f"num_processes={accelerator.num_processes} "
                           f"sequences_per_s={batch_size * accelerator.num_processes * 1000 / median_ms:.2f} "
                           f"peak_alloc_mb={torch.cuda.max_memory_allocated(accelerator.device) / 1e6:.1f} "
                           f"train_loss={np.mean(batch_losses):.6f} train_rec={np.mean(batch_losses_rec):.6f} "
                           f"psnr={np.mean(batch_psnrs):.4f} "
                           f"epoch_wall_s={time.perf_counter() - epoch_t0:.2f} "
                           f"peak_reserved_mb={torch.cuda.max_memory_reserved(accelerator.device) / 1e6:.1f}")
            if accelerator.is_main_process:
                print(timing_info)
                log_line(log_dir, timing_info + '\n')
            del step_events
        losses.append(np.mean(batch_losses))
        losses_rec.append(np.mean(batch_losses_rec))
        losses_kl.append(np.mean(batch_losses_kl))
        losses_kl_kp.append(np.mean(batch_losses_kl_kp))
        losses_kl_feat.append(np.mean(batch_losses_kl_feat))
        losses_kl_dyn.append(np.mean(batch_losses_kl_dyn))
        losses_kl_scale.append(np.mean(batch_losses_kl_scale))
        losses_kl_depth.append(np.mean(batch_losses_kl_depth))
        losses_kl_obj_on.append(np.mean(batch_losses_kl_obj_on))
        losses_kl_context.append(np.mean(batch_losses_kl_context))
        if len(batch_psnrs) > 0:
            psnrs.append(np.mean(batch_psnrs))
        # scheduler
        if use_scheduler:
            scheduler.step()
            if accelerator.is_main_process:
                curr_lr = scheduler.get_lr()
                lr_str = f'learning rate: {curr_lr}'
                accelerator.print(curr_lr)
                log_line(log_dir, lr_str)
        # epoch summary
        log_str = format_epoch_summary(
            epoch=epoch,
            loss=losses[-1],
            loss_rec=losses_rec[-1],
            loss_kl=losses_kl[-1],
            kl_balance=kl_balance,
            loss_kl_kp=losses_kl_kp[-1],
            loss_kl_feat=losses_kl_feat[-1],
            loss_kl_scale=losses_kl_scale[-1],
            loss_kl_depth=losses_kl_depth[-1],
            loss_kl_obj_on=losses_kl_obj_on[-1],
            mu_tot=mu_tot,
            mu_offset=mu_offset,
            valid_loss=valid_loss,
            best_valid_loss=best_valid_loss,
            best_valid_epoch=best_valid_epoch,
            obj_on=obj_on,
            mu_scale=mu_scale,
            mu_depth=mu_depth,
            eval_epoch_freq=eval_epoch_freq,
            val_lpips=val_lpips if eval_im_metrics else None,
            best_val_lpips=best_val_lpips if eval_im_metrics else None,
            best_val_lpips_epoch=best_val_lpips_epoch if eval_im_metrics else None,
            psnr=psnrs[-1] if len(psnrs) > 0 else None,
            loss_kl_dyn=losses_kl_dyn[-1],
            loss_kl_context=losses_kl_context[-1]
        )

        accelerator.print(log_str)
        if accelerator.is_main_process:
            log_line(log_dir, log_str)
        # wait an unwrap model
        accelerator.wait_for_everyone()
        unwrapped_model = accelerator.unwrap_model(model)

        if plot_this_epoch:
            if accelerator.is_main_process:
                x = x.view(-1, *x.shape[2:])
                mu_plot = mu_tot.clamp(min=kp_range[0], max=kp_range[1])
                max_imgs = 8
                img_with_kp = plot_keypoints_on_image_batch(mu_plot, x,
                                                            radius=3, thickness=1, max_imgs=max_imgs, kp_range=kp_range)
                img_with_kp_p = plot_keypoints_on_image_batch(mu_p, x, radius=3, thickness=1, max_imgs=max_imgs,
                                                              kp_range=kp_range)
                # top-k
                with torch.no_grad():
                    z_base_var = model_output['z_base_var']
                    z_base_var = z_base_var.view(-1, *z_base_var.shape[2:])
                    logvar_sum = z_base_var.sum(-1) * obj_on.view(-1, *obj_on.shape[2:]).squeeze(-1)  # [bs, n_kp]
                    logvar_topk = torch.topk(logvar_sum, k=topk, dim=-1, largest=False)
                    indices = logvar_topk[1]  # [batch_size, topk]
                    batch_indices = torch.arange(mu_tot.shape[0]).view(-1, 1).to(mu_tot.device)
                    topk_kp = mu_tot[batch_indices, indices]
                    # bounding boxes
                    bb_scores = -1 * logvar_sum
                    hard_threshold = None
                kp_batch = mu_plot
                scale_batch = mu_scale.view(-1, *mu_scale.shape[2:])
                img_with_masks_nms, nms_ind = plot_bb_on_image_batch_from_z_scale_nms(kp_batch, scale_batch, x,
                                                                                      scores=bb_scores,
                                                                                      iou_thresh=iou_thresh,
                                                                                      thickness=1,
                                                                                      max_imgs=max_imgs,
                                                                                      hard_thresh=hard_threshold)
                alpha_masks = torch.where(alpha_masks < 0.05, 0.0, 1.0)
                if alpha_masks.shape[1] != bb_scores.shape[1]:
                    bb_scores = -1 * torch.topk(logvar_sum, k=alpha_masks.shape[1], dim=-1, largest=False)[0]
                img_with_masks_alpha_nms, _ = plot_bb_on_image_batch_from_masks_nms(alpha_masks, x,
                                                                                    scores=bb_scores,
                                                                                    iou_thresh=iou_thresh,
                                                                                    thickness=1,
                                                                                    max_imgs=max_imgs,
                                                                                    hard_thresh=hard_threshold)
                # hard_thresh: a general threshold for bb scores (set None to not use it)
                bb_str = f'\nbb scores: max: {bb_scores.max():.2f}, min: {bb_scores.min():.2f},' \
                         f' mean: {bb_scores.mean():.2f}\n'
                accelerator.print(bb_str)
                log_line(log_dir, bb_str)
                img_with_kp_topk = plot_keypoints_on_image_batch(topk_kp.clamp(min=kp_range[0], max=kp_range[1]), x,
                                                                 radius=3, thickness=1, max_imgs=max_imgs,
                                                                 kp_range=kp_range)
                img_with_seg_maps = create_segmentation_map(x=x, masks=alpha_masks, scores=bb_scores, alpha=0.7)

                dec_objects = model_output['dec_objects']
                bg = model_output['bg_rgb']
                vutils.save_image(torch.cat([x[:max_imgs, -3:], img_with_kp[:max_imgs, -3:].to(accelerator.device),
                                             rec_x[:max_imgs, -3:],
                                             img_with_kp_p[:max_imgs, -3:].to(accelerator.device),
                                             img_with_kp_topk[:max_imgs, -3:].to(accelerator.device),
                                             dec_objects[:max_imgs, -3:],
                                             img_with_masks_nms[:max_imgs, -3:].to(accelerator.device),
                                             img_with_masks_alpha_nms[:max_imgs, -3:].to(accelerator.device),
                                             img_with_seg_maps[:max_imgs, -3:],
                                             bg[:max_imgs, -3:]],
                                            dim=0).data.cpu(), '{}/image_{}.jpg'.format(fig_dir, epoch),
                                  nrow=8, pad_value=1)

                accelerator.save(unwrapped_model.state_dict(), os.path.join(save_dir, f'{ds}_gddlp{run_prefix}.pth'))
            # unwrapped_model (= model.module under DDP): also works with one process, where Accelerate does not wrap
            animate_trajectory_lpwm(unwrapped_model, config, epoch, device=accelerator.device, fig_dir=fig_dir,
                                    timestep_horizon=animation_horizon, num_trajetories=1,
                                    accelerator=accelerator, train=True, cond_steps=cond_steps)
            eval_model = unwrapped_model
            accelerator.print("validation step...")
            valid_loss = evaluate_validation_elbo_dyn(eval_model, config, epoch, batch_size=batch_size,
                                                      recon_loss_type=recon_loss_type, device=accelerator.device,
                                                      save_image=True, fig_dir=fig_dir, topk=topk,
                                                      recon_loss_func=recon_loss_func, beta_rec=beta_rec,
                                                      beta_dyn=beta_dyn, iou_thresh=iou_thresh,
                                                      timestep_horizon=timestep_horizon, beta_dyn_rec=beta_dyn_rec,
                                                      beta_kl=beta_kl, kl_balance=kl_balance, accelerator=accelerator,
                                                      animation_horizon=animation_horizon, beta_obj=beta_obj)
            log_str = f'validation loss: {valid_loss:.3f}\n'
            accelerator.print(log_str)
            if accelerator.is_main_process:
                log_line(log_dir, log_str)
            if best_valid_loss > valid_loss:
                log_str = f'validation loss updated: {best_valid_loss:.3f} -> {valid_loss:.3f}\n'
                accelerator.print(log_str)
                if accelerator.is_main_process:
                    log_line(log_dir, log_str)
                best_valid_loss = valid_loss
                best_valid_epoch = epoch
                accelerator.save(unwrapped_model.state_dict(),
                                 os.path.join(save_dir, f'{ds}_gddlp{run_prefix}_best.pth'))
            accelerator.wait_for_everyone()
            torch.cuda.empty_cache()
            if eval_im_metrics and epoch > 0:
                valid_imm_results = eval_lpwm_im_metric(unwrapped_model, accelerator.device, config,
                                                        timestep_horizon=animation_horizon, val_mode='val',
                                                        eval_dir=log_dir, use_all_ctx=ctx_for_eval,
                                                        cond_steps=cond_steps, batch_size=batch_size,
                                                        accelerator=accelerator)
                log_str = f'validation: lpips: {valid_imm_results["lpips"]:.3f}, '
                log_str += f'psnr: {valid_imm_results["psnr"]:.3f}, ssim: {valid_imm_results["ssim"]:.3f}\n'
                val_lpips = valid_imm_results['lpips']
                accelerator.print(log_str)
                if accelerator.is_main_process:
                    log_line(log_dir, log_str)
                if (not torch.isinf(torch.tensor(val_lpips))) and (best_val_lpips > val_lpips):
                    log_str = f'validation lpips updated: {best_val_lpips:.3f} -> {val_lpips:.3f}\n'
                    accelerator.print(log_str)
                    if accelerator.is_main_process:
                        log_line(log_dir, log_str)
                    best_val_lpips = val_lpips
                    best_val_lpips_epoch = epoch
                    accelerator.save(unwrapped_model.state_dict(),
                                     os.path.join(save_dir, f'{ds}_gddlp{run_prefix}_best_lpips.pth'))
                accelerator.wait_for_everyone()
                torch.cuda.empty_cache()
        valid_losses.append(valid_loss)
        if eval_im_metrics:
            val_lpipss.append(val_lpips)
        # plot graphs
        if epoch > start_epoch and accelerator.is_main_process:
            metrics_data = [
                (losses[1:], "Total Loss", "#2d72bc", True),
                (losses_kl[1:], "KL Loss", "#c92a2a", True),
                (losses_rec[1:], "Reconstruction Loss", "#087f5b", True),
                (valid_losses[1:], "Validation Loss", "#862e9c", True),
            ]
            save_metrics_data(metrics_data, run_name, save_dir=os.path.join(save_dir, 'metrics'))
            plot_training_metrics(metrics_data, run_name, fig_dir, max_plots_per_figure=4)
        if resume_path is not None:
            rng = {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state(),
                   'cuda': torch.cuda.get_rng_state(accelerator.device) if accelerator.device.type == 'cuda' else None,
                   'loader': loader_kwargs['generator'].get_state() if 'generator' in loader_kwargs else None}
            rngs = gather_object([rng])  # one entry per process, in process order
            if accelerator.is_main_process:
                history = dict(losses=losses, losses_rec=losses_rec, losses_kl=losses_kl, losses_kl_kp=losses_kl_kp,
                               losses_kl_feat=losses_kl_feat, losses_kl_dyn=losses_kl_dyn,
                               losses_kl_scale=losses_kl_scale, losses_kl_depth=losses_kl_depth,
                               losses_kl_obj_on=losses_kl_obj_on, losses_kl_context=losses_kl_context,
                               valid_losses=valid_losses, psnrs=psnrs, valid_loss=valid_loss,
                               best_valid_loss=best_valid_loss, best_valid_epoch=best_valid_epoch)
                if eval_im_metrics:
                    history.update(val_lpipss=val_lpipss, val_lpips=val_lpips, best_val_lpips=best_val_lpips,
                                   best_val_lpips_epoch=best_val_lpips_epoch)
                state = {'epoch': epoch, 'iteration': iteration, 'warmup_iteration': warmup_iteration,
                         'num_processes': accelerator.num_processes,
                         'model': accelerator.unwrap_model(model).state_dict(), 'optimizer': optimizer.state_dict(),
                         'scheduler': scheduler.state_dict() if scheduler is not None else None,
                         'history': history, 'rng': rngs}
                if keep_every_steps and iteration % keep_every_steps == 0:
                    # before resume.pth: a kill between the two saves redoes this epoch, which writes these weights
                    # again (overwritten, so a kept file always belongs to the run that continues)
                    keep_path = os.path.join(save_dir, 'keep', f'{ds}_gddlp{run_prefix}_{iteration}.pth')
                    os.makedirs(os.path.dirname(keep_path), exist_ok=True)
                    torch.save(state['model'], keep_path + '.tmp')
                    os.replace(keep_path + '.tmp', keep_path)
                    log_line(log_dir, f'kept model weights: {keep_path}\n')
                torch.save(state, resume_path + '.tmp')
                os.replace(resume_path + '.tmp', resume_path)  # atomic: a kill during the save keeps the old state
                log_line(log_dir, f'resume state saved: epoch {epoch}, iteration {iteration}\n')
            accelerator.wait_for_everyone()

    accelerator.wait_for_everyone()
    unwrapped_model = accelerator.unwrap_model(model)
    if log_step_timing:
        # DDP keeps the replicas identical only if gradients were all-reduced every step: equal hashes on all
        # processes after training = synchronized
        final_hash = hashlib.sha256(b"".join(p.detach().cpu().numpy().tobytes()
                                             for p in unwrapped_model.parameters())).hexdigest()[:16]
        print(f"[final-weights] process {accelerator.process_index}/{accelerator.num_processes} "
              f"sha256={final_hash}", flush=True)
    return unwrapped_model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LPWM Multi-GPU Training")
    parser.add_argument("-d", "--dataset", type=str, default='balls',
                        help="dataset of to train the model on: ['balls', 'traffic', 'clevrer', 'obj3d', 'phyre]")
    args = parser.parse_args()

    ds = args.dataset
    if ds.endswith('json'):
        conf_path = ds
    else:
        conf_path = os.path.join('./configs', f'{ds}.json')

    train_ddlp(conf_path)
