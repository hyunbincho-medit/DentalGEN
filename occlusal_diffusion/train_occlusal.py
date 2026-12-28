#!/usr/bin/env python
# coding=utf-8
# Copyright 2023 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and

import argparse
import json
import logging
import math
import os
import random
import shutil
from pathlib import Path

import accelerate
import datasets
import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.checkpoint
import transformers
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.state import AcceleratorState
from accelerate.utils import ProjectConfiguration, set_seed
from datasets import load_dataset
from huggingface_hub import create_repo, upload_folder
from packaging import version
from torchvision import transforms
from tqdm.auto import tqdm
from transformers import CLIPTextModel, CLIPTokenizer
from transformers.utils import ContextManagers

import diffusers
from diffusers import AutoencoderKL, DDIMScheduler, DDPMScheduler, UNet2DConditionModel
from diffusers.optimization import get_scheduler
from diffusers.training_utils import EMAModel, compute_snr
from diffusers.utils import check_min_version, deprecate, is_wandb_available
from diffusers.utils.import_utils import is_xformers_available
from ConLDM3DPipeline import ConLDM3DPipeline
from PIL import Image
import torch.nn as nn
import cv2


if is_wandb_available():
    import wandb


# Will error if the minimal version of diffusers is not installed. Remove at your own risks.
check_min_version("0.22.0.dev0")

logger = get_logger(__name__, log_level="INFO")


def pil_to_tensor(image, unsqueeze=True):
    image = np.asarray(image, np.float32)
    if len(image.shape) == 2:
        image = image / (2 ** 16 - 1)
        image = torch.from_numpy(image)[None, ...]
    elif len(image.shape) == 3 and image.shape[2] == 3:
        image = image / 255
        image = image.transpose(2, 0, 1)
        image = torch.from_numpy(image)
    if unsqueeze:
        image = image.unsqueeze(0)
    return image.float()


def rotate_rgbd(rgb, depth, deg):
    """Rotate about the optical axis, which equals turning the scene. Background never bleeds into the surface."""
    rgb, depth = np.asarray(rgb, np.float32), np.asarray(depth, np.float32) / (2 ** 16 - 1)
    h, w = depth.shape
    M = cv2.getRotationMatrix2D((w / 2 - 0.5, h / 2 - 0.5), deg, 1.0)
    fg = (depth < 1).astype(np.float32)
    keep = cv2.warpAffine(fg, M, (w, h), flags=cv2.INTER_NEAREST) > 0
    weight = np.maximum(cv2.warpAffine(fg, M, (w, h), flags=cv2.INTER_LINEAR), 1e-3)
    d = np.where(keep, cv2.warpAffine(depth * fg, M, (w, h), flags=cv2.INTER_LINEAR) / weight, 1.0)
    c = cv2.warpAffine(rgb * fg[..., None], M, (w, h), flags=cv2.INTER_LINEAR) / weight[..., None] * keep[..., None]
    return Image.fromarray(c.clip(0, 255).round().astype(np.uint8)), Image.fromarray((d.clip(0, 1) * 65535).round().astype(np.uint16))


def zero_snr_betas(scheduler):
    """Rescale betas to zero terminal SNR (arXiv 2305.08891), so flat black/white backgrounds can be generated."""
    abar = scheduler.alphas_cumprod.double().sqrt()
    abar = (abar - abar[-1]) * abar[0] / (abar[0] - abar[-1])
    abar = abar ** 2
    alphas = torch.cat([abar[:1], abar[1:] / abar[:-1]])
    return (1 - alphas).clamp(0, 1).float().numpy()


def sampling_scheduler(noise_scheduler):
    c = noise_scheduler.config
    return DDIMScheduler(num_train_timesteps=c.num_train_timesteps, beta_start=c.beta_start, beta_end=c.beta_end, beta_schedule=c.beta_schedule,
                         trained_betas=c.trained_betas, prediction_type=c.prediction_type, clip_sample=False, set_alpha_to_one=True,
                         timestep_spacing="trailing")


def log_validation(vae, text_encoder, tokenizer, unet, args, accelerator, weight_dtype, epoch, noise_scheduler):
    logger.info("Running validation... ")

    pipeline = ConLDM3DPipeline.from_pretrained(
        args.pretrained_model_name_or_path,
        vae=accelerator.unwrap_model(vae),
        text_encoder=accelerator.unwrap_model(text_encoder),
        tokenizer=tokenizer,
        unet=accelerator.unwrap_model(unet),
        safety_checker=None,
        revision=args.revision,
        torch_dtype=weight_dtype,
    )
    if args.zero_snr:
        pipeline.scheduler = sampling_scheduler(noise_scheduler)
    pipeline = pipeline.to(accelerator.device)
    pipeline.set_progress_bar_config(disable=True)
    vae.enable_slicing()  # decode one image at a time

    if args.enable_xformers_memory_efficient_attention:
        pipeline.enable_xformers_memory_efficient_attention()

    if args.seed is None:
        generator = None
    else:
        generator = torch.Generator(device=accelerator.device).manual_seed(args.seed)


    # Same cases and seeds every time, so the curve is comparable between checkpoints.
    with open(args.validation_jsonl) as f:
        items = [json.loads(line) for line in f][:args.max_validation_items]
    sums, panels = {"rgb_l1": 0.0, "depth_l1": 0.0, "surface_mm": 0.0, "iou": 0.0}, []
    for start in range(0, len(items), args.validation_batch_size):
        batch = items[start:start + args.validation_batch_size]
        load = lambda name: torch.stack([torch.cat((pil_to_tensor(Image.open(it[name + "_rgb"]), unsqueeze=False),
                                                    pil_to_tensor(Image.open(it[name + "_depth"]), unsqueeze=False))) for it in batch])
        gt, adjacent, opposite = load("crown"), load("adjacent_margin"), load("opposite")
        generator = torch.Generator(device=accelerator.device).manual_seed(args.seed or 0)
        with torch.autocast("cuda"):
            output = pipeline(prompt=[it["text"] for it in batch], adjacent_image=adjacent, opposite_image=opposite,
                              guidance_scale=args.validation_guidance, generator=generator, output_type="np")
        pred = torch.from_numpy(np.concatenate([np.asarray(output.rgb), np.asarray(output.depth).reshape(len(batch), *gt.shape[2:], 1)], -1)).permute(0, 3, 1, 2).float()
        for k in range(len(batch)):
            mg, mp = gt[k, 3] < 0.8, pred[k, 3] < 0.8  # crowns lie at 0.36-0.64, background at 1
            both = mg & mp
            sums["rgb_l1"] += (pred[k, :3] - gt[k, :3]).abs().mean().item()
            sums["depth_l1"] += (pred[k, 3] - gt[k, 3]).abs().mean().item()
            # depth unit = 1.8 camera units, 1 camera unit = 28 mm
            sums["surface_mm"] += ((pred[k, 3] - gt[k, 3]).abs()[both].mean().item() if both.any() else 1.8) * 1.8 * 28.0
            sums["iou"] += (both.sum() / (mg | mp).sum().clamp(min=1)).item()
            if len(panels) < 8:
                g3 = lambda d: ((d - 0.2) / 0.5).clamp(0, 1)[None].repeat(3, 1, 1)
                panels.append(torch.cat([adjacent[k, :3], opposite[k, :3], gt[k, :3], pred[k, :3], g3(gt[k, 3]), g3(pred[k, 3])], 2)[:, ::2, ::2])
    metrics = {k: v / len(items) for k, v in sums.items()}
    for tracker in accelerator.trackers:
        if tracker.name == "tensorboard":
            tracker.writer.add_images("adjacent|opposite|gt|pred|gt_depth|pred_depth", torch.stack(panels), epoch)
    transforms.functional.to_pil_image(torch.cat(panels, 1).clamp(0, 1)).save(os.path.join(args.output_dir, f"val_{epoch:06d}.png"))

    del pipeline
    torch.cuda.empty_cache()

    return metrics


def parse_args():
    parser = argparse.ArgumentParser(description="Simple example of a training script.")
    parser.add_argument(
        "--input_perturbation", type=float, default=0, help="The scale of input perturbation. Recommended 0.1."
    )
    parser.add_argument(
        "--pretrained_model_name_or_path",
        type=str,
        default=None,
        required=True,
        help="Path to pretrained model or model identifier from huggingface.co/models.",
    )
    parser.add_argument(
        "--revision",
        type=str,
        default=None,
        required=False,
        help="Revision of pretrained model identifier from huggingface.co/models.",
    )
    parser.add_argument(
        "--dataset_name",
        type=str,
        default=None,
        help=(
            "The name of the Dataset (from the HuggingFace hub) to train on (could be your own, possibly private,"
            " dataset). It can also be a path pointing to a local copy of a dataset in your filesystem,"
            " or to a folder containing files that 🤗 Datasets can understand."
        ),
    )
    parser.add_argument(
        "--dataset_config_name",
        type=str,
        default=None,
        help="The config of the Dataset, leave as None if there's only one config.",
    )
    parser.add_argument(
        "--train_data_dir",
        type=str,
        default=None,
        help=(
            "A folder containing the training data. Folder contents must follow the structure described in"
            " https://huggingface.co/docs/datasets/image_dataset#imagefolder. In particular, a `metadata.jsonl` file"
            " must exist to provide the captions for the images. Ignored if `dataset_name` is specified."
        ),
    )
    parser.add_argument(
        "--crown_depth_column", type=str, default="crown_depth",
        help="The column of the dataset containing the crown depth image."
    )
    parser.add_argument(
        "--crown_rgb_column", type=str, default="crown_rgb",
        help="The column of the dataset containing the crown rgb image."
    )
    parser.add_argument(
        "--caption_column",
        type=str,
        default="text",
        help="The column of the dataset containing a caption or a list of captions.",
    )
    parser.add_argument(
        "--max_train_samples",
        type=int,
        default=None,
        help=(
            "For debugging purposes or quicker training, truncate the number of training examples to this "
            "value if set."
        ),
    )
    parser.add_argument(
        "--validation_dirs",
        type=str,
        default=None,
        nargs="+",
        help=("A set of prompts evaluated every `--validation_epochs` and logged to `--report_to`."),
    )
    parser.add_argument("--validation_jsonl", type=str, default=None, help="Metadata jsonl of the validation split.")
    parser.add_argument("--max_validation_items", type=int, default=32)
    parser.add_argument("--validation_batch_size", type=int, default=4)
    parser.add_argument("--validation_guidance", type=float, default=1.0)
    parser.add_argument("--cache_latents", action="store_true", help="Encode all images once; the frozen VAE gives the same latents every epoch.")
    parser.add_argument("--rotate_aug", type=float, default=0.0, help="Max rotation (deg) about the viewing axis; needs --cache_latents.")
    parser.add_argument("--aug_copies", type=int, default=8, help="Cached versions per image: one original, the rest rotated.")
    parser.add_argument("--zero_snr", action="store_true", help="Zero terminal SNR betas with v-prediction.")
    parser.add_argument("--init_unet", type=str, default=None, help="Folder of a trained 12-channel UNet (e.g. runs/x/best/unet_ema) to start from.")
    parser.add_argument("--detail_loss", type=float, default=0.0,
                        help="Weight of a loss on the Laplacian of the predicted clean latent (v-prediction only): keeps fissures and cusps from being smoothed.")
    parser.add_argument("--conv_in_lr_mult", type=float, default=1.0,
                        help="LR multiplier of conv_in: its condition channels start at zero and learn too slowly otherwise.")
    parser.add_argument("--caption_dropout", type=float, default=0.1, help="Needed for guidance > 1 at inference.")
    parser.add_argument(
        "--num_validation_images",
        type=int,
        default=2,
        help="Number of images to be generated for each `--validation_dirs`",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="sd-model-finetuned",
        help="The output directory where the model predictions and checkpoints will be written.",
    )
    parser.add_argument(
        "--cache_dir",
        type=str,
        default=None,
        help="The directory where the downloaded models and datasets will be stored.",
    )
    parser.add_argument("--seed", type=int, default=None, help="A seed for reproducible training.")
    parser.add_argument(
        "--resolution",
        type=int,
        default=512,
        help=(
            "The resolution for input images, all the images in the train/validation dataset will be resized to this"
            " resolution"
        ),
    )
    parser.add_argument(
        "--center_crop",
        default=False,
        action="store_true",
        help=(
            "Whether to center crop the input images to the resolution. If not set, the images will be randomly"
            " cropped. The images will be resized to the resolution first before cropping."
        ),
    )
    parser.add_argument(
        "--random_flip",
        action="store_true",
        help="whether to randomly flip images horizontally",
    )
    parser.add_argument(
        "--train_batch_size", type=int, default=16, help="Batch size (per device) for the training dataloader."
    )
    parser.add_argument("--num_train_epochs", type=int, default=100)
    parser.add_argument(
        "--max_train_steps",
        type=int,
        default=None,
        help="Total number of training steps to perform.  If provided, overrides num_train_epochs.",
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=1,
        help="Number of updates steps to accumulate before performing a backward/update pass.",
    )
    parser.add_argument(
        "--gradient_checkpointing",
        action="store_true",
        help="Whether or not to use gradient checkpointing to save memory at the expense of slower backward pass.",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=1e-4,
        help="Initial learning rate (after the potential warmup period) to use.",
    )
    parser.add_argument(
        "--scale_lr",
        action="store_true",
        default=False,
        help="Scale the learning rate by the number of GPUs, gradient accumulation steps, and batch size.",
    )
    parser.add_argument(
        "--lr_scheduler",
        type=str,
        default="constant",
        help=(
            'The scheduler type to use. Choose between ["linear", "cosine", "cosine_with_restarts", "polynomial",'
            ' "constant", "constant_with_warmup"]'
        ),
    )
    parser.add_argument(
        "--lr_warmup_steps", type=int, default=500, help="Number of steps for the warmup in the lr scheduler."
    )
    parser.add_argument(
        "--snr_gamma",
        type=float,
        default=None,
        help="SNR weighting gamma to be used if rebalancing the loss. Recommended value is 5.0. "
        "More details here: https://arxiv.org/abs/2303.09556.",
    )
    parser.add_argument(
        "--use_8bit_adam", action="store_true", help="Whether or not to use 8-bit Adam from bitsandbytes."
    )
    parser.add_argument(
        "--allow_tf32",
        action="store_true",
        help=(
            "Whether or not to allow TF32 on Ampere GPUs. Can be used to speed up training. For more information, see"
            " https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices"
        ),
    )
    parser.add_argument("--use_ema", action="store_true", help="Whether to use EMA model.")
    parser.add_argument(
        "--non_ema_revision",
        type=str,
        default=None,
        required=False,
        help=(
            "Revision of pretrained non-ema model identifier. Must be a branch, tag or git identifier of the local or"
            " remote repository specified with --pretrained_model_name_or_path."
        ),
    )
    parser.add_argument(
        "--dataloader_num_workers",
        type=int,
        default=0,
        help=(
            "Number of subprocesses to use for data loading. 0 means that the data will be loaded in the main process."
        ),
    )
    parser.add_argument("--adam_beta1", type=float, default=0.9, help="The beta1 parameter for the Adam optimizer.")
    parser.add_argument("--adam_beta2", type=float, default=0.999, help="The beta2 parameter for the Adam optimizer.")
    parser.add_argument("--adam_weight_decay", type=float, default=1e-2, help="Weight decay to use.")
    parser.add_argument("--adam_epsilon", type=float, default=1e-08, help="Epsilon value for the Adam optimizer")
    parser.add_argument("--max_grad_norm", default=1.0, type=float, help="Max gradient norm.")
    parser.add_argument("--push_to_hub", action="store_true", help="Whether or not to push the model to the Hub.")
    parser.add_argument("--hub_token", type=str, default=None, help="The token to use to push to the Model Hub.")
    parser.add_argument(
        "--prediction_type",
        type=str,
        default=None,
        help="The prediction_type that shall be used for training. Choose between 'epsilon' or 'v_prediction' or leave `None`. If left to `None` the default prediction type of the scheduler: `noise_scheduler.config.prediciton_type` is chosen.",
    )
    parser.add_argument(
        "--hub_model_id",
        type=str,
        default=None,
        help="The name of the repository to keep in sync with the local `output_dir`.",
    )
    parser.add_argument(
        "--logging_dir",
        type=str,
        default="logs",
        help=(
            "[TensorBoard](https://www.tensorflow.org/tensorboard) log directory. Will default to"
            " *output_dir/runs/**CURRENT_DATETIME_HOSTNAME***."
        ),
    )
    parser.add_argument(
        "--mixed_precision",
        type=str,
        default=None,
        choices=["no", "fp16", "bf16"],
        help=(
            "Whether to use mixed precision. Choose between fp16 and bf16 (bfloat16). Bf16 requires PyTorch >="
            " 1.10.and an Nvidia Ampere GPU.  Default to the value of accelerate config of the current system or the"
            " flag passed with the `accelerate.launch` command. Use this argument to override the accelerate config."
        ),
    )
    parser.add_argument(
        "--report_to",
        type=str,
        default="tensorboard",
        help=(
            'The integration to report the results and logs to. Supported platforms are `"tensorboard"`'
            ' (default), `"wandb"` and `"comet_ml"`. Use `"all"` to report to all integrations.'
        ),
    )
    parser.add_argument("--local_rank", type=int, default=-1, help="For distributed training: local_rank")
    parser.add_argument(
        "--checkpointing_steps",
        type=int,
        default=500,
        help=(
            "Save a checkpoint of the training state every X updates. These checkpoints are only suitable for resuming"
            " training using `--resume_from_checkpoint`."
        ),
    )
    parser.add_argument(
        "--checkpoints_total_limit",
        type=int,
        default=None,
        help=("Max number of checkpoints to store."),
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help=(
            "Whether training should be resumed from a previous checkpoint. Use a path saved by"
            ' `--checkpointing_steps`, or `"latest"` to automatically select the last available checkpoint.'
        ),
    )
    parser.add_argument(
        "--enable_xformers_memory_efficient_attention", action="store_true", help="Whether or not to use xformers."
    )
    parser.add_argument("--noise_offset", type=float, default=0, help="The scale of noise offset.")
    parser.add_argument(
        "--validation_epochs",
        type=int,
        default=5,
        help="Run validation every X epochs.",
    )
    parser.add_argument(
        "--tracker_project_name",
        type=str,
        default="text2image-fine-tune",
        help=(
            "The `project_name` argument passed to Accelerator.init_trackers for"
            " more information see https://huggingface.co/docs/accelerate/v0.17.0/en/package_reference/accelerator#accelerate.Accelerator"
        ),
    )

    args = parser.parse_args()
    env_local_rank = int(os.environ.get("LOCAL_RANK", -1))
    if env_local_rank != -1 and env_local_rank != args.local_rank:
        args.local_rank = env_local_rank

    # Sanity checks
    if args.dataset_name is None and args.train_data_dir is None:
        raise ValueError("Need either a dataset name or a training folder.")

    # default to using the same revision for the non-ema model if not specified
    if args.non_ema_revision is None:
        args.non_ema_revision = args.revision

    return args


def main():
    args = parse_args()

    if args.non_ema_revision is not None:
        deprecate(
            "non_ema_revision!=None",
            "0.15.0",
            message=(
                "Downloading 'non_ema' weights from revision branches of the Hub is deprecated. Please make sure to"
                " use `--variant=non_ema` instead."
            ),
        )
    logging_dir = os.path.join(args.output_dir, args.logging_dir)

    accelerator_project_config = ProjectConfiguration(project_dir=args.output_dir, logging_dir=logging_dir)

    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with=args.report_to,
        project_config=accelerator_project_config,
    )

    # Make one log on every process with the configuration for debugging.
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    logger.info(accelerator.state, main_process_only=False)
    if accelerator.is_local_main_process:
        datasets.utils.logging.set_verbosity_warning()
        transformers.utils.logging.set_verbosity_warning()
        diffusers.utils.logging.set_verbosity_info()
    else:
        datasets.utils.logging.set_verbosity_error()
        transformers.utils.logging.set_verbosity_error()
        diffusers.utils.logging.set_verbosity_error()

    # If passed along, set the training seed now.
    if args.seed is not None:
        set_seed(args.seed)

    # Handle the repository creation
    if accelerator.is_main_process:
        if args.output_dir is not None:
            os.makedirs(args.output_dir, exist_ok=True)

        if args.push_to_hub:
            repo_id = create_repo(
                repo_id=args.hub_model_id or Path(args.output_dir).name, exist_ok=True, token=args.hub_token
            ).repo_id

    # Load scheduler, tokenizer and models.
    noise_scheduler = DDPMScheduler.from_pretrained(args.pretrained_model_name_or_path, subfolder="scheduler")
    if args.zero_snr:
        noise_scheduler = DDPMScheduler.from_config(
            noise_scheduler.config, trained_betas=zero_snr_betas(noise_scheduler).tolist(), prediction_type="v_prediction")
    tokenizer = CLIPTokenizer.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="tokenizer", revision=args.revision
    )

    def deepspeed_zero_init_disabled_context_manager():
        """
        returns either a context list that includes one that will disable zero.Init or an empty context list
        """
        deepspeed_plugin = AcceleratorState().deepspeed_plugin if accelerate.state.is_initialized() else None
        if deepspeed_plugin is None:
            return []

        return [deepspeed_plugin.zero3_init_context_manager(enable=False)]

    # Currently Accelerate doesn't know how to handle multiple models under Deepspeed ZeRO stage 3.
    # For this to work properly all models must be run through `accelerate.prepare`. But accelerate
    # will try to assign the same optimizer with the same weights to all models during
    # `deepspeed.initialize`, which of course doesn't work.
    #
    # For now the following workaround will partially support Deepspeed ZeRO-3, by excluding the 2
    # frozen models from being partitioned during `zero.Init` which gets called during
    # `from_pretrained` So CLIPTextModel and AutoencoderKL will not enjoy the parameter sharding
    # across multiple gpus and only UNet2DConditionModel will get ZeRO sharded.
    with ContextManagers(deepspeed_zero_init_disabled_context_manager()):
        text_encoder = CLIPTextModel.from_pretrained(
            args.pretrained_model_name_or_path, subfolder="text_encoder", revision=args.revision
        )
        vae = AutoencoderKL.from_pretrained(
            args.pretrained_model_name_or_path, subfolder="vae", revision=args.revision
        )

    unet = UNet2DConditionModel.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="unet", in_channels=12, low_cpu_mem_usage=False,
        ignore_mismatched_sizes=True, revision=args.non_ema_revision
    )

    # copy the pretrained params
    original_unet = UNet2DConditionModel.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="unet", revision=args.non_ema_revision
    )

    # modify U-Net conv_in parameters
    with torch.no_grad():
        original_weights = original_unet.conv_in.weight.clone()
        new_weights = unet.conv_in.weight
        new_weights[:, :4, :, :] = original_weights
        new_weights[:, 4:, :, :] = 0.0
        unet.conv_in.weight = torch.nn.Parameter(new_weights)

    # verification
    print("\nVerifying the weights...")
    print(f"Sum of weights for original channels (0-3): {torch.sum(unet.conv_in.weight[:, :4, :, :])}")
    print(f"Sum of weights for new channels (4-7): {torch.sum(unet.conv_in.weight[:, 4:, :, :])}")

    # del temp model
    del original_unet
    if args.init_unet:
        unet.load_state_dict(UNet2DConditionModel.from_pretrained(args.init_unet).state_dict())
        print(f"UNet initialised from {args.init_unet}")
    print("\nOriginal U-Net memory released. Finetuning can now begin with zero-initialized conditional weights.")

    # Freeze vae and text_encoder and set unet to trainable
    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    unet.train()

    # Create EMA for the unet.
    if args.use_ema:
        ema_unet = EMAModel(unet.parameters(), model_cls=UNet2DConditionModel, model_config=unet.config)

    if args.enable_xformers_memory_efficient_attention:
        if is_xformers_available():
            import xformers

            xformers_version = version.parse(xformers.__version__)
            if xformers_version == version.parse("0.0.16"):
                logger.warn(
                    "xFormers 0.0.16 cannot be used for training in some GPUs. If you observe problems during training, please update xFormers to at least 0.0.17. See https://huggingface.co/docs/diffusers/main/en/optimization/xformers for more details."
                )
            unet.enable_xformers_memory_efficient_attention()
        else:
            raise ValueError("xformers is not available. Make sure it is installed correctly")

    # `accelerate` 0.16.0 will have better support for customized saving
    if version.parse(accelerate.__version__) >= version.parse("0.16.0"):
        # create custom saving & loading hooks so that `accelerator.save_state(...)` serializes in a nice format
        def save_model_hook(models, weights, output_dir):
            if accelerator.is_main_process:
                if args.use_ema:
                    ema_unet.save_pretrained(os.path.join(output_dir, "unet_ema"))

                for i, model in enumerate(models):
                    model.save_pretrained(os.path.join(output_dir, "unet"))

                    # make sure to pop weight so that corresponding model is not saved again
                    weights.pop()

        def load_model_hook(models, input_dir):
            if args.use_ema:
                load_model = EMAModel.from_pretrained(os.path.join(input_dir, "unet_ema"), UNet2DConditionModel)
                ema_unet.load_state_dict(load_model.state_dict())
                ema_unet.to(accelerator.device)
                del load_model

            for i in range(len(models)):
                # pop models so that they are not loaded again
                model = models.pop()

                # load diffusers style into model
                load_model = UNet2DConditionModel.from_pretrained(input_dir, subfolder="unet")
                model.register_to_config(**load_model.config)

                model.load_state_dict(load_model.state_dict())
                del load_model

        accelerator.register_save_state_pre_hook(save_model_hook)
        accelerator.register_load_state_pre_hook(load_model_hook)

    if args.gradient_checkpointing:
        unet.enable_gradient_checkpointing()

    # Enable TF32 for faster training on Ampere GPUs,
    # cf https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices
    if args.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True

    if args.scale_lr:
        args.learning_rate = (
            args.learning_rate * args.gradient_accumulation_steps * args.train_batch_size * accelerator.num_processes
        )

    # Initialize the optimizer
    if args.use_8bit_adam:
        try:
            import bitsandbytes as bnb
        except ImportError:
            raise ImportError(
                "Please install bitsandbytes to use 8-bit Adam. You can do so by running `pip install bitsandbytes`"
            )

        optimizer_cls = bnb.optim.AdamW8bit
    else:
        optimizer_cls = torch.optim.AdamW

    conv_in = list(unet.conv_in.parameters())
    conv_in_ids = {id(p) for p in conv_in}
    optimizer = optimizer_cls(
        [{"params": [p for p in unet.parameters() if id(p) not in conv_in_ids]},
         {"params": conv_in, "lr": args.learning_rate * args.conv_in_lr_mult}],
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        weight_decay=args.adam_weight_decay,
        eps=args.adam_epsilon,
    )

    # Get the datasets: you can either provide your own training and evaluation files (see below)
    # or specify a Dataset from the hub (the dataset will be downloaded automatically from the datasets Hub).

    # In distributed training, the load_dataset function guarantees that only one local process can concurrently
    # download the dataset.
    if args.dataset_name is not None:
        # Downloading and loading a dataset from the hub.
        dataset = load_dataset(
            args.dataset_name,
            args.dataset_config_name,
            cache_dir=args.cache_dir,
            data_dir=args.train_data_dir,
        )
    else:
        data_files = {}
        if args.train_data_dir.endswith(".jsonl"):
            dataset = load_dataset("json", data_files={"train": args.train_data_dir}, cache_dir=args.cache_dir)
            for c in [c for c in dataset["train"].column_names if c.endswith(("_rgb", "_depth"))]:
                dataset["train"] = dataset["train"].cast_column(c, datasets.Image())
        elif args.train_data_dir is not None:
            data_files["train"] = os.path.join(args.train_data_dir, "**")
        if data_files:
            dataset = load_dataset(
                "imagefolder",
                data_files=data_files,
                cache_dir=args.cache_dir,
            )
        # See more about loading custom images at
        # https://huggingface.co/docs/datasets/v2.4.0/en/image_load#imagefolder

    # Preprocessing the datasets.
    # We need to tokenize inputs and targets.
    column_names = dataset["train"].column_names

    # 6. Get the column names for input/target.
    crown_depth_column = args.crown_depth_column
    if crown_depth_column not in column_names:
        raise ValueError(
            f"--crown_depth_column' value '{args.crown_depth_column}' needs to be one of: {', '.join(column_names)}"
        )


    crown_rgb_column = args.crown_rgb_column
    if crown_rgb_column not in crown_rgb_column:
        raise ValueError(
            f"`--image_column` value '{args.crown_rgb_column}' not found in dataset columns. Dataset columns are: {', '.join(column_names)}"
        )

    caption_column = args.caption_column
    if caption_column not in column_names:
        raise ValueError(
            f"--caption_column' value '{args.caption_column}' needs to be one of: {', '.join(column_names)}"
        )


    # Preprocessing the datasets.
    # We need to tokenize input captions and transform the images.
    def tokenize_captions(examples, is_train=True):
        captions = []
        for caption in examples[caption_column]:
            if isinstance(caption, str):
                captions.append("" if is_train and random.random() < args.caption_dropout else caption)
            elif isinstance(caption, (list, np.ndarray)):
                # take a random caption if there are multiple
                captions.append(random.choice(caption) if is_train else caption[0])
            else:
                raise ValueError(
                    f"Caption column `{caption_column}` should contain either strings or lists of strings."
                )
        inputs = tokenizer(
            captions, max_length=tokenizer.model_max_length, padding="max_length", truncation=True, return_tensors="pt"
        )
        return inputs.input_ids

    # Preprocessing the datasets.
    train_transforms = transforms.Compose(
        [
            transforms.Normalize([0.5], [0.5]),
        ]
    )

    rotation = {"on": False}  # switched on while caching the rotated copies

    def preprocess_train(examples):
        if rotation["on"]:
            for i in range(len(examples["opposite_rgb"])):
                deg = random.uniform(-args.rotate_aug, args.rotate_aug)
                for c, d in ((crown_rgb_column, crown_depth_column), ("adjacent_margin_rgb", "adjacent_margin_depth"), ("opposite_rgb", "opposite_depth")):
                    examples[c][i], examples[d][i] = rotate_rgbd(examples[c][i], examples[d][i], deg)
        depths = [pil_to_tensor(depth, unsqueeze=False) for depth in examples[crown_depth_column]]  # uint16 -> float32
        depths = [train_transforms(depth) for depth in depths]  # normalize
        rgbs = [pil_to_tensor(rgb, unsqueeze=False) for rgb in examples[crown_rgb_column]]
        rgbs = [train_transforms(rgb) for rgb in rgbs]  # normalize
        gt_rgbds = [torch.cat((rgb, depth), dim=0) for rgb, depth in zip(rgbs, depths)]

        adjacent_margin_depths = [pil_to_tensor(depth, unsqueeze=False) for depth in examples["adjacent_margin_depth"]]
        adjacent_margin_depths = [train_transforms(depth) for depth in adjacent_margin_depths]  # normalize
        adjacent_margin_rgbs = [pil_to_tensor(rgb, unsqueeze=False) for rgb in examples["adjacent_margin_rgb"]]
        adjacent_margin_rgbs = [train_transforms(rgb) for rgb in adjacent_margin_rgbs]  # normalize
        adjacent_margin_rgbds = [torch.cat((rgb, depth), dim=0) for rgb, depth in zip(adjacent_margin_rgbs, adjacent_margin_depths)]

        opposite_depths = [pil_to_tensor(depth, unsqueeze=False) for depth in examples["opposite_depth"]]
        opposite_depths = [train_transforms(depth) for depth in opposite_depths]  # normalize
        opposite_rgbs = [pil_to_tensor(rgb, unsqueeze=False) for rgb in examples["opposite_rgb"]]
        opposite_rgbs = [train_transforms(rgb) for rgb in opposite_rgbs]  # normalize
        opposite_rgbds = [torch.cat((rgb, depth), dim=0) for rgb, depth in zip(opposite_rgbs, opposite_depths)]

        examples["pixel_values"] = gt_rgbds
        examples["adjacent_margin_rgbds"] = adjacent_margin_rgbds
        examples["opposite_rgbds"] = opposite_rgbds
        examples["input_ids"] = tokenize_captions(examples)

        return examples

    with accelerator.main_process_first():
        if args.max_train_samples is not None:
            dataset["train"] = dataset["train"].shuffle(seed=args.seed).select(range(args.max_train_samples))
        # Set the training transforms
        train_dataset = dataset["train"].with_transform(preprocess_train)

    def collate_fn(examples):
        gt_rgbds = torch.stack([example["pixel_values"] for example in examples])
        gt_rgbds = gt_rgbds.to(memory_format=torch.contiguous_format).float()

        adjacent_margin_rgbds = torch.stack([example["adjacent_margin_rgbds"] for example in examples])
        adjacent_margin_rgbds = adjacent_margin_rgbds.to(memory_format=torch.contiguous_format).float()

        opposite_rgbds = torch.stack([example["opposite_rgbds"] for example in examples])
        opposite_rgbds = opposite_rgbds.to(memory_format=torch.contiguous_format).float()

        input_ids = torch.stack([example["input_ids"] for example in examples])
        return {"gt_rgbds": gt_rgbds,
                "adjacent_margin_rgbds": adjacent_margin_rgbds,
                "opposite_rgbds": opposite_rgbds,
                "input_ids": input_ids}

    if args.cache_latents:   # the loader then only delivers indices and captions
        cache_loader = torch.utils.data.DataLoader(train_dataset, collate_fn=collate_fn, batch_size=8, num_workers=args.dataloader_num_workers)
        captions = dataset["train"][caption_column]

        class CaptionDataset(torch.utils.data.Dataset):
            def __len__(self):
                return len(captions)

            def __getitem__(self, i):
                return i, tokenize_captions({caption_column: [captions[i]]})[0]

        train_dataset = CaptionDataset()

        def collate_fn(examples):
            copies = args.aug_copies if args.rotate_aug > 0 else 1
            return {"index": torch.tensor([e[0] for e in examples]), "copy": torch.randint(0, copies, (len(examples),)), "input_ids": torch.stack([e[1] for e in examples])}

    # DataLoaders creation:
    train_dataloader = torch.utils.data.DataLoader(
        train_dataset,
        shuffle=True,
        collate_fn=collate_fn,
        batch_size=args.train_batch_size,
        num_workers=args.dataloader_num_workers,
    )

    # Scheduler and math around the number of training steps.
    overrode_max_train_steps = False
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    if args.max_train_steps is None:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
        overrode_max_train_steps = True

    lr_scheduler = get_scheduler(
        args.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
        num_training_steps=args.max_train_steps * accelerator.num_processes,
    )

    # Prepare everything with our `accelerator`.
    unet, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
        unet, optimizer, train_dataloader, lr_scheduler
    )

    if args.use_ema:
        ema_unet.to(accelerator.device)

    # For mixed precision training we cast all non-trainable weigths (vae, non-lora text_encoder and non-lora unet) to half-precision
    # as these weights are only used for inference, keeping weights in full precision is not required.
    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
        args.mixed_precision = accelerator.mixed_precision
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16
        args.mixed_precision = accelerator.mixed_precision

    # Move text_encode and vae to gpu and cast to weight_dtype
    text_encoder.to(accelerator.device, dtype=weight_dtype)
    vae.to(accelerator.device, dtype=weight_dtype)

    names = ("gt_rgbds", "adjacent_margin_rgbds", "opposite_rgbds")
    if args.cache_latents:
        # On disk, not in RAM: 10.8 GB for the CrownFusion mix got the process killed on a 31 GB machine. Finished copies are reused after a restart.
        copies = args.aug_copies if args.rotate_aug > 0 else 1
        cache_dtype = np.float16 if weight_dtype == torch.float16 else np.float32
        meta = json.dumps([str(args.train_data_dir), len(captions), copies, args.rotate_aug, str(args.pretrained_model_name_or_path), str(cache_dtype)])
        cache_path = lambda n, c: os.path.join(args.output_dir, f"latents_{n}_{c}.npy")
        os.makedirs(args.output_dir, exist_ok=True)
        with torch.no_grad():
            for copy in range(copies):
                done = os.path.join(args.output_dir, f"latents_{copy}.done")
                if os.path.exists(done) and open(done).read() == meta:
                    continue
                rotation["on"] = copy > 0
                part, i = {}, 0
                for b in tqdm(cache_loader, desc=f"Caching latents {copy}", mininterval=20):
                    k = len(b["input_ids"])
                    for n in names:
                        dist = vae.encode(b[n].to(accelerator.device, weight_dtype)).latent_dist
                        z = torch.stack([dist.mean, dist.std], 1).cpu().numpy()
                        if n not in part:
                            part[n] = np.lib.format.open_memmap(cache_path(n, copy), mode="w+", dtype=cache_dtype, shape=(len(captions), *z.shape[1:]))
                        part[n][i:i + k] = z
                    i += k
                assert i == len(captions), (i, len(captions))
                for n in names:
                    part[n].flush()
                part = None
                with open(done, "w") as f:
                    f.write(meta)
        cache = {n: [np.load(cache_path(n, c), mmap_mode="r") for c in range(copies)] for n in names}  # copy -> sample, mean/std, C, H, W
        vae.to("cpu"); torch.cuda.empty_cache()

    def latents(batch, name):
        if args.cache_latents:
            m = torch.from_numpy(np.stack([cache[name][c][i] for c, i in zip(batch["copy"].tolist(), batch["index"].tolist())])).to(accelerator.device, non_blocking=True)
            z = m[:, 0] + m[:, 1] * torch.randn_like(m[:, 0])
        else:
            z = vae.encode(batch[name].to(weight_dtype)).latent_dist.sample()
        return z * vae.config.scaling_factor

    # We need to recalculate our total training steps as the size of the training dataloader may have changed.
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    if overrode_max_train_steps:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
    # Afterwards we recalculate our number of training epochs
    args.num_train_epochs = math.ceil(args.max_train_steps / num_update_steps_per_epoch)

    # We need to initialize the trackers we use, and also store our configuration.
    # The trackers initializes automatically on the main process.
    if accelerator.is_main_process:
        tracker_config = dict(vars(args))
        tracker_config.pop("validation_dirs")
        tracker_config = {k: v for k, v in tracker_config.items() if isinstance(v, (int, float, str, bool))}
        accelerator.init_trackers(args.tracker_project_name, tracker_config)

    # Train!
    total_batch_size = args.train_batch_size * accelerator.num_processes * args.gradient_accumulation_steps

    logger.info("***** Running training *****")
    logger.info(f"  Num examples = {len(train_dataset)}")
    logger.info(f"  Num Epochs = {args.num_train_epochs}")
    logger.info(f"  Instantaneous batch size per device = {args.train_batch_size}")
    logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}")
    logger.info(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
    logger.info(f"  Total optimization steps = {args.max_train_steps}")
    global_step = 0
    first_epoch = 0

    # Potentially load in the weights and states from a previous save
    if args.resume_from_checkpoint:
        if args.resume_from_checkpoint != "latest":
            path = os.path.basename(args.resume_from_checkpoint)
        else:
            # Get the most recent checkpoint
            dirs = os.listdir(args.output_dir)
            dirs = [d for d in dirs if d.startswith("checkpoint")]
            dirs = sorted(dirs, key=lambda x: int(x.split("-")[1]))
            path = dirs[-1] if len(dirs) > 0 else None

        if path is None:
            accelerator.print(
                f"Checkpoint '{args.resume_from_checkpoint}' does not exist. Starting a new training run."
            )
            args.resume_from_checkpoint = None
            initial_global_step = 0
        else:
            accelerator.print(f"Resuming from checkpoint {path}")
            accelerator.load_state(os.path.join(args.output_dir, path))
            global_step = int(path.split("-")[1])

            initial_global_step = global_step
            first_epoch = global_step // num_update_steps_per_epoch

    else:
        initial_global_step = 0

    best_score = float("inf")
    progress_bar = tqdm(
        range(0, args.max_train_steps),
        initial=initial_global_step,
        desc="Steps",
        # Only show the progress bar once on each machine.
        disable=not accelerator.is_local_main_process,
    )

    for epoch in range(first_epoch, args.num_train_epochs):
        train_loss = 0.0
        for step, batch in enumerate(train_dataloader):
            with accelerator.accumulate(unet):
                crown_latents, adjacent_margin_latents, opposite_latents = (latents(batch, n) for n in names)

                # Sample noise that we'll add to the latents
                noise = torch.randn_like(crown_latents)
                if args.noise_offset:
                    # https://www.crosslabs.org//blog/diffusion-with-offset-noise
                    noise += args.noise_offset * torch.randn(
                        (crown_latents.shape[0], crown_latents.shape[1], 1, 1), device=crown_latents.device
                    )
                if args.input_perturbation:
                    new_noise = noise + args.input_perturbation * torch.randn_like(noise)
                bsz = crown_latents.shape[0]
                # Sample a random timestep for each image
                timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (bsz,), device=crown_latents.device)
                timesteps = timesteps.long()

                # Add noise to the latents according to the noise magnitude at each timestep
                # (this is the forward diffusion process)
                if args.input_perturbation:
                    noisy_latents = noise_scheduler.add_noise(crown_latents, new_noise, timesteps)
                else:
                    noisy_latents = noise_scheduler.add_noise(crown_latents, noise, timesteps)

                # Get the text embedding for conditioning
                encoder_hidden_states = text_encoder(batch["input_ids"])[0]

                # Get the target for loss depending on the prediction type
                if args.prediction_type is not None:
                    # set prediction_type of scheduler if defined
                    noise_scheduler.register_to_config(prediction_type=args.prediction_type)

                if noise_scheduler.config.prediction_type == "epsilon":
                    target = noise
                elif noise_scheduler.config.prediction_type == "v_prediction":
                    target = noise_scheduler.get_velocity(crown_latents, noise, timesteps)
                else:
                    raise ValueError(f"Unknown prediction type {noise_scheduler.config.prediction_type}")

                # merge crown latent and conditions
                noisy_latents = torch.concatenate([noisy_latents, adjacent_margin_latents, opposite_latents], dim=1)
                # Predict the noise residual and compute loss
                model_pred = unet(noisy_latents, timesteps, encoder_hidden_states).sample

                if args.snr_gamma is None:
                    loss = F.mse_loss(model_pred.float(), target.float(), reduction="mean")
                    if args.detail_loss > 0:
                        assert noise_scheduler.config.prediction_type == "v_prediction"
                        abar = noise_scheduler.alphas_cumprod.to(timesteps.device)[timesteps].float()[:, None, None, None]
                        # x0_pred - x0 = -sqrt(1 - abar) * (v_pred - v). Weighted by abar: noisy steps cannot know the fine shape.
                        err = -(1 - abar).sqrt() * (model_pred.float() - target.float())
                        k = err.new_tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]])[None, None].repeat(err.shape[1], 1, 1, 1)
                        loss = loss + args.detail_loss * (abar * F.conv2d(err, k, groups=err.shape[1]) ** 2).mean()
                else:
                    # Compute loss-weights as per Section 3.4 of https://arxiv.org/abs/2303.09556.
                    # Since we predict the noise instead of x_0, the original formulation is slightly changed.
                    # This is discussed in Section 4.2 of the same paper.
                    snr = compute_snr(noise_scheduler, timesteps)
                    if noise_scheduler.config.prediction_type == "v_prediction":
                        # Velocity objective requires that we add one to SNR values before we divide by them.
                        snr = snr + 1
                    mse_loss_weights = (
                        torch.stack([snr, args.snr_gamma * torch.ones_like(timesteps)], dim=1).min(dim=1)[0] / snr
                    )

                    loss = F.mse_loss(model_pred.float(), target.float(), reduction="none")
                    loss = loss.mean(dim=list(range(1, len(loss.shape)))) * mse_loss_weights
                    loss = loss.mean()

                # Gather the losses across all processes for logging (if we use distributed training).
                avg_loss = accelerator.gather(loss.repeat(args.train_batch_size)).mean()
                train_loss += avg_loss.item() / args.gradient_accumulation_steps

                # Backpropagate
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(unet.parameters(), args.max_grad_norm)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            # Checks if the accelerator has performed an optimization step behind the scenes
            if accelerator.sync_gradients:
                if args.use_ema:
                    ema_unet.step(unet.parameters())
                progress_bar.update(1)
                global_step += 1
                accelerator.log({"train_loss": train_loss}, step=global_step)
                train_loss = 0.0

                if global_step % args.checkpointing_steps == 0:
                    if accelerator.is_main_process:
                        # _before_ saving state, check if this save would set us over the `checkpoints_total_limit`
                        if args.checkpoints_total_limit is not None:
                            checkpoints = os.listdir(args.output_dir)
                            checkpoints = [d for d in checkpoints if d.startswith("checkpoint")]
                            checkpoints = sorted(checkpoints, key=lambda x: int(x.split("-")[1]))

                            # before we save the new checkpoint, we need to have at _most_ `checkpoints_total_limit - 1` checkpoints
                            if len(checkpoints) >= args.checkpoints_total_limit:
                                num_to_remove = len(checkpoints) - args.checkpoints_total_limit + 1
                                removing_checkpoints = checkpoints[0:num_to_remove]

                                logger.info(
                                    f"{len(checkpoints)} checkpoints already exist, removing {len(removing_checkpoints)} checkpoints"
                                )
                                logger.info(f"removing checkpoints: {', '.join(removing_checkpoints)}")

                                for removing_checkpoint in removing_checkpoints:
                                    removing_checkpoint = os.path.join(args.output_dir, removing_checkpoint)
                                    shutil.rmtree(removing_checkpoint)

                        save_path = os.path.join(args.output_dir, f"checkpoint-{global_step}")
                        accelerator.save_state(save_path)
                        logger.info(f"Saved state to {save_path}")

            logs = {"step_loss": loss.detach().item(), "lr": lr_scheduler.get_last_lr()[0]}
            progress_bar.set_postfix(**logs)

            if global_step >= args.max_train_steps:
                break

        if accelerator.is_main_process:
            if args.validation_jsonl is not None and ((epoch + 1) % args.validation_epochs == 0 or epoch == 0):
            # if True:
                if args.use_ema:
                    # Store the UNet parameters temporarily and load the EMA parameters to perform inference.
                    ema_unet.store(unet.parameters())
                    ema_unet.copy_to(unet.parameters())
                torch.cuda.empty_cache()
                vae.to(accelerator.device)
                metrics = log_validation(
                    vae,
                    text_encoder,
                    tokenizer,
                    unet,
                    args,
                    accelerator,
                    weight_dtype,
                    global_step,
                    noise_scheduler,
                )
                if args.cache_latents:
                    vae.to("cpu"); torch.cuda.empty_cache()
                if args.use_ema:
                    # Switch back to the original UNet parameters.
                    ema_unet.restore(unet.parameters())
                accelerator.print(f"epoch {epoch} step {global_step} " + " ".join(f"{k}={v:.4f}" for k, v in metrics.items()))
                accelerator.log({f"val/{k}": v for k, v in metrics.items()}, step=global_step)
                # Selection score: surface error, penalised when the outline is wrong.
                score = metrics["surface_mm"] / max(metrics["iou"], 1e-3)
                if score < best_score:
                    best_score = score
                    best_dir = os.path.join(args.output_dir, "best")
                    if args.use_ema:
                        ema_unet.save_pretrained(os.path.join(best_dir, "unet_ema"))
                    else:
                        accelerator.unwrap_model(unet).save_pretrained(os.path.join(best_dir, "unet"))
                    with open(os.path.join(best_dir, "metrics.json"), "w") as f:
                        json.dump(dict(metrics, step=global_step, epoch=epoch), f)
    # Create the pipeline using the trained modules and save it.
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        unet = accelerator.unwrap_model(unet)
        if args.use_ema:
            ema_unet.save_pretrained(os.path.join(args.output_dir, "last", "unet_ema"))
            ema_unet.copy_to(unet.parameters())

        pipeline = ConLDM3DPipeline.from_pretrained(
            args.pretrained_model_name_or_path,
            text_encoder=text_encoder,
            vae=vae,
            unet=unet,
            safety_checker=None,
            revision=args.revision,
        )
        if args.zero_snr:
            pipeline.scheduler = sampling_scheduler(noise_scheduler)
        pipeline.save_pretrained(args.output_dir)

        # Run a final round of inference.
        # images = []
        # if args.validation_prompts is not None:
        #     logger.info("Running inference for collecting generated images...")
        #     pipeline = pipeline.to(accelerator.device)
        #     pipeline.torch_dtype = weight_dtype
        #     pipeline.set_progress_bar_config(disable=True)
        #
        #     if args.enable_xformers_memory_efficient_attention:
        #         pipeline.enable_xformers_memory_efficient_attention()
        #
        #     if args.seed is None:
        #         generator = None
        #     else:
        #         generator = torch.Generator(device=accelerator.device).manual_seed(args.seed)
        #
        #     for i in range(len(args.validation_prompts)):
        #         with torch.autocast("cuda"):
        #             image = pipeline(args.validation_prompts[i], num_inference_steps=20, generator=generator).images[0]
        #         images.append(image)


    accelerator.end_training()


if __name__ == "__main__":
    main()
