"""PDFNet inference / evaluation entry point.

Drives a forward pass over a directory of images (with optional TTA over
HFlip × scales) and saves the per-image sigmoid saliency map.

I/O paths and checkpoint paths are env-var-driven so the same script works
for the upstream DIS test sets and for downstream fine-tunes (full or LoRA)
on custom data. Defaults preserve the upstream behaviour.

Env vars:
    CKPT              path to a PDFNet checkpoint. Either a full state dict
                      (loaded via finetune_main.load_pretrained) or a LoRA
                      checkpoint with structure {'mode': 'lora', 'lora': ...}.
    BASE_CKPT         (LoRA only) base PDFNet checkpoint to load before
                      injecting adapters. Required when CKPT is LoRA.
    LORA_RANK         (LoRA only) rank used when fine-tuning. Default 32.
    LORA_ALPHA        (LoRA only) alpha used when fine-tuning. Default 16.
    IMAGES_DIR        directory of input images. If unset, falls back to the
                      hardcoded DIS-VD path from the upstream script.
    SAVE_DIR          output directory for predictions.
    TESTSET_NAME      sub-folder name under SAVE_DIR. Default: basename of
                      IMAGES_DIR's parent.
    INPUT_SIZE        square input resolution. Default 1024.
    MAX_IMAGES        cap dataset length (smoke runs). 0 = no cap.
    SYNTHESIZE_DEPTH  "1" to synthesise depth from RGB gray (no DAM-V2 maps
                      on disk). Default "1".
    USE_TTA           "1" to enable HFlip×scales TTA (the upstream default).
                      Default "1".
"""
import os
import sys
import datetime

import torch
import torchvision.transforms as transforms
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
from torch.utils.data import DataLoader
import argparse
import cv2
import numpy as np

sys.path.append("..")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from PDFNet.dataloaders.Mydataset import MyDataset, GOSNormalize  # noqa: E402
from models.PDFNet import build_model                       # noqa: E402
from models import lora as lora_lib                         # noqa: E402
from PDFNet.args import get_args_parser                            # noqa: E402


def load_pretrained(model, ckpt_path: str) -> None:
    """Shape-filtered strict=False load — mirrors finetune_main.load_pretrained
    without dragging in its tensorboard dep just for inference."""
    if not ckpt_path:
        return
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model_state = model.state_dict()
    filtered = {k: v for k, v in state.items()
                if k in model_state and v.shape == model_state[k].shape}
    model.load_state_dict(filtered, strict=False)
    print(f"[checkpoint] loaded {len(filtered)}/{len(model_state)} tensors from {ckpt_path}")

try:
    import ttach as tta
    _HAS_TTA = True
except ImportError:
    _HAS_TTA = False


def _env(name, default=None):
    v = os.environ.get(name)
    return default if v is None or v == "" else v


def _env_bool(name, default=True):
    v = os.environ.get(name)
    if v is None or v == "":
        return default
    return v.lower() in ("1", "true", "yes", "y", "on")


def _load_checkpoint(model, ckpt_path: str) -> None:
    """Load either a full PDFNet state dict or a LoRA-format checkpoint.

    LoRA format is `{'mode': 'lora', 'lora': <adapter state dict>}` — written
    by finetune_main.save_checkpoint when --mode lora. For LoRA we first load
    BASE_CKPT into the model, inject adapters, then load the LoRA state.
    """
    ckpt = torch.load(ckpt_path, map_location="cpu")
    is_lora = isinstance(ckpt, dict) and ckpt.get("mode") == "lora" and "lora" in ckpt
    if is_lora:
        base_path = _env("BASE_CKPT")
        if not base_path:
            raise RuntimeError(
                f"{ckpt_path} is a LoRA checkpoint; set BASE_CKPT to the path "
                f"of the underlying PDFNet weights (e.g. checkpoints/PDFNet_Best.pth)."
            )
        load_pretrained(model, base_path)
        rank = int(_env("LORA_RANK", "32"))
        alpha = float(_env("LORA_ALPHA", "16.0"))
        wrapped = lora_lib.inject_lora(
            model,
            targets=list(lora_lib.DEFAULT_DECODER_TARGETS),
            rank=rank,
            alpha=alpha,
        )
        print(f"[lora] wrapped {len(wrapped)} modules (rank={rank}, alpha={alpha})")
        lora_lib.load_lora_state_dict(model, ckpt["lora"], strict=True)
        print(f"[lora] loaded {len(ckpt['lora'])} adapter tensors from {ckpt_path}")
    else:
        load_pretrained(model, ckpt_path)


os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TEST_MODE = False

# Build args via the standalone parser (Train_VIDIF doesn't exist in this fork;
# args.py is the canonical, side-effect-free parser).
parser = argparse.ArgumentParser("PDFNet evaluation script", parents=[get_args_parser()])
args, _ = parser.parse_known_args([])
args.device = device
args.DEBUG = TEST_MODE
input_size = int(_env("INPUT_SIZE", "1024"))
args.input_size = input_size

model, model_name = build_model(args)
ckpt_path = _env("CKPT", r"/home/PDFNet/PDFNet/checkpoints/PDFNet_Best.pth")
_load_checkpoint(model, ckpt_path)
model = model.to(device)

# --- test sets ---------------------------------------------------------------
# Env-driven IMAGES_DIR overrides the upstream hardcoded list. If unset, fall
# back to the original DIS-VD path so the script still works for the authors.
images_dir = _env("IMAGES_DIR")
if images_dir:
    testset_name = _env("TESTSET_NAME") or os.path.basename(os.path.dirname(images_dir.rstrip("/")))
    test_dir = {testset_name: images_dir}
else:
    test_dir = {
        # "HRSOD":r"/home/DATA/HRSOD_test/images",
        # "UHRSOD":r"/home/DATA/UHRSD_TE_2K/images"
        # "DIV2K":r"/home/DATA/DIV2K/images",
        # "Flickr2K":r"/home/DATA/Flickr2K/images",
        # "COIFT":r'/home/DATA/COIFT/images',
        "DIS-VD": r'/home/DATA/DIS-DATA/DIS-VD/images',
        # "DIS-TE1":r'/home/DATA/DIS-DATA/DIS-TE1/images',
        # "DIS-TE2":r'/home/DATA/DIS-DATA/DIS-TE2/images',
        # "DIS-TE3":r'/home/DATA/DIS-DATA/DIS-TE3/images',
        # "DIS-TE4":r'/home/DATA/DIS-DATA/DIS-TE4/images'
    }

test_time = str(datetime.datetime.today()).replace(' ', '_').replace(':', '_')[:-7]
save_dir = _env("SAVE_DIR")
file_name = f"HRSOD_{model_name}{test_time}"
if not save_dir:
    save_dir = f'/home/your_results/{file_name}'
if not TEST_MODE:
    os.makedirs(save_dir, exist_ok=True)

to_pil = transforms.ToPILImage()

use_tta = _env_bool("USE_TTA", default=True)
if use_tta and _HAS_TTA:
    tta_transforms = tta.Compose([
        tta.HorizontalFlip(),
        tta.Scale(scales=[0.75, 1, 1.25], interpolation='bilinear', align_corners=False),
    ])
else:
    tta_transforms = None
    if use_tta and not _HAS_TTA:
        print("[warn] ttach not installed; running without TTA")

if device.type == "cuda":
    starter = torch.cuda.Event(enable_timing=True)
    ender = torch.cuda.Event(enable_timing=True)
else:
    starter = ender = None

synthesize_depth = _env_bool("SYNTHESIZE_DEPTH", default=True)
max_images = int(_env("MAX_IMAGES", "0"))

for keys in test_dir:
    if not TEST_MODE:
        os.makedirs(f'{save_dir}/{keys}', exist_ok=True)
    test_datatset = MyDataset(
        root=test_dir[keys],
        transform=[
            GOSNormalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ],
        chached=False,
        size=[input_size, input_size],
        use_gt=False,
        labels_from_filename=False,
        synthesize_missing_depth=synthesize_depth,
    )
    if max_images and max_images < len(test_datatset):
        test_datatset.imlists = test_datatset.imlists[:max_images]
        if getattr(test_datatset, 'pairs', None):
            test_datatset.pairs = test_datatset.pairs[:max_images]

    BATCH_SIZE = 1
    test_loader = DataLoader(
        dataset=test_datatset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=8,
        persistent_workers=True,
    )

    model.eval()
    with torch.no_grad():
        iter_pbar = tqdm(total=len(test_loader))
        all_time = torch.zeros(len(test_loader))
        for i, data in enumerate(test_loader):
            image_name, image_size, inputs, gt = (
                data['image_name'], data['image_size'], data['image'], data['gt'])
            inputs, gt = inputs.to(device), gt.to(device)
            depth = data['depth'].to(device)
            mask = []
            transformers = tta_transforms if tta_transforms is not None else [None]
            for transformer in transformers:
                if transformer is None:
                    rgb_trans, depth_trans = inputs, depth
                else:
                    rgb_trans = transformer.augment_image(inputs)
                    depth_trans = transformer.augment_image(depth)
                if starter is not None:
                    starter.record()
                pred_grad_sigmoid, pred_grad = model.inference(rgb_trans, depth_trans)
                if ender is not None:
                    ender.record()
                    torch.cuda.synchronize()
                    all_time[i] = starter.elapsed_time(ender)
                if transformer is None:
                    deaug_mask = pred_grad
                else:
                    deaug_mask = transformer.deaugment_mask(pred_grad)
                mask.append(deaug_mask)
            prediction = torch.mean(torch.stack(mask, dim=0), dim=0)
            prediction = prediction.sigmoid()

            for k in range(inputs.shape[0]):
                save_name = image_name[k].split('/')[-1].split('.pt')[0]
                save_name = save_name.rsplit('.', 1)[0] + '.png'
                w_, h_ = image_size
                pred_img = to_pil(prediction.squeeze(0).cpu())
                pred_img = pred_img.resize((int(h_), int(w_)), Image.BILINEAR)
                if not TEST_MODE:
                    pred_img.save(f'{save_dir}/{keys}/{save_name}')
                if TEST_MODE:
                    break
                iter_pbar.update()
            if TEST_MODE:
                break
        if TEST_MODE:
            break
        iter_pbar.close()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            mean_time = all_time.mean()
            print(f"inference time:{mean_time}ms/iter, FPS:{1000/mean_time}")

print(f"PDFNet inference done; predictions in {save_dir}")
