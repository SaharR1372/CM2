"""Decoding a mode into an image with a frozen unCLIP decoder.

The generator is never fine-tuned.  It is handed a CLIP image embedding and the mode's
caption, and it returns one image.  This is the only step that costs GPU-hours at
distillation time -- roughly five seconds per pair at 100 inference steps.
"""
import json
import os

import torch
from PIL import Image
from diffusers import StableUnCLIPImg2ImgPipeline

DECODER_ID = "sd2-community/stable-diffusion-2-1-unclip-small"


def save_caption_manifest(sentence_list, img_path):
    """Persist the exact text prompts paired with the numbered synthetic PNGs."""
    records = [
        {"image": f"{idx}.png", "caption": caption, "slot": idx}
        for idx, caption in enumerate(sentence_list)
    ]
    with open(os.path.join(img_path, "captions.json"), "w") as handle:
        json.dump(records, handle, indent=2)
        handle.write("\n")


def generate_syn_img(img_emdeds, sentence_list, img_path, args):
    """Decode each mode into one PNG, written as ``{img_path}/{idx}.png``.

    In ``per_index`` mode each pair gets its own ``torch.Generator`` seeded
    ``decode_seed + idx``. Without this, two distillations with the same config can differ
    whenever upstream code consumes a different number of RNG draws. Seeding per index
    also lets one slot be re-decoded independently. ``global_stream`` passes
    no generator and uses a single global CUDA RNG stream, as the PDS code does.
    """
    if sentence_list is not None:
        assert len(img_emdeds) == len(sentence_list), \
            "Image and text embeddings must have the same length"

    decoder_pipe = StableUnCLIPImg2ImgPipeline.from_pretrained(
        DECODER_ID, torch_dtype=torch.float16).to(args.device)

    if sentence_list is None:
        sentence_list = [""] * len(img_emdeds)      # empty prompt if none provided

    base_seed = int(getattr(args, 'decode_seed', 7))
    seed_mode = getattr(args, 'decode_seed_mode', 'per_index')
    os.makedirs(f'{img_path}', exist_ok=True)
    # Save the prompts next to the images, so the directory records the conditions each
    # image was generated under. Output-only; does not affect decoding or evaluation.
    save_caption_manifest(sentence_list, img_path)
    for idx, (img_emded, txt_promt) in enumerate(zip(img_emdeds, sentence_list)):
        save_path = f'{img_path}/{idx}.png'
        img_emded = torch.tensor(img_emded, dtype=torch.float16).to(args.device)
        generator = None
        if seed_mode == 'per_index':
            generator = torch.Generator(device=args.device).manual_seed(base_seed + idx)

        negative_prompt = "text, watermark"
        decode_kwargs = dict(
            prompt=txt_promt,
            negative_prompt=negative_prompt,
            image_embeds=img_emded.unsqueeze(0),
            num_inference_steps=args.infer_num_steps,
            guidance_scale=args.guidance_scale,
            noise_level=args.noise_level,
        )
        if generator is not None:
            decode_kwargs['generator'] = generator
        decoder_output = decoder_pipe(**decode_kwargs)

        img_generated = decoder_output.images[0]
        img_resized = img_generated.resize((args.image_size, args.image_size),
                                           resample=Image.LANCZOS)
        img_resized.save(save_path)
