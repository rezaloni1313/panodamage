"""Vision-language model (VLM) verifier: a drop-in replacement for the HGB verifier.

Each YOLO box is cut from its view with some road around it and shown to a local
VLM (default Qwen2.5-VL-3B-Instruct) with one multiple-choice question:

    A crack / B pothole / C manhole or other utility cover / D no damage

The answer is not parsed from generated text: the probabilities are the softmax of the
model's next-token logits over the four letters, so the result is deterministic and gives
a score, like the HGB verifier. Output is the same (N, 1 + n_classes) array that
``Verifier.predict_proba`` returns (column 0 = background), so the pipeline fuses and
rejects exactly as before:  fused = (1 - weight) * detector + weight * p(class).

Every crack class (longitudinal, transverse, alligator) gets the "crack" probability:
the type of crack comes from the detector, the VLM only says whether it is a crack.
"""
from __future__ import annotations

import logging
from typing import List, Optional, Sequence

import cv2
import numpy as np

log = logging.getLogger(__name__)

LETTERS = ["A", "B", "C", "D"]
PROMPT = (
    "This is a close-up of a road surface, cut from a street-level 360-degree camera image. "
    "What is in the centre of the picture?\n"
    "A) a crack in the asphalt (a single crack line, branching cracks or a network of cracks)\n"
    "B) a pothole (a hole or missing piece of pavement)\n"
    "C) a manhole cover, drain grate or other utility cover\n"
    "D) no damage (shadow, paint marking, tram rail, pavement joint, stain, patch, kerb, vehicle or other object)\n"
    "Answer with a single letter."
)


def crop_box(image: np.ndarray, box: Sequence[float], context: float = 0.3, min_side: int = 48,
             out_side: int = 448) -> np.ndarray:
    """RGB crop of ``box`` (x1, y1, x2, y2) padded by ``context`` of its size, longer side = ``out_side``."""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box]
    bw, bh = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    px, py = max(bw * context, (min_side - bw) / 2, 0), max(bh * context, (min_side - bh) / 2, 0)
    a, b = int(max(0, np.floor(x1 - px))), int(max(0, np.floor(y1 - py)))
    c, d = int(min(w, np.ceil(x2 + px))), int(min(h, np.ceil(y2 + py)))
    crop = image[b:max(d, b + 1), a:max(c, a + 1)]
    s = out_side / max(crop.shape[:2])
    crop = cv2.resize(crop, (max(1, round(crop.shape[1] * s)), max(1, round(crop.shape[0] * s))),
                      interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)


def class_columns(class_names: Sequence[str], class_types: Sequence[str]) -> List[int]:
    """For each detector class, the letter index (0 crack, 1 pothole, 2 manhole) that scores it."""
    idx = {"crack": 0, "pothole": 1, "manhole": 2}
    out = []
    for n, t in zip(class_names, class_types):
        if t not in idx:
            raise ValueError(f"VLM verifier has no question for class {n} (type {t})")
        out.append(idx[t])
    return out


def letters_to_proba(letter_p: np.ndarray, columns: Sequence[int]) -> np.ndarray:
    """(N, 4) letter probabilities -> (N, 1 + n_classes), column 0 = background (letter D)."""
    letter_p = np.asarray(letter_p, float).reshape(-1, 4)
    full = np.zeros((len(letter_p), len(columns) + 1))
    full[:, 0] = letter_p[:, 3]
    for k, c in enumerate(columns):
        full[:, k + 1] = letter_p[:, c]
    return full


class VlmVerifier:
    def __init__(self, class_names: Sequence[str], class_types: Sequence[str],
                 model: str = "Qwen/Qwen2.5-VL-3B-Instruct", device: str = "cuda", batch: int = 8,
                 context: float = 0.3, crop_side: int = 448):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.class_names = list(class_names)
        self.columns = class_columns(class_names, class_types)
        self.batch, self.context, self.crop_side = batch, context, crop_side
        self.torch = torch
        dtype = torch.float16 if device.startswith("cuda") else torch.float32
        self.processor = AutoProcessor.from_pretrained(model)
        self.processor.tokenizer.padding_side = "left"   # the next token sits at the end of every row
        self.model = AutoModelForImageTextToText.from_pretrained(model, dtype=dtype).to(device).eval()
        self.device = device
        tok = self.processor.tokenizer
        self.letter_ids = [tok.encode(L, add_special_tokens=False)[0] for L in LETTERS]
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
        self.text = self.processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        log.info("VLM verifier %s on %s", model, device)

    def letter_proba(self, crops: Sequence[np.ndarray]) -> np.ndarray:
        """(N, 4) probabilities of the answers A-D for RGB crops."""
        out = []
        for i in range(0, len(crops), self.batch):
            chunk = list(crops[i:i + self.batch])
            inputs = self.processor(text=[self.text] * len(chunk), images=chunk, return_tensors="pt",
                                    padding=True).to(self.device)
            with self.torch.inference_mode():
                logits = self.model(**inputs).logits[:, -1, :]
            sel = logits[:, self.letter_ids].float()
            out.append(self.torch.softmax(sel, -1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 4))

    def predict_proba(self, image: np.ndarray, boxes: Sequence[Sequence[float]]) -> np.ndarray:
        """(N, 1 + n_classes) probabilities, column 0 = background, like ``Verifier.predict_proba``."""
        if len(boxes) == 0:
            return np.zeros((0, len(self.class_names) + 1))
        crops = [crop_box(image, b, self.context, out_side=self.crop_side) for b in boxes]
        return letters_to_proba(self.letter_proba(crops), self.columns)
