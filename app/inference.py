"""Thread-safe inference engine linking the frontend to models/final_fish_disease_gwo_model.pt."""

from __future__ import annotations

import base64
import io
import json
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from torchvision import transforms

from src.config import (
    DATA_SPLITS,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    METRICS,
    MODEL_REGISTRY,
    MODELS_DIR,
    PROJECT_ROOT,
)
from src.explainability import compute_transformer_gradcam_pp, overlay_heatmap
from src.models import EnsembleFishDiseaseGWOClassifier, load_final_end_to_end_model
from src.utils import get_device, load_image_rgb

DISEASE_GUIDANCE: Dict[str, Dict[str, str]] = {
    "Healthy Fish": {
        "severity": "Normal / Healthy",
        "badge": "healthy",
        "symptoms": "Clear skin and scales, intact fins, normal coloration, and absence of lesions or fuzzy growths.",
        "action": "Continue routine water-quality monitoring (DO, pH, ammonia/nitrite) and balanced nutrition.",
    },
    "Bacterial Red disease": {
        "severity": "Bacterial Infection",
        "badge": "bacterial",
        "symptoms": "Hemorrhagic red patches/ulcers along the body, fin bases, or abdomen.",
        "action": "Isolate affected stock, inspect dissolved oxygen and organic load, and consult an aquaculture veterinarian for targeted antibacterial/salt-bath protocols.",
    },
    "Bacterial diseases - Aeromoniasis": {
        "severity": "Bacterial Infection",
        "badge": "bacterial",
        "symptoms": "Reddened ulcers, fin erosion, abdominal distension, or scale loss associated with Aeromonas spp.",
        "action": "Quarantine symptomatic fish, reduce stocking/handling stress, sanitize nets, and verify water quality before veterinary treatment.",
    },
    "Bacterial gill disease": {
        "severity": "Bacterial Gill Pathology",
        "badge": "bacterial",
        "symptoms": "Swollen, pale, or discolored gill filaments with excess mucus and respiratory distress.",
        "action": "Increase aeration immediately, reduce suspended solids/ammonia, and seek veterinary confirmation for gill-safe antiseptic baths.",
    },
    "Fungal diseases Saprolegniasis": {
        "severity": "Fungal / Oomycete Infection",
        "badge": "fungal",
        "symptoms": "Cotton-wool-like white or grayish tufts on skin, fins, or prior mechanical wounds.",
        "action": "Check for low-temperature stress or handling abrasions, quarantine fish, remove organic debris, and consult a specialist for antifungal management.",
    },
    "Parasitic diseases": {
        "severity": "Parasitic Infestation",
        "badge": "parasitic",
        "symptoms": "Visible external spots, flashing/scratching behavior, excess mucus, or localized tissue irritation.",
        "action": "Perform wet-mount gill/skin microscopy to identify the parasite (e.g., Ich, Trichodina, Argulus) and apply species-appropriate quarantine treatment.",
    },
    "Viral diseases White tail disease": {
        "severity": "Viral Infection (High Biosecurity)",
        "badge": "viral",
        "symptoms": "Whitish/milky muscle opacity starting near the tail or caudal peduncle, lethargy, and fin pallor.",
        "action": "Enforce strict biosecurity quarantine immediately, prevent cross-tank water transfer, and confirm via PCR/diagnostic laboratory testing.",
    },
}


def _rgb_to_b64_png(rgb_uint8: np.ndarray) -> str:
    pil_im = Image.fromarray(rgb_uint8)
    buf = io.BytesIO()
    pil_im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def decode_image_bytes(raw_bytes: bytes) -> Image.Image:
    """Decode uploaded image bytes with EXIF correction and OpenCV fallback (e.g. WebP)."""
    try:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            im = ImageOps.exif_transpose(im)
            return im.convert("RGB")
    except Exception:
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("Unsupported or corrupted image file.")
        return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


class FishDiseaseService:
    """Singleton inference service wrapping the saved final ensemble/BGWO model."""

    def __init__(self) -> None:
        self.device = get_device()
        self.ckpt_path = MODELS_DIR / "final_fish_disease_gwo_model.pt"
        if not self.ckpt_path.exists():
            raise FileNotFoundError(f"Final model checkpoint not found: {self.ckpt_path}")

        self.model, self.payload = load_final_end_to_end_model(self.ckpt_path, self.device)
        self.meta = self.payload["metadata"]
        self.class_names: List[str] = list(self.payload["class_names"])
        self.backbone_key: str = self.payload["model_key"]
        self.eval_tf = transforms.Compose(
            [
                transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
        self._sam_model = None
        self._lock = threading.Lock()
        self._samples_cache: Optional[List[Dict]] = None

    def _get_sam_model(self):
        if self._sam_model is None:
            from ultralytics import SAM

            sam_path = MODELS_DIR / "sam2_t.pt"
            if not sam_path.exists():
                raise FileNotFoundError(f"SAM2 weights not found: {sam_path}")
            self._sam_model = SAM(str(sam_path))
        return self._sam_model

    def _segment_sam2_array(self, rgb_224: np.ndarray) -> np.ndarray:
        sam = self._get_sam_model()
        h = w = IMAGE_SIZE
        pts = [[w // 2, h // 2], [8, 8], [w - 9, 8], [8, h - 9], [w - 9, h - 9]]
        lbls = [1, 0, 0, 0, 0]
        bgr = cv2.cvtColor(rgb_224, cv2.COLOR_RGB2BGR)
        res = sam.predict(
            bgr,
            points=pts,
            labels=lbls,
            imgsz=512,
            device=0 if self.device.type == "cuda" else "cpu",
            verbose=False,
        )
        if res and res[0].masks is not None and len(res[0].masks.data) > 0:
            cand = res[0].masks.data[0].detach().cpu().numpy() > 0.5
            if 0.08 <= float(cand.mean()) <= 0.92:
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
                return cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
        # Fallback GrabCut
        mask = np.zeros((h, w), np.uint8)
        rect = (int(w * 0.08), int(h * 0.08), int(w * 0.84), int(h * 0.84))
        bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(rgb_224, mask, rect, bgd, fgd, 3, cv2.GC_INIT_WITH_RECT)
            fg = np.where((mask == 2) | (mask == 0), 0, 1).astype(np.uint8)
            if 0.08 <= float(fg.mean()) <= 0.92:
                return fg
        except Exception:
            pass
        yy, xx = np.ogrid[:h, :w]
        return (((yy - h / 2.0) / (0.42 * h)) ** 2 + ((xx - w / 2.0) / (0.45 * w)) ** 2 <= 1.0).astype(np.uint8)

    def get_health_info(self) -> Dict:
        total_params = sum(p.numel() for p in self.model.parameters())
        return {
            "status": "ready",
            "device": str(self.device),
            "gpu_name": torch.cuda.get_device_name(0) if self.device.type == "cuda" else "CPU",
            "framework": self.meta.get("framework", "Fish Disease Transformer + BGWO"),
            "num_classes": len(self.class_names),
            "class_names": self.class_names,
            "bgwo_selected_features": int(self.payload["in_features_selected"]),
            "bgwo_total_features": int(self.payload["in_features_total"]),
            "total_params_millions": round(total_params / 1e6, 2),
            "model_file": str(self.ckpt_path.name),
        }

    def get_samples(self) -> List[Dict]:
        if self._samples_cache is not None:
            return self._samples_cache
        test_csv = DATA_SPLITS / "test.csv"
        if not test_csv.exists():
            return []
        df = pd.read_csv(test_csv)
        preds_csv = PROJECT_ROOT / "results" / "predictions" / "test_predictions.csv"
        preds_df = pd.read_csv(preds_csv) if preds_csv.exists() else None
        samples = []
        for idx, cls_name in enumerate(self.class_names):
            sub = df[df["class_name"] == cls_name]
            if len(sub) == 0:
                continue
            row = sub.iloc[0]
            if preds_df is not None:
                psub = preds_df[(preds_df["class_name"] == cls_name) & (preds_df["correct"] == True)]
                if len(psub) > 0:
                    best_row = psub.sort_values("confidence", ascending=False).iloc[0]
                    matched = sub[sub["filename"] == best_row["filename"]]
                    if len(matched) > 0:
                        row = matched.iloc[0]
            samples.append(
                {
                    "sample_id": idx,
                    "class_name": cls_name,
                    "filename": row["filename"],
                    "processed_path": row["processed_path"],
                }
            )
        self._samples_cache = samples
        return samples

    def get_sample_image_bytes(self, sample_id: int) -> bytes:
        samples = self.get_samples()
        matches = [s for s in samples if s["sample_id"] == sample_id]
        if not matches:
            raise KeyError(f"Invalid sample_id: {sample_id}")
        im = load_image_rgb(PROJECT_ROOT / matches[0]["processed_path"])
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        return buf.getvalue()

    def predict(
        self,
        raw_bytes: bytes,
        filename: str = "upload.png",
        use_tta: bool = True,
        use_gradcam_pp: bool = True,
        use_sam2: bool = False,
    ) -> Dict:
        pil_orig = decode_image_bytes(raw_bytes)
        orig_w, orig_h = pil_orig.size
        pil_224 = pil_orig.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.LANCZOS)
        rgb_224 = np.asarray(pil_224, dtype=np.uint8)
        x = self.eval_tf(pil_orig).unsqueeze(0).to(self.device)

        with self._lock:
            t0 = time.perf_counter()
            with torch.no_grad():
                probs_t = self.model.predict_proba(x, tta=use_tta, multi_res=use_tta)[0].cpu().numpy()

                # Sub-model breakdown when ensemble is active
                submodels = []
                if isinstance(self.model, EnsembleFishDiseaseGWOClassifier):
                    p_gwo = self.model.gwo_model.predict_proba(x, tta=use_tta, multi_res=use_tta)[0].cpu().numpy()
                    submodels.append(
                        {
                            "name": f"{MODEL_REGISTRY[self.backbone_key]['display_name']} + BGWO-MLP",
                            "weight": round(float(self.model.weights[0].item()), 2),
                            "pred_class": self.class_names[int(p_gwo.argmax())],
                            "confidence": round(float(p_gwo.max()) * 100.0, 2),
                        }
                    )
                    for idx, ak in enumerate(self.model.aux_keys, start=1):
                        am = self.model.aux_modules[ak]
                        pa = torch.softmax(am(x).float(), dim=1)
                        if use_tta:
                            pa = 0.5 * (pa + torch.softmax(am(torch.flip(x, dims=[3])).float(), dim=1))
                        pa_np = pa[0].cpu().numpy()
                        submodels.append(
                            {
                                "name": MODEL_REGISTRY[ak]["display_name"],
                                "weight": round(float(self.model.weights[idx].item()), 2),
                                "pred_class": self.class_names[int(pa_np.argmax())],
                                "confidence": round(float(pa_np.max()) * 100.0, 2),
                            }
                        )
            infer_ms = (time.perf_counter() - t0) * 1000.0

            pred_idx = int(probs_t.argmax())
            pred_class = self.class_names[pred_idx]
            conf_pct = round(float(probs_t[pred_idx]) * 100.0, 2)

            gradcam_hm_b64 = None
            gradcam_ov_b64 = None
            if use_gradcam_pp:
                cam_pp, _, _ = compute_transformer_gradcam_pp(
                    self.model, self.backbone_key, x, target_class=pred_idx
                )
                hm_resized = cv2.resize(cam_pp.astype(np.float32), (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_CUBIC)
                hm_color = cv2.cvtColor(
                    cv2.applyColorMap(np.uint8(np.clip(hm_resized, 0, 1) * 255), cv2.COLORMAP_JET),
                    cv2.COLOR_BGR2RGB,
                )
                gradcam_hm_b64 = _rgb_to_b64_png(hm_color)
                gradcam_ov_b64 = _rgb_to_b64_png(overlay_heatmap(rgb_224, cam_pp, alpha=0.45))

            sam2_mask_b64 = None
            sam2_seg_b64 = None
            fg_ratio = None
            if use_sam2:
                fg_mask = self._segment_sam2_array(rgb_224)
                fg_ratio = round(float(fg_mask.mean()) * 100.0, 1)
                sam2_mask_b64 = _rgb_to_b64_png(np.repeat((fg_mask * 255)[:, :, None], 3, axis=2))
                bg = np.full_like(rgb_224, 24)
                seg_rgb = np.where(fg_mask[:, :, None] == 1, rgb_224, bg)
                sam2_seg_b64 = _rgb_to_b64_png(seg_rgb)

        prob_list = sorted(
            [
                {
                    "class_name": c,
                    "probability": float(probs_t[i]),
                    "percentage": round(float(probs_t[i]) * 100.0, 2),
                }
                for i, c in enumerate(self.class_names)
            ],
            key=lambda d: d["probability"],
            reverse=True,
        )

        guidance = DISEASE_GUIDANCE.get(
            pred_class,
            {"severity": "Classified", "badge": "info", "symptoms": "", "action": ""},
        )

        return {
            "filename": filename,
            "original_size": f"{orig_w}x{orig_h}",
            "predicted_class": pred_class,
            "confidence": conf_pct,
            "inference_ms": round(infer_ms, 1),
            "tta_mode": "4-View Multi-Res TTA" if use_tta else "Single-View",
            "guidance": guidance,
            "probabilities": prob_list,
            "submodels": submodels,
            "images": {
                "input_224": _rgb_to_b64_png(rgb_224),
                "gradcam_heatmap": gradcam_hm_b64,
                "gradcam_overlay": gradcam_ov_b64,
                "sam2_mask": sam2_mask_b64,
                "sam2_segmented": sam2_seg_b64,
                "fg_area_pct": fg_ratio,
            },
        }

    def get_benchmarks(self) -> Dict:
        final_metrics = json.loads((METRICS / "final_test_metrics.json").read_text(encoding="utf-8"))
        bgwo_res = json.loads((METRICS / "bgwo_results.json").read_text(encoding="utf-8"))
        summary_df = pd.read_csv(METRICS / "final_research_summary_table.csv")
        ablation_df = pd.read_csv(METRICS / "ablation_study_table.csv").fillna("—")
        robust_df = pd.read_csv(METRICS / "robustness_evaluation.csv")
        val_comp_df = pd.read_csv(METRICS / "transformer_comparison.csv")
        per_class = [
            {"class_name": c, **vals}
            for c, vals in final_metrics["metrics"]["per_class"].items()
        ]
        return {
            "final_metrics": final_metrics,
            "bgwo_results": bgwo_res,
            "per_class": per_class,
            "summary_table": summary_df.to_dict(orient="records"),
            "val_comparison": val_comp_df.to_dict(orient="records"),
            "ablation_table": ablation_df.to_dict(orient="records"),
            "robustness_table": robust_df.to_dict(orient="records"),
        }
