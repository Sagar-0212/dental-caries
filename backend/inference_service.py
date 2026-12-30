"""
Real PyTorch MLUA Inference Service for Panoramic Dental Radiographs.
Loads EXP-MLUA-003_E75_BEST.pth (ResNet-34 + FPN) and executes 21-patch
sliding-window segmentation (384x384, stride 192) on 768x1536 panoramic images.
"""

import base64
import io
import logging
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from scipy import ndimage

from src.mlua.evaluation.final_100_evaluation import (
    extract_panoramic_patches,
    reconstruct_panoramic,
)
from src.mlua.models.fpn import Net

logger = logging.getLogger("dental_ai.inference")

REPO_ROOT = Path(__file__).resolve().parent.parent
LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/v1"

CHECKPOINT_CANDIDATES = [
    REPO_ROOT / "checkpoints" / "EXP-MLUA-003_E75_BEST.pth",
    REPO_ROOT / "outputs" / "experiments" / "EXP-MLUA-003_FINAL" / "checkpoints" / "EXP-MLUA-003_E75_BEST.pth",
    REPO_ROOT / "FINAL_REVIEW_PACKAGE" / "09_TECHNICAL_EVIDENCE" / "checkpoint" / "EXP-MLUA-003_E75_BEST.pth",
]

SAMPLE_OPG_PATH = REPO_ROOT / "frontend" / "public" / "samples" / "opg_sample.png"


def _is_lfs_pointer(filepath: Path) -> bool:
    try:
        if filepath.stat().st_size > 1024:
            return False
        with open(filepath, "rb") as f:
            return f.read(len(LFS_POINTER_PREFIX)) == LFS_POINTER_PREFIX
    except OSError:
        return False


def find_checkpoint_path() -> Optional[Path]:
    """Return the first valid (non-LFS-pointer) E75 checkpoint path on disk."""
    for path in CHECKPOINT_CANDIDATES:
        if path.exists() and path.stat().st_size > 0 and not _is_lfs_pointer(path):
            return path
    return None


def _pil_to_data_url(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _infer_anatomical_region(cx_norm: float, cy_norm: float) -> Tuple[str, str]:
    """Map normalized panoramic coordinates (0..1, 0..1) to quadrant & FDI tooth hint."""
    is_upper = cy_norm < 0.50
    is_right_patient = cx_norm < 0.50  # Radiological convention: left of image = patient's right

    if is_upper and is_right_patient:
        quadrant = "Upper Right"
        if cx_norm < 0.25:
            tooth = "17/18"
        elif cx_norm < 0.36:
            tooth = "15/16"
        else:
            tooth = "11-14"
    elif is_upper and not is_right_patient:
        quadrant = "Upper Left"
        if cx_norm > 0.75:
            tooth = "27/28"
        elif cx_norm > 0.64:
            tooth = "25/26"
        else:
            tooth = "21-24"
    elif not is_upper and is_right_patient:
        quadrant = "Lower Right"
        if cx_norm < 0.25:
            tooth = "47/48"
        elif cx_norm < 0.36:
            tooth = "45/46"
        else:
            tooth = "41-44"
    else:
        quadrant = "Lower Left"
        if cx_norm > 0.75:
            tooth = "37/38"
        elif cx_norm > 0.64:
            tooth = "35/36"
        else:
            tooth = "31-34"

    return quadrant, tooth


def _classify_lesion_stage(pixel_area: int) -> Tuple[str, str]:
    """Heuristic application-defined lesion staging from segmented pixel area."""
    if pixel_area >= 600:
        return "Stage 3", "Deep Dentin / Pulp (D3)"
    if pixel_area >= 250:
        return "Stage 2", "Dentin (D1/D2)"
    return "Stage 1", "Enamel (E1/E2)"


class MLUAInferenceService:
    """Thread-safe lazy singleton wrapper for EXP-MLUA-003_E75_BEST.pth inference."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._model: Optional[Net] = None
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._checkpoint_path: Optional[Path] = None

    @property
    def device_label(self) -> str:
        return "CUDA GPU" if self._device.type == "cuda" else "CPU"

    def is_checkpoint_available(self) -> bool:
        return find_checkpoint_path() is not None

    def _ensure_model(self) -> Net:
        with self._lock:
            if self._model is not None:
                return self._model

            ckpt_path = find_checkpoint_path()
            if ckpt_path is None:
                raise FileNotFoundError(
                    "EXP-MLUA-003_E75_BEST.pth weights not found (or only Git LFS pointer stub exists). "
                    "Run `git lfs pull` or download the checkpoint from GitHub Releases into checkpoints/."
                )

            logger.info("Loading MLUA checkpoint from %s on %s", ckpt_path, self._device)
            ckpt = torch.load(ckpt_path, map_location=self._device, weights_only=False)
            state_dict = (
                ckpt.get("model_stu_state_dict")
                or ckpt.get("model_state_dict")
                or ckpt.get("model_tea_state_dict")
            )
            if state_dict is None:
                raise ValueError(f"Unsupported checkpoint format in {ckpt_path}")

            model = Net(in_c=1, out_c=1, encoder_name="resnet34", encoder_weights=None)
            model.load_state_dict(state_dict)
            model.to(self._device)
            model.eval()

            self._model = model
            self._checkpoint_path = ckpt_path
            return self._model

    def analyze(self, image_bytes: bytes, filename: str, threshold: float = 0.50) -> Dict[str, Any]:
        """Run full 21-patch MLUA segmentation on uploaded radiograph bytes."""
        start_t = time.perf_counter()
        threshold = max(0.05, min(0.95, float(threshold)))

        # Handle the frontend's built-in "Load Sample" dummy blob cleanly
        if image_bytes == b"sample-opg" and SAMPLE_OPG_PATH.exists():
            image_bytes = SAMPLE_OPG_PATH.read_bytes()

        model = self._ensure_model()

        with Image.open(io.BytesIO(image_bytes)) as raw_img:
            orig_rgb = raw_img.convert("RGB")
            gray_img = raw_img.convert("L")

        # Display dimensions (capped at 1200px max side for responsive UI payloads)
        disp_w, disp_h = orig_rgb.size
        max_dim = 1200
        if disp_w > max_dim or disp_h > max_dim:
            if disp_w >= disp_h:
                disp_h = max(1, round((disp_h * max_dim) / disp_w))
                disp_w = max_dim
            else:
                disp_w = max(1, round((disp_w * max_dim) / disp_h))
                disp_h = max_dim
            disp_rgb = orig_rgb.resize((disp_w, disp_h), Image.BILINEAR)
        else:
            disp_rgb = orig_rgb

        # Model expects 768x1536 panoramic input split into 21 overlapping 384x384 patches
        model_gray = gray_img.resize((1536, 768), Image.BILINEAR)
        img_np = np.asarray(model_gray, dtype=np.float32) / 255.0
        patches, coords = extract_panoramic_patches(img_np, patch_size=384, stride=192)

        batch_np = np.stack([p[np.newaxis, :, :] for p in patches], axis=0)
        batch_tensor = torch.from_numpy(batch_np).to(self._device)

        with torch.inference_mode():
            pred_fused, _ = model(batch_tensor)
            pred_probs = torch.sigmoid(pred_fused).squeeze(1).cpu().numpy()

        recon_prob = reconstruct_panoramic(
            list(pred_probs), coords, full_shape=(768, 1536), patch_size=384
        )

        # Resize probability map to display dimensions for pixel-accurate mask & overlay
        prob_img = Image.fromarray((np.clip(recon_prob, 0.0, 1.0) * 255.0).astype(np.uint8))
        disp_prob = np.asarray(prob_img.resize((disp_w, disp_h), Image.BILINEAR), dtype=np.float32) / 255.0
        binary_mask = disp_prob >= threshold

        # Render binary mask PNG (white foreground on black background)
        mask_uint8 = (binary_mask.astype(np.uint8)) * 255
        binary_mask_img = Image.fromarray(mask_uint8)

        # Render cyan overlay PNG on top of original radiograph
        base_rgba = disp_rgb.convert("RGBA")
        overlay_rgba = np.zeros((disp_h, disp_w, 4), dtype=np.uint8)
        overlay_rgba[binary_mask] = [34, 211, 238, 145]
        # Subtle halo around lesion boundary
        dilated = ndimage.binary_dilation(binary_mask, iterations=2)
        halo = dilated & (~binary_mask)
        overlay_rgba[halo] = [34, 211, 238, 55]
        composite = Image.alpha_composite(base_rgba, Image.fromarray(overlay_rgba)).convert("RGB")

        # Extract connected lesion components
        labeled, num_features = ndimage.label(binary_mask, structure=np.ones((3, 3), dtype=int))
        findings: List[Dict[str, Any]] = []
        total_area_px = int(binary_mask.sum())
        total_image_px = disp_w * disp_h

        components: List[Tuple[int, float, Tuple[slice, slice]]] = []
        slices = ndimage.find_objects(labeled)
        for comp_idx, slc in enumerate(slices, start=1):
            if slc is None:
                continue
            comp_mask = labeled[slc] == comp_idx
            area_px = int(comp_mask.sum())
            if area_px < 12:
                continue
            mean_prob = float(disp_prob[slc][comp_mask].mean())
            components.append((area_px, mean_prob, slc))

        # Sort largest/most prominent components first
        components.sort(key=lambda item: item[0], reverse=True)

        for idx, (area_px, mean_prob, (y_slc, x_slc)) in enumerate(components[:15]):
            y0, y1 = y_slc.start, y_slc.stop
            x0, x1 = x_slc.start, x_slc.stop
            cx_norm = ((x0 + x1) / 2.0) / disp_w
            cy_norm = ((y0 + y1) / 2.0) / disp_h

            quadrant, tooth_fdi = _infer_anatomical_region(cx_norm, cy_norm)
            lesion_stage, depth_label = _classify_lesion_stage(area_px)
            area_pct = round(max(0.01, (area_px / total_image_px) * 100.0), 2)

            # Frontend AnalysisResultPage expects bbox normalized to 600x300 viewBox
            bbox = [
                round((x0 / disp_w) * 600),
                round((y0 / disp_h) * 300),
                max(1, round(((x1 - x0) / disp_w) * 600)),
                max(1, round(((y1 - y0) / disp_h) * 300)),
            ]

            region_id = f"L{idx + 1}"
            findings.append({
                "id": region_id,
                "lesionNumber": region_id,
                "toothNumberFDI": tooth_fdi,
                "location": quadrant,
                "depth": depth_label,
                "confidence": round(mean_prob, 2),
                "pixelArea": area_px,
                "areaPercent": area_pct,
                "stage": lesion_stage,
                "bbox": bbox,
                "clinicalRecommendation": "Targeted clinical dental examination and visual-tactile assessment.",
            })

        affected_area_percent = round((total_area_px / total_image_px) * 100.0, 2) if total_area_px > 0 else 0.0
        has_lesions = len(findings) > 0

        if not has_lesions and total_area_px == 0:
            stage_info = {
                "level": "Stage 0",
                "title": "No Significant Caries Region Detected",
                "description": "No radiographic evidence of demineralization or suspicious radiolucency above threshold.",
                "color": "emerald",
            }
            overall_finding = "NO CARIES DETECTED"
            clinical_rec = (
                "No suspicious caries lesions detected by MLUA at the selected threshold. "
                "Routine preventive dental care and periodic follow-up recommended."
            )
        elif any(f["stage"] == "Stage 3" for f in findings) or affected_area_percent >= 1.80:
            stage_info = {
                "level": "Level 3",
                "title": "Extensive Dentinal Caries",
                "description": "Deep radiolucency extending into inner dentin / pulp margin",
                "color": "red",
            }
            overall_finding = "SUSPECTED EXTENSIVE CARIES"
            clinical_rec = (
                f"Extensive deep demineralization detected ({affected_area_percent}% area across "
                f"{len(findings)} lesion site(s)). Prompt clinical restorative evaluation and vitality testing recommended."
            )
        elif any(f["stage"] == "Stage 2" for f in findings) or affected_area_percent >= 0.80:
            stage_info = {
                "level": "Level 2",
                "title": "Moderate Caries",
                "description": "Demineralization penetrating the enamel-dentin junction (EDJ)",
                "color": "orange",
            }
            overall_finding = "SUSPECTED MODERATE CARIES"
            clinical_rec = (
                f"Moderate dentinal radiolucency detected ({affected_area_percent}% area across "
                f"{len(findings)} lesion site(s)). Clinical restorative correlation recommended."
            )
        else:
            stage_info = {
                "level": "Level 1",
                "title": "Suspected Early Caries",
                "description": "Demineralization limited to enamel or outer dentin border",
                "color": "yellow",
            }
            overall_finding = "SUSPECTED EARLY CARIES"
            clinical_rec = (
                f"Early localized demineralization detected ({affected_area_percent}% area across "
                f"{len(findings)} lesion site(s)). Clinical correlation is recommended."
            )

        mean_conf = (
            round(sum(f["confidence"] for f in findings) / len(findings), 2)
            if findings
            else (round(float(disp_prob[binary_mask].mean()), 2) if total_area_px > 0 else 0.0)
        )
        max_conf = (
            round(max(f["confidence"] for f in findings), 2)
            if findings
            else mean_conf
        )

        now = datetime.now(timezone.utc)
        analysis_id = f"CA-{int(now.timestamp() * 1000) % 1000000000000}"
        elapsed_ms = int((time.perf_counter() - start_t) * 1000)

        return {
            "id": analysis_id,
            "timestamp": now.strftime("%Y-%m-%d %H:%M:%S"),
            "filename": filename or "radiograph.png",
            "patientPseudoId": f"PT-{analysis_id[-4:]}-CLINICAL",
            "originalImageUrl": _pil_to_data_url(disp_rgb),
            "segmentationOverlayUrl": _pil_to_data_url(composite),
            "binaryMaskUrl": _pil_to_data_url(binary_mask_img),
            "overallFinding": overall_finding,
            "stage": stage_info,
            "summary": {
                "totalAreaPx": total_area_px,
                "affectedAreaPercent": affected_area_percent,
                "totalLesions": len(findings),
                "meanConfidence": mean_conf,
                "highestConfidence": max_conf,
                "regionsRequiringReview": len(findings),
            },
            "findings": findings,
            "evaluationMetrics": {
                "diceScore": 0.71867,
                "iou": 0.57349,
                "precision": 0.78132,
                "recall": 0.67343,
                "f1Score": 0.71867,
                "accuracy": 0.99824,
                "benchmarkReference": "ResNet-34 + FPN MLUA (EXP-MLUA-003 E75, tau=0.50)",
            },
            "clinicalRecommendation": clinical_rec,
            "inferenceTimeMs": elapsed_ms,
        }


inference_service = MLUAInferenceService()
