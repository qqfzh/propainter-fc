import gc
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

warnings.filterwarnings("ignore")

import cv2
import numpy as np
import scipy.ndimage
import torch
from fastapi import FastAPI, File, Form, Header, HTTPException, Response, UploadFile

PP_DIR = Path("/app/ProPainter")
PP_WEIGHTS = PP_DIR / "weights"
if str(PP_DIR) not in sys.path:
    sys.path.insert(0, str(PP_DIR))

WORKER_TOKEN = os.environ.get("WORKER_TOKEN", "").strip()
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
GPU_NAME = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
VRAM_GB = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 1) if torch.cuda.is_available() else 0.0

GPU_LOCK = threading.Lock()
_LOADED = False
PP_RAFT = None
PP_FLOW = None
PP_MODEL = None


def ensure_models_loaded() -> None:
    global _LOADED, PP_RAFT, PP_FLOW, PP_MODEL
    if _LOADED:
        return
    with GPU_LOCK:
        if _LOADED:
            return
        orig_load = torch.load

        def _compat_load(*args: Any, **kwargs: Any) -> Any:
            kwargs.setdefault("weights_only", False)
            return orig_load(*args, **kwargs)

        torch.load = _compat_load
        try:
            from model.modules.flow_comp_raft import RAFT_bi
            from model.propainter import InpaintGenerator
            from model.recurrent_flow_completion import RecurrentFlowCompleteNet

            PP_RAFT = RAFT_bi(str(PP_WEIGHTS / "raft-things.pth"), DEVICE)
            flow_net = RecurrentFlowCompleteNet(str(PP_WEIGHTS / "recurrent_flow_completion.pth"))
            for p in flow_net.parameters():
                p.requires_grad = False
            flow_net.to(DEVICE).eval()
            PP_FLOW = flow_net

            inp_net = InpaintGenerator(model_path=str(PP_WEIGHTS / "ProPainter.pth")).to(DEVICE).eval()
            if DEVICE.type == "cuda":
                PP_FLOW.half()
                inp_net.half()
            PP_MODEL = inp_net
            _LOADED = True
            print(f"[FC-GPU] ProPainter ready on {GPU_NAME} ({VRAM_GB} GB)", flush=True)
        finally:
            torch.load = orig_load


def verify_token(x_worker_token: Optional[str]) -> None:
    if WORKER_TOKEN and (x_worker_token or "").strip() != WORKER_TOKEN:
        raise HTTPException(status_code=401, detail="访问密钥错误")


def detect_shots(thumbs_bgr: List[np.ndarray]) -> List[Tuple[int, int]]:
    n = len(thumbs_bgr)
    if n <= 1:
        return [(0, n)]
    cuts = [0]
    prev = thumbs_bgr[0]
    ph = cv2.calcHist([cv2.cvtColor(prev, cv2.COLOR_BGR2HSV)], [0, 1], None, [32, 32], [0, 180, 0, 256])
    cv2.normalize(ph, ph)
    for i in range(1, n):
        cur = thumbs_bgr[i]
        mad = float(np.abs(cur.astype(np.float32) - prev.astype(np.float32)).mean())
        ch = cv2.calcHist([cv2.cvtColor(cur, cv2.COLOR_BGR2HSV)], [0, 1], None, [32, 32], [0, 180, 0, 256])
        cv2.normalize(ch, ch)
        corr = float(cv2.compareHist(ph, ch, cv2.HISTCMP_CORREL))
        if (mad > 16.0 or (mad > 10.0 and corr < 0.72)) and (i - cuts[-1] >= 4):
            cuts.append(i)
        prev, ph = cur, ch
    cuts.append(n)
    return [(cuts[k], cuts[k + 1]) for k in range(len(cuts) - 1)]


def resolve_boxes(preset: Dict[str, Any], vw: int, vh: int, coord_mode: str = "") -> List[Tuple[int, int, int, int]]:
    mode = coord_mode if coord_mode in ("pixel", "ratio") else preset.get("coord_mode", "pixel")
    rw, rh = max(1, int(preset.get("ref_width", vw))), max(1, int(preset.get("ref_height", vh)))
    same = (rw == vw and rh == vh)
    res = []
    for b in preset.get("boxes", []):
        if mode == "pixel" or same:
            x1 = int(round(b.get("x", b.get("rx", 0) * rw)))
            y1 = int(round(b.get("y", b.get("ry", 0) * rh)))
            bw = int(round(b.get("w", b.get("rw", 0.1) * rw)))
            bh = int(round(b.get("h", b.get("rh", 0.1) * rh)))
        else:
            x1 = int(round(b.get("rx", b.get("x", 0) / rw) * vw))
            y1 = int(round(b.get("ry", b.get("y", 0) / rh) * vh))
            bw = int(round(b.get("rw", b.get("w", 16) / rw) * vw))
            bh = int(round(b.get("rh", b.get("h", 16) / rh) * vh))
        x1, y1 = max(0, min(vw - 2, x1)), max(0, min(vh - 2, y1))
        x2, y2 = max(x1 + 2, min(vw, x1 + max(2, bw))), max(y1 + 2, min(vh, y1 + max(2, bh)))
        res.append((x1, y1, x2, y2))
    if not res:
        raise ValueError("水印框坐标为空")
    return res


def refine_static_mask(frames_rgb: List[np.ndarray], box: Tuple[int, int, int, int], shots: List[Tuple[int, int]]) -> np.ndarray:
    """V3 anti-missed-dot static watermark contour algorithm."""
    x1, y1, x2, y2 = box
    bh, bw = y2 - y1, x2 - x1
    full = np.full((bh, bw), 255, dtype=np.uint8)
    n = len(frames_rgb)
    if bh < 8 or bw < 8 or n < 20:
        return full
    step = max(1, n // 160)
    stack = np.stack([frames_rgb[i][y1:y2, x1:x2].astype(np.float32) for i in range(0, n, step)], axis=0)
    std = stack.std(axis=0).mean(axis=2)
    if len(shots) >= 2:
        smeans = []
        for s, e in shots:
            ss = max(1, (e - s) // 30)
            sub = [frames_rgb[i][y1:y2, x1:x2].astype(np.float32) for i in range(s, e, ss)]
            if sub:
                smeans.append(np.mean(sub, axis=0))
        if len(smeans) >= 2:
            std = np.maximum(std, np.stack(smeans, axis=0).std(axis=0).mean(axis=2))
    if float((std > 13.0).mean()) < 0.12:
        return full

    gray_stack = np.mean(stack, axis=3)
    med_gray = np.median(gray_stack, axis=0).astype(np.float32)

    def _gmag(g: np.ndarray) -> np.ndarray:
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        return np.sqrt(gx * gx + gy * gy)

    g_med = _gmag(med_gray)
    g_each = np.mean([_gmag(gray_stack[i].astype(np.float32)) for i in range(len(gray_stack))], axis=0)
    edge_persist = g_med / (g_each + 5.0)

    raw = ((std < 13.5) | ((g_med > 32.0) & (edge_persist > 0.60))).astype(np.uint8) * 255
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    closed = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, k9)

    nl, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    ref = np.zeros_like(closed)
    for lbl in range(1, nl):
        area = stats[lbl, cv2.CC_STAT_AREA]
        comp = labels == lbl
        if area >= 6 and (float(std[comp].min()) < 12.5 or float(g_med[comp].max()) > 32.0):
            ref[comp] = 255
    cnts, _ = cv2.findContours(ref, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        cv2.drawContours(ref, cnts, -1, 255, thickness=cv2.FILLED)
    ref = cv2.dilate(ref, k5, iterations=1)
    cov = float((ref > 0).mean())
    return ref if (0.04 <= cov <= 0.94) else full


def snap_roi_8(x1: int, y1: int, x2: int, y2: int, W: int, H: int, min_w: int = 384, min_h: int = 240) -> Tuple[int, int, int, int]:
    def _snap(s: int, e: int, lim: int, mspan: int) -> Tuple[int, int]:
        max8 = (lim // 8) * 8
        t_min = min(max8, ((mspan + 7) // 8) * 8)
        span = e - s
        if span < t_min:
            ex = t_min - span
            s -= ex // 2
            e += ex - ex // 2
            if s < 0:
                e = min(lim, e - s); s = 0
            if e > lim:
                s = max(0, s - (e - lim)); e = lim
        s = max(0, s); e = min(lim, e)
        e = s + max(8, ((e - s) // 8) * 8)
        return s, min(lim, e)
    nx1, nx2 = _snap(x1, x2, W, min_w)
    ny1, ny2 = _snap(y1, y2, H, min_h)
    return nx1, ny1, nx2, ny2


def _get_ref_index(mid_id: int, neighbor_ids: List[int], length: int, ref_stride: int = 10, ref_num: int = -1) -> List[int]:
    ref = []
    if ref_num == -1:
        for i in range(0, length, ref_stride):
            if i not in neighbor_ids:
                ref.append(i)
    else:
        st = max(0, mid_id - ref_stride * (ref_num // 2))
        ed = min(length, mid_id + ref_stride * (ref_num // 2))
        for i in range(st, ed, ref_stride):
            if i not in neighbor_ids:
                if len(ref) > ref_num:
                    break
                ref.append(i)
    return ref


@torch.no_grad()
def run_propainter_shot(shot_rgb: List[np.ndarray], mask_u8: np.ndarray, dil_iter: int = 4, raft_iter: int = 20, subvideo_length: int = 60) -> List[np.ndarray]:
    n = len(shot_rgb)
    if n <= 1:
        return list(shot_rgb)
    oh, ow = shot_rgb[0].shape[:2]
    pw = max(64, (ow // 8) * 8)
    ph = max(64, (oh // 8) * 8)
    rs = (pw != ow or ph != oh)
    work = [cv2.resize(f, (pw, ph), interpolation=cv2.INTER_AREA) for f in shot_rgb] if rs else shot_rgb
    wmask_raw = cv2.resize(mask_u8, (pw, ph), interpolation=cv2.INTER_NEAREST) if rs else mask_u8

    mb = wmask_raw > 0
    dil_b = scipy.ndimage.binary_dilation(mb, iterations=dil_iter) if dil_iter > 0 else mb
    flow_b = scipy.ndimage.binary_dilation(mb, iterations=dil_iter + 2) if dil_iter > 0 else mb

    frames = (torch.from_numpy(np.stack(work, axis=0)).permute(0, 3, 1, 2).float() / 255.0 * 2.0 - 1.0).unsqueeze(0).to(DEVICE)
    flow_masks = torch.from_numpy(flow_b.astype(np.float32)).unsqueeze(0).unsqueeze(0).unsqueeze(0).expand(1, n, 1, ph, pw).contiguous().to(DEVICE)
    masks_dil = torch.from_numpy(dil_b.astype(np.float32)).unsqueeze(0).unsqueeze(0).unsqueeze(0).expand(1, n, 1, ph, pw).contiguous().to(DEVICE)

    short_clip = 20 if pw <= 400 else (12 if pw <= 640 else 8)
    if n > short_clip:
        fl_f, fl_b = [], []
        for f in range(0, n, short_clip):
            ef = min(n, f + short_clip)
            ff, fb = PP_RAFT(frames[:, f:ef] if f == 0 else frames[:, f - 1:ef], iters=raft_iter)
            fl_f.append(ff); fl_b.append(fb)
        gt_flows_bi = (torch.cat(fl_f, dim=1), torch.cat(fl_b, dim=1))
    else:
        gt_flows_bi = PP_RAFT(frames, iters=raft_iter)

    if DEVICE.type == "cuda":
        frames = frames.half()
        flow_masks = flow_masks.half()
        masks_dil = masks_dil.half()
        gt_flows_bi = (gt_flows_bi[0].half(), gt_flows_bi[1].half())

    flow_len = gt_flows_bi[0].size(1)
    if flow_len > subvideo_length:
        pf_f, pf_b = [], []
        pad = 5
        for f in range(0, flow_len, subvideo_length):
            sf, ef = max(0, f - pad), min(flow_len, f + subvideo_length + pad)
            ps, pe = max(0, f) - sf, ef - min(flow_len, f + subvideo_length)
            sub, _ = PP_FLOW.forward_bidirect_flow((gt_flows_bi[0][:, sf:ef], gt_flows_bi[1][:, sf:ef]), flow_masks[:, sf:ef + 1])
            sub = PP_FLOW.combine_flow((gt_flows_bi[0][:, sf:ef], gt_flows_bi[1][:, sf:ef]), sub, flow_masks[:, sf:ef + 1])
            pf_f.append(sub[0][:, ps:ef - sf - pe]); pf_b.append(sub[1][:, ps:ef - sf - pe])
        pred_flows_bi = (torch.cat(pf_f, dim=1), torch.cat(pf_b, dim=1))
    else:
        pred_flows_bi, _ = PP_FLOW.forward_bidirect_flow(gt_flows_bi, flow_masks)
        pred_flows_bi = PP_FLOW.combine_flow(gt_flows_bi, pred_flows_bi, flow_masks)
    del gt_flows_bi

    masked_frames = frames * (1 - masks_dil)
    sub_ip = min(80, subvideo_length)
    if n > sub_ip:
        uf_l, um_l = [], []
        pad = 10
        for f in range(0, n, sub_ip):
            sf, ef = max(0, f - pad), min(n, f + sub_ip + pad)
            ps, pe = max(0, f) - sf, ef - min(n, f + sub_ip)
            bs, ts, _, _, _ = masks_dil[:, sf:ef].size()
            pi, ul = PP_MODEL.img_propagation(masked_frames[:, sf:ef], (pred_flows_bi[0][:, sf:ef - 1], pred_flows_bi[1][:, sf:ef - 1]), masks_dil[:, sf:ef], "nearest")
            uf = frames[:, sf:ef] * (1 - masks_dil[:, sf:ef]) + pi.view(bs, ts, 3, ph, pw) * masks_dil[:, sf:ef]
            uf_l.append(uf[:, ps:ef - sf - pe]); um_l.append(ul.view(bs, ts, 1, ph, pw)[:, ps:ef - sf - pe])
        updated_frames, updated_masks = torch.cat(uf_l, dim=1), torch.cat(um_l, dim=1)
    else:
        bs, ts, _, _, _ = masks_dil.size()
        pi, ul = PP_MODEL.img_propagation(masked_frames, pred_flows_bi, masks_dil, "nearest")
        updated_frames = frames * (1 - masks_dil) + pi.view(bs, ts, 3, ph, pw) * masks_dil
        updated_masks = ul.view(bs, ts, 1, ph, pw)
    del masked_frames, frames, flow_masks

    comp_frames: List[Optional[np.ndarray]] = [None] * n
    n_stride = 5
    ref_num = max(1, subvideo_length // 10) if n > subvideo_length else -1
    for f in range(0, n, n_stride):
        n_ids = [i for i in range(max(0, f - n_stride), min(n, f + n_stride + 1))]
        r_ids = _get_ref_index(f, n_ids, n, 10, ref_num)
        sel = n_ids + r_ids
        p_img = PP_MODEL(
            updated_frames[:, sel],
            (pred_flows_bi[0][:, n_ids[:-1]], pred_flows_bi[1][:, n_ids[:-1]]),
            masks_dil[:, sel],
            updated_masks[:, sel],
            len(n_ids),
        )
        p_img = torch.clamp((p_img.view(-1, 3, ph, pw) + 1.0) / 2.0, 0.0, 1.0)
        p_np = (p_img.float().cpu().permute(0, 2, 3, 1).numpy() * 255.0).astype(np.uint8)
        b_m = masks_dil[0, n_ids].float().cpu().permute(0, 2, 3, 1).numpy().astype(np.uint8)
        for i, idx in enumerate(n_ids):
            im = p_np[i] * b_m[i] + work[idx] * (1 - b_m[i])
            comp_frames[idx] = im.astype(np.float32) if comp_frames[idx] is None else (comp_frames[idx] * 0.5 + im.astype(np.float32) * 0.5)

    del updated_frames, updated_masks, masks_dil, pred_flows_bi
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    out = []
    for i in range(n):
        im = np.clip(comp_frames[i], 0, 255).astype(np.uint8) if comp_frames[i] is not None else work[i]
        if rs:
            im = cv2.resize(im, (ow, oh), interpolation=cv2.INTER_CUBIC)
        out.append(im)
    return out


app = FastAPI(title="Aliyun FC ProPainter Elastic GPU Worker")


@app.on_event("startup")
def _on_startup() -> None:
    ensure_models_loaded()


@app.get("/health")
def health(x_worker_token: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    verify_token(x_worker_token)
    ensure_models_loaded()
    return {"ok": True, "gpu_name": GPU_NAME, "vram_gb": VRAM_GB, "ready": _LOADED}


@app.post("/remove")
async def remove_watermark(
    video: UploadFile = File(...),
    config: str = Form(...),
    x_worker_token: Optional[str] = Header(default=None),
) -> Response:
    """
    Synchronous stateless endpoint designed for Aliyun FC 3.0 GPU with instance_concurrency=1:
    - 1 concurrent request = 1 elastic GPU instance (auto 0 -> N -> 0)
    - Returns cleaned MP4 bytes directly so local PC saves straight to D:\\output
    """
    verify_token(x_worker_token)
    ensure_models_loaded()
    cfg = json.loads(config)
    t0 = time.time()

    tmp_dir = Path(tempfile.mkdtemp(prefix="fc_pp_"))
    in_path = tmp_dir / "in.mp4"
    out_path = tmp_dir / "out.mp4"
    try:
        with open(in_path, "wb") as f:
            while True:
                chunk = await video.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)

        with GPU_LOCK:
            cap = cv2.VideoCapture(str(in_path))
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
            frames_bgr, frames_rgb, thumbs = [], [], []
            scene_split = bool(cfg.get("scene_split", True))
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                frames_bgr.append(frame)
                frames_rgb.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                if scene_split:
                    thumbs.append(cv2.resize(frame, (160, 90)))
            cap.release()
            n = len(frames_bgr)
            if n == 0:
                raise HTTPException(status_code=400, detail="视频中没有有效画面帧")
            H, W = frames_bgr[0].shape[:2]

            shots = detect_shots(thumbs) if (scene_split and len(thumbs) > 1) else [(0, n)]
            boxes = resolve_boxes(cfg["preset"], W, H, coord_mode=str(cfg.get("coord_mode", "pixel")))
            auto_tight = bool(cfg.get("auto_tight_mask", True))
            dil_px = int(cfg.get("mask_dilation", 4))
            feather_px = int(cfg.get("feather_px", 5))
            raft_iter = int(cfg.get("raft_iter", 20))
            use_local_roi = bool(cfg.get("use_local_roi", True))

            raw_mask = np.zeros((H, W), dtype=np.uint8)
            for b in boxes:
                x1, y1, x2, y2 = b
                bm = refine_static_mask(frames_rgb, b, shots) if auto_tight else np.full((y2 - y1, x2 - x1), 255, dtype=np.uint8)
                raw_mask[y1:y2, x1:x2] = np.maximum(raw_mask[y1:y2, x1:x2], bm)

            dil_bool = scipy.ndimage.binary_dilation(raw_mask > 0, iterations=dil_px) if dil_px > 0 else (raw_mask > 0)
            dil_f32 = dil_bool.astype(np.float32)
            if feather_px > 0:
                k = feather_px * 2 + 1
                alpha = cv2.GaussianBlur(dil_f32, (k, k), 0)
                alpha = np.clip(np.maximum(alpha, (raw_mask > 0).astype(np.float32)), 0.0, 1.0)[:, :, None]
            else:
                alpha = dil_f32[:, :, None]

            if use_local_roi:
                ux1 = min(b[0] for b in boxes) - 112
                uy1 = min(b[1] for b in boxes) - 96
                ux2 = max(b[2] for b in boxes) + 112
                uy2 = max(b[3] for b in boxes) + 96
                rx1, ry1, rx2, ry2 = snap_roi_8(max(0, ux1), max(0, uy1), min(W, ux2), min(H, uy2), W, H)
            else:
                rx1, ry1, rx2, ry2 = 0, 0, W, H

            roi_mask_raw = raw_mask[ry1:ry2, rx1:rx2]
            repaired_roi_all = []
            for s, e in shots:
                shot_crops = [frames_rgb[i][ry1:ry2, rx1:rx2] for i in range(s, e)]
                repaired_roi_all.extend(run_propainter_shot(shot_crops, roi_mask_raw, dil_iter=dil_px, raft_iter=raft_iter))

            even_vf = ["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"] if (W % 2 or H % 2) else []
            cmd = [
                "ffmpeg", "-y", "-loglevel", "error",
                "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
                "-s", f"{W}x{H}", "-r", f"{fps:.6f}", "-i", "-",
                "-i", str(in_path),
                "-map", "0:v:0", "-map", "1:a?",
                *even_vf,
                "-c:v", "libx264", "-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p",
                "-c:a", "copy", "-movflags", "+faststart", "-shortest",
                str(out_path),
            ]
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
            roi_alpha = alpha[ry1:ry2, rx1:rx2]
            for i in range(n):
                comp = frames_bgr[i].copy()
                orig_p = comp[ry1:ry2, rx1:rx2].astype(np.float32)
                rep_p = cv2.cvtColor(repaired_roi_all[i], cv2.COLOR_RGB2BGR).astype(np.float32)
                comp[ry1:ry2, rx1:rx2] = np.clip(rep_p * roi_alpha + orig_p * (1.0 - roi_alpha), 0, 255).astype(np.uint8)
                proc.stdin.write(comp.tobytes())
            proc.stdin.close()
            err = proc.stderr.read().decode("utf-8", errors="replace")
            if proc.wait() != 0:
                raise RuntimeError(f"FFmpeg 封装失败：{err}")

            mp4_bytes = out_path.read_bytes()
            elapsed = round(time.time() - t0, 1)
            gc.collect()
            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()

        return Response(
            content=mp4_bytes,
            media_type="video/mp4",
            headers={
                "X-Elapsed-Sec": str(elapsed),
                "X-Gpu-Name": GPU_NAME,
            },
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
