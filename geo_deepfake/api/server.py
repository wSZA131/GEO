"""评估与接口层：REST API（对应开题报告 3.3 第 6 行）。

启动：
    python -m geo_deepfake.api.server --config configs/default.yaml --ckpt runs/exp1/best.pt

接口：
    GET  /healthz          健康检查（设备、骨干、音频模块状态）
    POST /predict/image    上传图片 → 伪造概率 / 判决 / 可信评分
    POST /predict/video    上传视频 → 抽帧聚合后的结果
    GET  /api/runs         实验产物列表（runs/ 下的评测 / 训练 / 基准 JSON）
    GET  /api/runs/{name}  单个实验的完整指标
    GET  /api/analysis     跨库泛化、消融、离线图表
    GET  /ui/              Web 可视化界面（静态单页）
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from ..config import Config
from ..engine.predictor import DeepfakePredictor
from ..utils import setup_logger

MAX_UPLOAD_BYTES = 200 * 1024 * 1024  # 200MB
WEB_DIR = Path(__file__).resolve().parent / "web"
RUNS_DIR = Path(os.environ.get("GEO_DF_RUNS") or Path(__file__).resolve().parents[2] / "runs")
METRIC_FIELDS = (
    "auc", "eer", "eer_threshold", "accuracy", "precision",
    "recall", "f1", "threshold", "tp", "fp", "fn", "tn",
    "num_samples", "num_real", "num_fake",
)


def _read_json(path: Path) -> Optional[Any]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return None


def _pick_metrics(block: Any) -> Optional[Dict[str, float]]:
    if not isinstance(block, dict):
        return None
    picked = {
        key: block[key]
        for key in METRIC_FIELDS
        if isinstance(block.get(key), (int, float)) and not isinstance(block.get(key), bool)
    }
    return picked or None


def _normalize_eval(payload: Any) -> Optional[Dict[str, Any]]:
    """把 evaluate.py（视频级/帧级）与 evaluate_audio.py（metrics）统一成同一形状。"""
    if not isinstance(payload, dict):
        return None
    if "video_level" in payload or "frame_level" in payload:
        return {
            "primary_label": "视频级",
            "primary": _pick_metrics(payload.get("video_level")),
            "secondary_label": "帧级",
            "secondary": _pick_metrics(payload.get("frame_level")),
            "split": payload.get("split"),
            "ckpt": payload.get("ckpt"),
            "device": payload.get("device"),
            "latency": payload.get("latency") if isinstance(payload.get("latency"), dict) else None,
        }
    metrics = payload.get("metrics") if isinstance(payload.get("metrics"), dict) else payload
    picked = _pick_metrics(metrics)
    if picked is None:
        return None
    return {
        "primary_label": "样本级",
        "primary": picked,
        "secondary_label": None,
        "secondary": None,
        "split": payload.get("split"),
        "ckpt": payload.get("ckpt"),
        "device": payload.get("device"),
        "latency": payload.get("latency") if isinstance(payload.get("latency"), dict) else None,
    }


def _normalize_sweep(block: Any) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not isinstance(block, dict):
        return rows
    for key, value in block.items():
        metrics = _pick_metrics(value)
        if metrics:
            rows.append({"label": key, **metrics})
    return rows


def _normalize_bench(payload: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(payload, dict):
        return None
    backends = payload.get("backends") if isinstance(payload.get("backends"), dict) else {}
    return {
        "modality": payload.get("modality"),
        "backbone": payload.get("backbone"),
        "frames_per_clip": payload.get("frames_per_clip"),
        "window_s": payload.get("window_s"),
        "feature": payload.get("feature"),
        "iters": payload.get("iters"),
        "end_to_end": payload.get("end_to_end") if isinstance(payload.get("end_to_end"), dict) else None,
        "backends": [
            {"name": name, **(value if isinstance(value, dict) else {})}
            for name, value in backends.items()
        ],
    }


def _normalize_robustness(payload: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(payload, dict):
        return None
    baseline = payload.get("baseline") if isinstance(payload.get("baseline"), dict) else {}
    return {
        "split": payload.get("split"),
        "videos": payload.get("videos"),
        "baseline": _pick_metrics(baseline),
        "latency_ms_mean": baseline.get("latency_ms_mean"),
        "jpeg": _normalize_sweep(payload.get("jpeg")),
        "resolution": _normalize_sweep(payload.get("resolution")),
    }


def _run_files(run_dir: Path) -> Dict[str, Path]:
    found: Dict[str, Path] = {}
    for path in sorted(run_dir.iterdir()):
        if not path.is_file():
            continue
        name = path.name.lower()
        if name.startswith("eval_") and name.endswith(".json"):
            found[name[:-5]] = path  # eval_val / eval_test
        elif name == "train_log.json":
            found["train_log"] = path
        elif name == "bench.json":
            found["bench"] = path
        elif name.startswith("robustness") and name.endswith(".json"):
            found.setdefault("robustness", path)
        elif name == "model.json":
            found["model"] = path
    return found


def _collect_run(name: str, detail: bool) -> Dict[str, Any]:
    root = RUNS_DIR.resolve()
    run_dir = (RUNS_DIR / name).resolve()
    if run_dir.parent != root or not run_dir.is_dir():
        raise HTTPException(status_code=404, detail=f"未知实验: {name}")

    files = _run_files(run_dir)
    evals: Dict[str, Any] = {}
    for key, path in files.items():
        if key.startswith("eval_"):
            normalized = _normalize_eval(_read_json(path))
            if normalized:
                evals[key[len("eval_"):]] = normalized

    bench = _normalize_bench(_read_json(files["bench"])) if "bench" in files else None
    modality = (bench or {}).get("modality") or (
        "audio" if any((item.get("latency") or {}).get("utterances") for item in evals.values()) else "visual"
    )
    primary_split = next((split for split in ("val", "test") if split in evals), next(iter(evals), None))
    analysis_modality = "audio" if modality == "audio" else "visual"

    summary: Dict[str, Any] = {
        "name": name,
        "modality": analysis_modality,
        "primary_split": primary_split,
        "primary_label": evals.get(primary_split, {}).get("primary_label"),
        "primary": evals.get(primary_split, {}).get("primary"),
        "splits": sorted(evals),
        "has_train_log": "train_log" in files,
        "has_bench": bench is not None,
        "has_robustness": "robustness" in files,
    }
    if not detail:
        return summary

    history: List[Dict[str, Any]] = []
    log = _read_json(files["train_log"]) if "train_log" in files else None
    if isinstance(log, dict) and isinstance(log.get("history"), list):
        for item in log["history"]:
            if not isinstance(item, dict):
                continue
            history.append({
                "epoch": item.get("epoch"),
                "train_loss": item.get("train_loss"),
                "val": _pick_metrics(item.get("val")),
            })

    summary.update({
        "evals": evals,
        "history": history,
        "bench": bench,
        "robustness": _normalize_robustness(_read_json(files["robustness"])) if "robustness" in files else None,
        "model": _read_json(files["model"]) if "model" in files else None,
        "artifacts": sorted(
            [p.name for p in run_dir.iterdir() if p.is_file() and p.suffix in {".pt", ".onnx"}]
        ),
    })
    return summary


def _run_index() -> List[Dict[str, Any]]:
    if not RUNS_DIR.is_dir():
        return []
    runs: List[Dict[str, Any]] = []
    for entry in sorted(RUNS_DIR.iterdir()):
        if not entry.is_dir() or entry.name == "figures":
            continue
        if not _run_files(entry):
            continue
        try:
            runs.append(_collect_run(entry.name, detail=False))
        except HTTPException:
            continue
    return runs


def _cross_dataset_rows() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not RUNS_DIR.is_dir():
        return rows
    for path in sorted(RUNS_DIR.glob("*.json")):
        payload = _read_json(path)
        if not isinstance(payload, dict):
            continue
        if "video_level" not in payload and "frame_level" not in payload:
            continue
        video = _pick_metrics(payload.get("video_level")) or {}
        frame = _pick_metrics(payload.get("frame_level")) or {}
        rows.append({
            "file": path.name,
            "ckpt": payload.get("ckpt"),
            "split": payload.get("split"),
            "video_auc": video.get("auc"),
            "video_eer": video.get("eer"),
            "frame_auc": frame.get("auc"),
            "frame_eer": frame.get("eer"),
        })
    return rows


def _ablation_payload() -> Optional[Dict[str, Any]]:
    path = RUNS_DIR / "ablation" / "ablation_all.json"
    if not path.exists():
        path = next(iter(sorted(RUNS_DIR.rglob("ablation_all.json"))), None)
    payload = _read_json(path) if path else None
    if not isinstance(payload, dict):
        return None
    geo = payload.get("geo") if isinstance(payload.get("geo"), dict) else {}
    fusion = payload.get("fusion") if isinstance(payload.get("fusion"), dict) else {}
    return {
        "temporal": payload.get("temporal") if isinstance(payload.get("temporal"), dict) else None,
        "fusion": {
            "threshold": fusion.get("threshold"),
            "weights": fusion.get("weights") if isinstance(fusion.get("weights"), dict) else {},
        },
        "geo": {
            "grid": geo.get("grid") if isinstance(geo.get("grid"), list) else [],
            "contrast": geo.get("contrast") if isinstance(geo.get("contrast"), list) else [],
        },
        "source": str(path),
    }


def _figure_list() -> List[Dict[str, str]]:
    figures_dir = RUNS_DIR / "figures"
    if not figures_dir.is_dir():
        return []
    items = []
    for path in sorted(figures_dir.rglob("*.png")):
        rel = path.relative_to(figures_dir).as_posix()
        items.append({"url": f"/figures/{rel}", "label": rel.replace("/", " · ")})
    return items


def _meta_from_query(provenance: Optional[float], duplication: Optional[float]) -> Optional[Dict[str, float]]:
    if provenance is None and duplication is None:
        return None
    return {"provenance": float(provenance or 0.0), "duplication": float(duplication or 0.0)}


def create_app(config_path: Optional[str] = None, ckpt: Optional[str] = None) -> FastAPI:
    logger = setup_logger()
    app = FastAPI(title="GEO 营销场景实时深度伪造检测 API", version="0.1.0")
    state: Dict[str, Any] = {"predictor": None}

    cfg_path = config_path or os.environ.get("GEO_DF_CONFIG") or "configs/default.yaml"
    ckpt_path = ckpt or os.environ.get("GEO_DF_CKPT")

    def get_predictor() -> DeepfakePredictor:
        if state["predictor"] is None:
            cfg = Config.load(cfg_path) if Path(cfg_path).exists() else Config()
            if ckpt_path:
                cfg.infer.ckpt = ckpt_path
            if not Path(cfg.infer.ckpt).exists():
                logger.warning("未找到权重 %s，使用随机初始化模型（仅用于接口联调）", cfg.infer.ckpt)
            state["predictor"] = DeepfakePredictor(cfg=cfg, ckpt=cfg.infer.ckpt)
            logger.info("模型加载完成: backbone=%s device=%s", cfg.model.backbone, state["predictor"].device_name)
        return state["predictor"]

    @app.get("/healthz")
    def healthz() -> Dict[str, Any]:
        predictor = get_predictor()
        return {
            "status": "ok",
            "device": predictor.device_name,
            "backbone": predictor.backbone,
            "image_size": predictor.image_size,
            "frames_per_video": predictor.frames_per_video,
            "threshold": predictor.threshold,
            "audio_module": predictor.audio.available,
            "audio_ckpt": predictor.audio.ckpt,
        }

    async def _read_upload(file: UploadFile) -> bytes:
        data = await file.read()
        if not data:
            raise HTTPException(status_code=400, detail="上传内容为空")
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="文件超出大小限制")
        return data

    def _write_temp(data: bytes, suffix: str, bucket: list) -> str:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(data)
            bucket.append(tmp.name)
        return tmp.name

    @app.post("/predict/image")
    async def predict_image(
        file: UploadFile = File(...),
        provenance: Optional[float] = Query(None, ge=0.0, le=1.0, description="来源凭证完备度"),
        duplication: Optional[float] = Query(None, ge=0.0, le=1.0, description="内容重复度"),
    ) -> Dict[str, Any]:
        data = await _read_upload(file)
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise HTTPException(status_code=400, detail="无法解码图片")
        predictor = get_predictor()
        try:
            result = predictor.predict_image(image, meta=_meta_from_query(provenance, duplication))
        except Exception as exc:  # pragma: no cover - 运行时保护
            raise HTTPException(status_code=500, detail=f"推理失败: {exc}") from exc
        return result

    @app.post("/predict/video")
    async def predict_video(
        file: UploadFile = File(...),
        audio: Optional[UploadFile] = File(None, description="可选：同一素材的音轨，用于多模态融合"),
        num_frames: Optional[int] = Query(None, ge=1, le=64, description="均匀抽帧数量"),
        provenance: Optional[float] = Query(None, ge=0.0, le=1.0),
        duplication: Optional[float] = Query(None, ge=0.0, le=1.0),
    ) -> Dict[str, Any]:
        data = await _read_upload(file)
        suffix = Path(file.filename or "upload.mp4").suffix or ".mp4"
        predictor = get_predictor()
        tmp_paths = []
        try:
            video_path = _write_temp(data, suffix, tmp_paths)
            audio_path = None
            if audio is not None:
                audio_data = await _read_upload(audio)
                audio_suffix = Path(audio.filename or "audio.wav").suffix or ".wav"
                audio_path = _write_temp(audio_data, audio_suffix, tmp_paths)
            result = predictor.predict_video(
                video_path,
                num_frames=num_frames,
                meta=_meta_from_query(provenance, duplication),
                audio_path=audio_path,
            )
        except Exception as exc:  # pragma: no cover - 运行时保护
            raise HTTPException(status_code=500, detail=f"推理失败: {exc}") from exc
        finally:
            for path in tmp_paths:
                Path(path).unlink(missing_ok=True)
        return result

    @app.post("/predict/audio")
    async def predict_audio(
        file: UploadFile = File(...),
        provenance: Optional[float] = Query(None, ge=0.0, le=1.0),
        duplication: Optional[float] = Query(None, ge=0.0, le=1.0),
    ) -> Dict[str, Any]:
        data = await _read_upload(file)
        suffix = Path(file.filename or "audio.wav").suffix or ".wav"
        predictor = get_predictor()
        if not predictor.audio.available:
            raise HTTPException(status_code=503, detail="音频检测权重未加载，请先用 train_audio.py 训练")
        tmp_paths = []
        try:
            audio_path = _write_temp(data, suffix, tmp_paths)
            result = predictor.predict_audio(
                audio_path, meta=_meta_from_query(provenance, duplication)
            )
        except HTTPException:
            raise
        except Exception as exc:  # pragma: no cover - 运行时保护
            raise HTTPException(status_code=500, detail=f"推理失败: {exc}") from exc
        finally:
            for path in tmp_paths:
                Path(path).unlink(missing_ok=True)
        return result

    # ------------------------------------------------------------ 实验数据（看板）
    @app.get("/api/runs")
    def list_runs() -> Dict[str, Any]:
        runs = _run_index()
        return {"runs_dir": str(RUNS_DIR), "count": len(runs), "runs": runs}

    @app.get("/api/runs/{name}")
    def run_detail(name: str) -> Dict[str, Any]:
        return _collect_run(name, detail=True)

    @app.get("/api/analysis")
    def analysis() -> Dict[str, Any]:
        return {
            "cross": _cross_dataset_rows(),
            "ablation": _ablation_payload(),
            "figures": _figure_list(),
        }

    # ------------------------------------------------------------ 静态资源（Web UI）
    if WEB_DIR.is_dir():
        app.mount("/ui", StaticFiles(directory=str(WEB_DIR), html=True), name="ui")

        @app.get("/", include_in_schema=False)
        def index() -> RedirectResponse:
            return RedirectResponse(url="/ui/")

    figures_dir = (RUNS_DIR / "figures").resolve()
    if figures_dir.is_dir():
        app.mount("/figures", StaticFiles(directory=str(figures_dir)), name="figures")

    return app


app = create_app()


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=os.environ.get("GEO_DF_CONFIG", "configs/default.yaml"))
    parser.add_argument("--ckpt", default=os.environ.get("GEO_DF_CKPT"))
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    global app
    app = create_app(args.config, args.ckpt)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
