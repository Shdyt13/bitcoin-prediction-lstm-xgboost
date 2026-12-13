# ---------------------------------------------------------
# Copyright (c) Shdyt13
# ---------------------------------------------------------
"""
Offline training script for the Bitcoin price forecasting models.
Diselaraskan 100% dengan alur pemrosesan pada halaman web (backend/api.py).
"""

import argparse
from datetime import datetime, timezone
import functools
import json
import logging
import os
import sys
import tempfile

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from utils.model_utils import (
    CLOSE_COL_INDEX,
    FORECAST_HORIZONS,
    WINDOW_SIZE,
    evaluate_predictions,
    extract_training_metadata,
    inverse_transform_close,
    run_hybrid,
    run_lstm,
    run_xgboost,
)
from utils.preprocessing import DataFormatError, clean_bitcoin_data
from utils.windowing import create_sequences

MODELS_DIR = os.path.join(BASE_DIR, "models")
DEFAULT_TRAIN_CSV = os.path.join(BASE_DIR, "data", "Data Training 2020 - 2025.csv")
DEFAULT_TEST_CSV = os.path.join(BASE_DIR, "data", "Data Testing 2026.csv")

XGB_PARAM_GRID = {
    "n_estimators": [100, 200],
    "learning_rate": [0.05, 0.1],
    "max_depth": [3, 5],
    "subsample": [0.8, 1.0],
    "colsample_bytree": [0.8, 1.0],
}
XGB_N_ITER = 5
LSTM_EPOCHS = 30
LSTM_PATIENCE = 3

ALGORITHM_RUNNERS = {
    "xgboost": functools.partial(run_xgboost, param_grid=XGB_PARAM_GRID, n_iter=XGB_N_ITER),
    "lstm": functools.partial(run_lstm, epochs=LSTM_EPOCHS, patience=LSTM_PATIENCE),
    "hybrid": functools.partial(
        run_hybrid,
        param_grid=XGB_PARAM_GRID,
        n_iter=XGB_N_ITER,
        epochs=LSTM_EPOCHS,
        patience=LSTM_PATIENCE,
    ),
}

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def parse_args():
    """Membaca argumen dataset training dan direktori model."""
    parser = argparse.ArgumentParser(description="Train Bitcoin forecasting models.")
    parser.add_argument(
        "--train", default=DEFAULT_TRAIN_CSV, help="Path to the training CSV."
    )
    parser.add_argument(
        "--test", default=DEFAULT_TEST_CSV, help="Path to the testing CSV."
    )
    parser.add_argument(
        "--models-dir", default=MODELS_DIR, help="Directory to write trained models/metrics into."
    )
    return parser.parse_args()


def prepare_test_sequences(train_data, test_data, scaler, horizon):
    """Membuat sekuens testing dengan data training sebagai konteks historis."""
    context_size = WINDOW_SIZE + horizon - 1
    if len(train_data) < context_size:
        raise DataFormatError(
            f"Training data has only {len(train_data)} rows, but at least "
            f"{context_size} are needed for horizon={horizon}."
        )
    past_data = train_data[-context_size:]

    combined_data = np.vstack((past_data, test_data))
    scaled_data = scaler.transform(combined_data)

    return create_sequences(scaled_data, WINDOW_SIZE, horizon, target_col_index=CLOSE_COL_INDEX)


def _save_json_atomic(payload, path):
    """Menyimpan payload JSON secara atomik ke path yang ditentukan."""
    directory = os.path.dirname(path) or "."
    fd, tmp_path = tempfile.mkstemp(dir=directory, suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def _setup_file_logger(models_dir):
    """Mengatur handler file untuk log proses training."""
    log_path = os.path.join(models_dir, "training_process.log")
    handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    handler.setLevel(logging.INFO)
    handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logger.addHandler(handler)
    return handler, log_path


def _log_training_details(algorithm, horizon, seq_info, meta, evaluation, future_prediction):
    """Mencatat detail training, tuning, dan evaluasi."""
    logger.info(
        "[%s | H+%d] Sekuens: train=%d, test=%d, context_rows=%d",
        algorithm.upper(),
        horizon,
        seq_info["sekuens_training"],
        seq_info["sekuens_testing"],
        seq_info["context_stitching_rows"],
    )

    lstm_meta = meta.get("lstm_training")
    if lstm_meta:
        logger.info(
            "[%s | H+%d] LSTM Training: %d/%d epoch | best_epoch=%d (val_loss=%.8f, train_loss=%.8f) | stopped_early=%s",
            algorithm.upper(),
            horizon,
            lstm_meta["epochs_trained"],
            lstm_meta["max_epochs"],
            lstm_meta["best_epoch"],
            lstm_meta["best_val_loss"],
            lstm_meta["best_train_loss"],
            lstm_meta["stopped_early"],
        )
        for ep in lstm_meta.get("epoch_history", []):
            marker = " <-- BEST (restore_best_weights)" if ep.get("is_best_epoch") else ""
            logger.info(
                "    Epoch %02d: train_loss=%.8f | val_loss=%.8f%s",
                ep["epoch"],
                ep["train_loss"],
                ep["val_loss"],
                marker,
            )

    xgb_meta = meta.get("xgboost_tuning")
    if xgb_meta:
        logger.info(
            "[%s | H+%d] XGBoost %s (%d kandidat, %d-fold CV): best_cv_mae=%.8f | best_params=%s",
            algorithm.upper(),
            horizon,
            xgb_meta["search_method"],
            xgb_meta["n_iter"],
            xgb_meta["cv_folds"],
            xgb_meta["best_cv_mae"],
            json.dumps(xgb_meta["best_params"]),
        )
        for cand in xgb_meta.get("candidates", []):
            best_tag = " <-- BEST" if cand["rank"] == 1 else ""
            logger.info(
                "    Kandidat #%d (rank=%d): mean_cv_mae=%.8f | std=%.8f | n_est=%d lr=%.3f depth=%d sub=%.1f col=%.1f%s",
                cand["iteration"],
                cand["rank"],
                cand["mean_cv_mae"],
                cand["std_cv_mae"],
                cand["n_estimators"],
                cand["learning_rate"],
                cand["max_depth"],
                cand["subsample"],
                cand["colsample_bytree"],
                best_tag,
            )

    res_meta = meta.get("residual_stats")
    if res_meta:
        logger.info(
            "[%s | H+%d] Residual Stats (scaled): train_mae=%.8f | test_mae=%.8f | future_base=%.6f + residual=%.6f = %.6f",
            algorithm.upper(),
            horizon,
            res_meta["train_residual_mae_scaled"],
            res_meta["test_residual_mae_scaled"],
            res_meta["future_lstm_base_scaled"],
            res_meta["future_xgb_residual_scaled"],
            res_meta["future_hybrid_final_scaled"],
        )

    logger.info(
        "[%s | H+%d] Evaluasi & Prediksi: RMSE=%.2f | MAE=%.2f | MAPE=%.4f%% | Future_Pred=%.2f",
        algorithm.upper(),
        horizon,
        evaluation["RMSE"],
        evaluation["MAE"],
        evaluation["MAPE"],
        future_prediction,
    )


def _build_best_model_summary(all_reports):
    """Membandingkan performa model dan memilih algoritma terbaik."""
    per_horizon = {}
    avg_mape_per_algo = {}

    for algo, report in all_reports.items():
        mapes = [
            ev["MAPE"]
            for ev in report["evaluasi"].values()
            if isinstance(ev.get("MAPE"), (int, float))
        ]
        if mapes:
            avg_mape_per_algo[algo] = float(sum(mapes) / len(mapes))

    for horizon in FORECAST_HORIZONS:
        h_key = str(horizon)
        candidates = {}
        for algo, report in all_reports.items():
            ev = report["evaluasi"].get(h_key)
            if ev:
                candidates[algo] = {
                    "RMSE": ev["RMSE"],
                    "MAE": ev["MAE"],
                    "MAPE": ev["MAPE"],
                    "future_prediction": report["hasil_prediksi"].get(h_key),
                }
        if not candidates:
            continue
        best_by_mape = min(candidates, key=lambda a: candidates[a]["MAPE"])
        best_by_rmse = min(candidates, key=lambda a: candidates[a]["RMSE"])
        best_by_mae = min(candidates, key=lambda a: candidates[a]["MAE"])
        per_horizon[h_key] = {
            "best_model_by_mape": best_by_mape,
            "best_model_by_rmse": best_by_rmse,
            "best_model_by_mae": best_by_mae,
            "comparison": candidates,
        }

    overall_best = (
        min(avg_mape_per_algo, key=avg_mape_per_algo.get)
        if avg_mape_per_algo
        else None
    )
    return {
        "selection_criterion": "lowest_MAPE",
        "per_horizon": per_horizon,
        "average_mape_by_algorithm": avg_mape_per_algo,
        "overall_best_algorithm": overall_best,
    }


def _save_trained_model(algorithm, model_obj, horizon, models_dir):
    """Menyimpan model terlatih sesuai format algoritmanya."""
    if algorithm == "xgboost":
        model_obj.save_model(os.path.join(models_dir, f"xgb_model_h{horizon}.json"))
    elif algorithm == "lstm":
        model_obj.save(os.path.join(models_dir, f"lstm_model_h{horizon}.keras"))
    elif algorithm == "hybrid":
        lstm_base, hybrid_xgb = model_obj
        lstm_base.save(os.path.join(models_dir, f"hybrid_lstm_model_h{horizon}.keras"))
        hybrid_xgb.save_model(os.path.join(models_dir, f"hybrid_model_h{horizon}.json"))


def train_models(train_path, test_path, models_dir=MODELS_DIR):
    """Melatih, mengevaluasi, dan menyimpan model prediksi semua horizon."""
    if not os.path.exists(train_path):
        logger.error("File training tidak ditemukan di %s", train_path)
        return False
    if not os.path.exists(test_path):
        logger.error("File testing tidak ditemukan di %s", test_path)
        return False

    os.makedirs(models_dir, exist_ok=True)
    file_handler, log_path = _setup_file_logger(models_dir)
    all_reports = {}
    summary_info_data = {}

    try:
        logger.info("Memulai proses training model (XGBoost, LSTM, & Hybrid)...")

        # ==========================================
        # === PRA-PEMROSESAN DATA ===
        # ==========================================
        logger.info("Membaca dan membersihkan dataset...")
        try:
            train_df, train_clean, train_date_col, _ = clean_bitcoin_data(train_path)
            test_df, test_clean, date_column, close_column = clean_bitcoin_data(test_path)
        except DataFormatError as exc:
            logger.error("Gagal membersihkan data: %s", exc)
            return False

        train_data = train_clean.values
        test_data = test_clean.values

        # Skala data (Normalisasi Min-Max) menggunakan data latih
        logger.info("Melakukan scaling (Min-Max) dan menyimpan scaler...")
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaler.fit(train_data)
        joblib.dump(scaler, os.path.join(models_dir, "scaler.pkl"))
        logger.info(
            "Scaler Min-Max disimpan: Open=[%.2f, %.2f] | Close=[%.2f, %.2f]",
            float(scaler.data_min_[0]),
            float(scaler.data_max_[0]),
            float(scaler.data_min_[1]),
            float(scaler.data_max_[1]),
        )

        scaled_train = scaler.transform(train_data)
        last_test_date = test_df[date_column].iloc[-1]
        test_dates_all = test_df[date_column].dt.strftime("%d %b %Y").tolist()

        # Menyiapkan data 30 hari terakhir untuk keperluan visualisasi grafik (sama dengan api.py)
        latest_data = test_df.tail(30)
        history_dates = latest_data[date_column].dt.strftime("%d %b %Y").tolist()
        history_prices = latest_data[close_column].tolist()

        # ==========================================
        # === TRAINING MODEL & PREDIKSI (Sama dengan Web API) ===
        # ==========================================
        for algorithm, run_algorithm in ALGORITHM_RUNNERS.items():
            logger.info("=== Menjalankan Algoritma: %s ===", algorithm.upper())
            predictions = {}
            evaluations = {}
            analisis_training = {}
            horizons_sequence_info = {}
            future_dates = []
            future_prices = []
            info_data = {}

            for horizon in FORECAST_HORIZONS:
                logger.info("--- Memproses %s | Target Horizon: %d Hari ---", algorithm.upper(), horizon)

                try:
                    # Membentuk sekuens Sliding Window
                    X_train, y_train = create_sequences(
                        scaled_train, WINDOW_SIZE, horizon, target_col_index=CLOSE_COL_INDEX
                    )
                    X_test, y_test = prepare_test_sequences(train_data, test_data, scaler, horizon)
                except (ValueError, DataFormatError) as exc:
                    logger.error("Melewati horizon %d: %s", horizon, exc)
                    continue

                seq_info = {
                    "horizon_days": int(horizon),
                    "window_size": int(WINDOW_SIZE),
                    "context_stitching_rows": int(WINDOW_SIZE + horizon - 1),
                    "sekuens_training": int(len(X_train)),
                    "sekuens_testing": int(len(X_test)),
                }
                horizons_sequence_info[str(horizon)] = seq_info

                if horizon == 1:
                    info_data = {
                        "total_baris": len(train_data) + len(test_data),
                        "data_training_mentah": len(train_data),
                        "data_testing_mentah": len(test_data),
                        "sekuens_training": len(X_train),
                        "sekuens_testing": len(X_test),
                        "window_size": int(WINDOW_SIZE),
                        "train_start_date": train_df[train_date_col].iloc[0].strftime("%d %b %Y"),
                        "train_end_date": train_df[train_date_col].iloc[-1].strftime("%d %b %Y"),
                        "test_start_date": test_df[date_column].iloc[0].strftime("%d %b %Y"),
                        "test_end_date": test_df[date_column].iloc[-1].strftime("%d %b %Y"),
                        "scaler_min_open": float(scaler.data_min_[0]),
                        "scaler_max_open": float(scaler.data_max_[0]),
                        "scaler_min_close": float(scaler.data_min_[1]),
                        "scaler_max_close": float(scaler.data_max_[1]),
                        "test_dates": test_dates_all,
                    }

                # Data historis 30 hari terakhir untuk proyeksi ke masa depan (Blind Forecasting)
                future_input_raw = test_data[-WINDOW_SIZE:]
                future_input = scaler.transform(future_input_raw)

                try:
                    # Menjalankan Algoritma Terpilih (XGBoost, LSTM, atau Hybrid)
                    model_obj, y_pred_test_scaled, future_prediction_scaled = run_algorithm(
                        X_train, y_train, X_test, future_input
                    )
                    meta_horizon = extract_training_metadata(algorithm, model_obj)
                    analisis_training[str(horizon)] = meta_horizon
                    _save_trained_model(algorithm, model_obj, horizon, models_dir)

                    # Denormalisasi untuk mendapatkan hasil pada rentang harga aktual
                    y_test_actual = inverse_transform_close(scaler, y_test)
                    y_pred_test_actual = inverse_transform_close(scaler, y_pred_test_scaled)
                    eval_horizon = evaluate_predictions(y_test_actual, y_pred_test_actual)
                    evaluations[str(horizon)] = eval_horizon

                    future_prediction = float(
                        inverse_transform_close(scaler, np.array([future_prediction_scaled]))[0]
                    )
                    predictions[str(horizon)] = future_prediction

                    future_dates.append(
                        (last_test_date + pd.Timedelta(days=horizon)).strftime("%d %b %Y")
                    )
                    future_prices.append(future_prediction)

                    _log_training_details(
                        algorithm, horizon, seq_info, meta_horizon, eval_horizon, future_prediction
                    )
                except Exception:
                    logger.exception("Training %s gagal pada horizon %d", algorithm, horizon)
                    continue

            info_data["horizons_sequence_info"] = horizons_sequence_info
            if not summary_info_data and info_data:
                summary_info_data = info_data

            if evaluations:
                report_payload = {
                    "status": "success",
                    "hasil_prediksi": predictions,
                    "evaluasi": evaluations,
                    "analisis_training": analisis_training,
                    "info_data": info_data,
                    "grafik": {
                        "history_dates": history_dates,
                        "history_prices": history_prices,
                        "future_dates": future_dates,
                        "future_prices": future_prices,
                    },
                }
                all_reports[algorithm] = report_payload
                _save_json_atomic(
                    report_payload,
                    os.path.join(models_dir, f"metrics_{algorithm}.json"),
                )

        best_model_summary = _build_best_model_summary(all_reports)
        logger.info("=== RINGKASAN PEMILIHAN MODEL TERBAIK (BEST MODEL) ===")
        for h_key, h_best in best_model_summary["per_horizon"].items():
            logger.info(
                "Horizon H+%s | Best by MAPE: %s | Best by RMSE: %s | Best by MAE: %s",
                h_key,
                h_best["best_model_by_mape"].upper(),
                h_best["best_model_by_rmse"].upper(),
                h_best["best_model_by_mae"].upper(),
            )
        if best_model_summary["overall_best_algorithm"]:
            logger.info(
                "Overall Best Algorithm (rata-rata MAPE terendah): %s (%.4f%%)",
                best_model_summary["overall_best_algorithm"].upper(),
                best_model_summary["average_mape_by_algorithm"][
                    best_model_summary["overall_best_algorithm"]
                ],
            )

        summary_payload = {
            "status": "success",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "dataset": {
                "train_path": os.path.abspath(train_path),
                "test_path": os.path.abspath(test_path),
                "total_baris": summary_info_data.get("total_baris"),
                "data_training_mentah": summary_info_data.get("data_training_mentah"),
                "data_testing_mentah": summary_info_data.get("data_testing_mentah"),
                "train_start_date": summary_info_data.get("train_start_date"),
                "train_end_date": summary_info_data.get("train_end_date"),
                "test_start_date": summary_info_data.get("test_start_date"),
                "test_end_date": summary_info_data.get("test_end_date"),
                "scaler_min_open": summary_info_data.get("scaler_min_open"),
                "scaler_max_open": summary_info_data.get("scaler_max_open"),
                "scaler_min_close": summary_info_data.get("scaler_min_close"),
                "scaler_max_close": summary_info_data.get("scaler_max_close"),
                "horizons_sequence_info": summary_info_data.get("horizons_sequence_info"),
            },
            "tahapan_pelatihan": {
                algo: {
                    "horizons": rep["analisis_training"],
                }
                for algo, rep in all_reports.items()
            },
            "evaluasi_dan_prediksi": {
                algo: {
                    "hasil_prediksi": rep["hasil_prediksi"],
                    "evaluasi": {
                        h: {
                            "RMSE": ev["RMSE"],
                            "MAE": ev["MAE"],
                            "MAPE": ev["MAPE"],
                        }
                        for h, ev in rep["evaluasi"].items()
                    },
                }
                for algo, rep in all_reports.items()
            },
            "pemilihan_best_model": best_model_summary,
            "artifacts_saved": sorted(os.listdir(models_dir)) + ["training_summary.json"],
        }
        _save_json_atomic(summary_payload, os.path.join(models_dir, "training_summary.json"))

        logger.info("Semua model, log proses ('%s'), dan ringkasan ('training_summary.json') berhasil disimpan di '%s'.", os.path.basename(log_path), models_dir)
        return True
    finally:
        logger.removeHandler(file_handler)
        file_handler.close()


if __name__ == "__main__":
    args = parse_args()
    success = train_models(args.train, args.test, args.models_dir)
    sys.exit(0 if success else 1)
