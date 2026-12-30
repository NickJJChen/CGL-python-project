# -*- coding: utf-8 -*-
"""
1CGL SPM BENDER FORCE 模型訓練程式 (data training01.py)

依據 04_1CGL_Colab_Trainin_02.ipynb 邏輯整合打包，並嚴格對齊 predict.py 的特徵順序、
欄位名稱與類別對照表（27 項輸入特徵），訓練產出之 JSON 模型可直接供 predict.py 載入推論。
"""

import argparse
import gc
import glob
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed

import matplotlib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA_PATH = r"G:\我的雲端硬碟\00 Antigravity\01 training data\1CGLdata"
DEFAULT_TITLE_PATH = r"G:\我的雲端硬碟\00 Antigravity\01 training data\1CGLdata\title.txt"
DEFAULT_OUTPUT_DIR = r"G:\我的雲端硬碟\00 Antigravity\01 training data\1CGLdata\outputs_03"

TARGET = "SPM BENDER FORCE"
DROP_COLUMNS = ["Time", "Length", "Line Speed"]
CAT_FEATURES = ["Material", "Coater Number"]

# 嚴格對齊 predict.py 之鋼種 (Material) 對應表 (18 種)
MATERIAL_MAPPING = {
    "CF1J": 0.0,
    "CF2J": 1.0,
    "CF3J": 2.0,
    "CF4J": 3.0,
    "CPDJ": 4.0,
    "CPFJ": 5.0,
    "CQ1J": 6.0,
    "CQSJ": 7.0,
    "CREJ": 8.0,
    "CRGJ": 9.0,
    "CRKJ": 10.0,
    "CSDJ": 11.0,
    "CSGJ": 12.0,
    "CWFJ": 13.0,
    "CWHJ": 14.0,
    "CYPJ": 15.0,
    "CYRJ": 16.0,
    "CYTJ": 17.0,
}

# 嚴格對齊 predict.py 之塗佈機台 (Coater Number) 對應表 (3 種)
COATER_MAPPING = {
    "0": 0.0,
    "1": 1.0,
    "2": 2.0,
}

# 嚴格對齊 predict.py 之 27 個模型輸入特徵排列順序
MODEL_FEATURES_ORDER = [
    "Z profile-1",
    "Z profile-2",
    "Z profile-3",
    "Z profile-4",
    "Z profile-5",
    "OP-DR",
    "Slope",
    "Order Width",
    "Order Thickness",
    "Crown",
    "Material",
    "Coater Number",
    "Width",
    "BR.6 Tension",
    "CENTER LINE SPEED",
    "SPM ROLL FORCE",
    "SPM ROLL FORCE WS-DS",
    "SPM ENTRY TENSION",
    "SPM DEL TENSION",
    "SPM ELONGATION",
    "SPM TOP WR DIAMETER",
    "SPM BOT WR DIAMETER",
    "TL TENSION",
    "TL ELONGATION",
    "TL NO.3 ROLL INTERMESH",
    "TL NO.5 ROLL NTERMESH",
    "TL NO.9 ROLL INTERMESH",
]

GROUPS = [
    "All_Single_Group",
    "CQ_Thin_Group",
    "CQ_Thick_Coater01",
    "CQ_Thick_Coater2",
    "CF_Group",
    "Other_Group",
]


def detect_device(requested: str) -> str:
    """Resolve 'auto', 'cuda', or 'cpu' based on local NVIDIA GPU availability."""
    if requested == "cpu":
        return "cpu"
    try:
        res = subprocess.run(["nvidia-smi"], capture_output=True, text=True)
        has_gpu = res.returncode == 0
    except FileNotFoundError:
        has_gpu = False

    if requested == "cuda" and not has_gpu:
        print("⚠️ 指定使用 cuda 但未偵測到可用 GPU，自動改用 cpu。")
        return "cpu"
    return "cuda" if has_gpu else "cpu"


def resolve_data_path(data_path: str) -> str:
    """Auto-switch to nested 'data' folder if top-level has no YYYYMMDD directories."""
    if not os.path.isdir(data_path):
        raise FileNotFoundError(f"找不到資料目錄：{data_path}")

    has_ym_dirs = any(
        os.path.isdir(os.path.join(data_path, e)) and len(e) >= 6 and e[:6].isdigit()
        for e in os.listdir(data_path)
    )
    if not has_ym_dirs and os.path.isdir(os.path.join(data_path, "data")):
        nested = os.path.join(data_path, "data")
        print(f"ℹ️ 自動切換至子目錄：{nested}")
        return nested
    return data_path


def resolve_title_path(title_path: str) -> str:
    """Fallback to local repo title.txt if specified path does not exist."""
    if os.path.isfile(title_path):
        return title_path
    repo_title = os.path.join(BASE_DIR, "title.txt")
    if os.path.isfile(repo_title):
        print(f"ℹ️ 未找到 {title_path}，改用專案內欄位檔：{repo_title}")
        return repo_title
    raise FileNotFoundError(f"找不到欄位定義檔：{title_path}")


def normalize_column_names(col_names: list[str]) -> list[str]:
    """Ensure column spelling matches predict.py (TL NO.5 ROLL NTERMESH)."""
    return [
        "TL NO.5 ROLL NTERMESH" if c.strip() == "TL NO.5 ROLL INTERMESH" else c.strip()
        for c in col_names
    ]


def _read_single_csv(filename: str, col_names: list[str]) -> pd.DataFrame | None:
    """Read a single CSV, filter out L1 info files and CENTER LINE SPEED < 3000."""
    # 剔除 L1 info 開頭的檔案（對齊 04_1CGL_Colab_Trainin_02.ipynb Cell 7）
    if os.path.basename(filename).startswith("L1 info"):
        return None

    try:
        df = pd.read_csv(filename, header=None)
        if df.empty:
            return None
        if df.shape[1] != len(col_names):
            raise ValueError(
                f"欄位數不符：CSV 有 {df.shape[1]} 欄，但 title 檔有 {len(col_names)} 欄"
            )

        df.columns = col_names
        df = df.drop(columns=DROP_COLUMNS, errors="ignore")
        df = df.dropna(how="all")
        if df.empty:
            return None

        for col in df.columns:
            if col in CAT_FEATURES:
                df[col] = df[col].astype(str).str.strip()
            else:
                df[col] = pd.to_numeric(df[col], errors="coerce").astype(np.float32)

        # 剔除 CENTER LINE SPEED < 3000 的異常資料（對齊 04_1CGL_Colab_Trainin_02.ipynb Cell 8）
        if "CENTER LINE SPEED" in df.columns:
            df = df[df["CENTER LINE SPEED"] >= 3000]
        if df.empty:
            return None

        if TARGET in df.columns:
            df = df.dropna(subset=[TARGET])
        return df if not df.empty else None
    except Exception as exc:
        print(f"略過損壞或無法讀取檔案 {filename}: {exc}")
        return None


def assign_groups(df: pd.DataFrame) -> pd.Series:
    """Assign 1CGL production groups based on Material, Order Thickness, and Coater Number."""
    mat = df["Material"].astype(str).str.strip()
    thick = df["Order Thickness"]
    coater = pd.to_numeric(df["Coater Number"], errors="coerce")

    group = pd.Series("Other_Group", index=df.index, dtype="object")
    group.loc[mat.str.startswith("CF", na=False)] = "CF_Group"

    cq_mask = mat.str.startswith("CQ", na=False)
    group.loc[cq_mask & (thick < 600)] = "CQ_Thin_Group"
    group.loc[cq_mask & (thick >= 600) & coater.isin([0, 1])] = "CQ_Thick_Coater01"
    group.loc[cq_mask & (thick >= 600) & (coater == 2)] = "CQ_Thick_Coater2"
    return group


def encode_categoricals_aligned(df: pd.DataFrame) -> pd.DataFrame:
    """Encode Material and Coater Number using exact mappings from predict.py."""
    if "Material" in df.columns:
        mat_clean = df["Material"].astype(str).str.strip()
        unknown_mats = sorted(set(mat_clean.unique()) - set(MATERIAL_MAPPING.keys()))
        if unknown_mats:
            print(f"⚠️ 偵測到未定義於 MATERIAL_MAPPING 的鋼種（將依 predict.py 規則映射為 0.0）：{unknown_mats}")
        df["Material"] = mat_clean.map(MATERIAL_MAPPING).fillna(0.0).astype(np.float32)

    if "Coater Number" in df.columns:
        # 處理如 '0.0' -> '0' 之格式差異
        coater_clean = (
            df["Coater Number"]
            .astype(str)
            .str.strip()
            .str.replace(r"\.0$", "", regex=True)
        )
        unknown_coaters = sorted(set(coater_clean.unique()) - set(COATER_MAPPING.keys()))
        if unknown_coaters:
            print(f"⚠️ 偵測到未定義於 COATER_MAPPING 的塗佈機台（將依 predict.py 規則映射為 0.0）：{unknown_coaters}")
        df["Coater Number"] = coater_clean.map(COATER_MAPPING).fillna(0.0).astype(np.float32)

    return df


def get_monthly_folders(
    path: str, selected_months: list[str] | None = None
) -> dict[str, list[str]]:
    """Group YYYYMMDD subfolders by YYYYMM month prefix in chronological order."""
    month_map: dict[str, list[str]] = {}
    for entry in sorted(os.listdir(path)):
        full_dir = os.path.join(path, entry)
        if os.path.isdir(full_dir) and len(entry) >= 6 and entry[:6].isdigit():
            ym = entry[:6]
            if selected_months and ym not in selected_months:
                continue
            month_map.setdefault(ym, []).append(full_dir)
    return month_map


def load_month_data(
    date_dirs: list[str],
    col_names: list[str],
    max_workers: int = 4,
) -> tuple[pd.DataFrame, int]:
    """Load all valid CSV files belonging to a single month's YYYYMMDD folders."""
    month_files: list[str] = []
    for d in date_dirs:
        month_files.extend(sorted(glob.glob(os.path.join(d, "*.csv"))))

    if not month_files:
        return pd.DataFrame(), 0

    df_list: list[pd.DataFrame] = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(_read_single_csv, f, col_names) for f in month_files]
        for future in as_completed(futures):
            df = future.result()
            if df is not None and not df.empty:
                df_list.append(df)

    if not df_list:
        return pd.DataFrame(), len(month_files)

    month_df = pd.concat(df_list, axis=0, ignore_index=True)
    del df_list
    gc.collect()
    return month_df, len(month_files)


def plot_residuals_grid(
    eval_results: dict[str, dict], output_dir: str, show_plot: bool
) -> str:
    """Plot a 2x3 residual distribution grid for all 6 models."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes = axes.flatten()

    for idx, grp in enumerate(GROUPS):
        ax = axes[idx]
        res = eval_results.get(grp)
        if res is None:
            ax.set_title(f"{grp} (No Data)")
            ax.axis("off")
            continue

        residuals = res["residuals"]
        q_low, q_high = np.percentile(residuals, [0.5, 99.5])
        clipped = residuals[(residuals >= q_low) & (residuals <= q_high)]

        color = "#455A64" if grp == "All_Single_Group" else "#1E88E5"
        ax.hist(clipped, bins=60, color=color, alpha=0.85, edgecolor="white", linewidth=0.3)
        ax.axvline(0.0, color="#D32F2F", linestyle="--", linewidth=1.3)
        ax.set_title(
            f"{grp}\nR²={res['R2']:.4f} | MAE={res['MAE']:.1f} | RMSE={res['RMSE']:.1f}",
            fontsize=10.5,
            fontweight="bold",
        )
        ax.set_xlabel("Residual (Actual - Predicted)")
        ax.set_ylabel("Count")
        ax.grid(axis="y", linestyle=":", alpha=0.4)

    fig.suptitle(
        f"1CGL {TARGET} Residual Distributions (27 Features Aligned with predict.py)",
        fontsize=14,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout()
    out_path = os.path.join(output_dir, "SPM_BENDER_FORCE_residuals_grid.png")
    plt.savefig(out_path, dpi=150)
    if show_plot:
        plt.show()
    plt.close()
    return out_path


def plot_actual_vs_pred_grid(
    eval_results: dict[str, dict], output_dir: str, show_plot: bool
) -> str:
    """Plot a 2x3 Actual vs Predicted scatter grid for all 6 models."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes = axes.flatten()
    rng = np.random.default_rng(42)

    for idx, grp in enumerate(GROUPS):
        ax = axes[idx]
        res = eval_results.get(grp)
        if res is None:
            ax.set_title(f"{grp} (No Data)")
            ax.axis("off")
            continue

        y_true = res["y_test"]
        y_pred = res["y_pred"]
        if len(y_true) > 20_000:
            sel = rng.choice(len(y_true), size=20_000, replace=False)
            y_t_plot, y_p_plot = y_true[sel], y_pred[sel]
        else:
            y_t_plot, y_p_plot = y_true, y_pred

        err = np.abs(y_t_plot - y_p_plot)
        sc = ax.scatter(y_t_plot, y_p_plot, c=err, cmap="viridis", s=4, alpha=0.35)
        lims = [
            min(float(y_t_plot.min()), float(y_p_plot.min())),
            max(float(y_t_plot.max()), float(y_p_plot.max())),
        ]
        ax.plot(lims, lims, "r--", linewidth=1.2)
        ax.set_title(
            f"{grp}\nR²={res['R2']:.4f} | RMSE={res['RMSE']:.1f}",
            fontsize=10.5,
            fontweight="bold",
        )
        ax.set_xlabel("Actual SPM BENDER FORCE")
        ax.set_ylabel("Predicted SPM BENDER FORCE")
        plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(
        f"1CGL {TARGET} Actual vs Predicted (27 Features Aligned with predict.py)",
        fontsize=14,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout()
    out_path = os.path.join(output_dir, "SPM_BENDER_FORCE_actual_vs_pred_grid.png")
    plt.savefig(out_path, dpi=150)
    if show_plot:
        plt.show()
    plt.close()
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="1CGL SPM BENDER FORCE 模型訓練程式（對齊 04_1CGL_Colab_Trainin_02.ipynb 與 predict.py 27 特徵規格）"
    )
    parser.add_argument("--data-path", default=DEFAULT_DATA_PATH, help="輸入 CSV 資料根目錄")
    parser.add_argument("--title-path", default=DEFAULT_TITLE_PATH, help="欄位名稱檔路徑")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR, help="輸出模型、指標與圖表資料夾")
    parser.add_argument(
        "--groups",
        nargs="+",
        choices=GROUPS,
        default=GROUPS,
        help="指定要訓練的模組名稱（預設全數 6 個模組）",
    )
    parser.add_argument(
        "--shuffle-batches",
        type=int,
        default=1,
        help="將全量訓練集打散後分成 N 批進行增量訓練（預設 1 表示單批全量訓練）",
    )
    parser.add_argument(
        "--months", nargs="*", default=None, help="指定要載入的月份 (例如 202609 202610)，預設全數月份"
    )
    parser.add_argument(
        "--n-estimators", type=int, default=3000, help="XGBoost 每批最大樹數量 (預設 3000)"
    )
    parser.add_argument(
        "--learning-rate", type=float, default=0.02, help="XGBoost 學習率 (預設 0.02)"
    )
    parser.add_argument(
        "--max-depth", type=int, default=10, help="XGBoost 最大樹深 (預設 10)"
    )
    parser.add_argument(
        "--early-stopping-rounds", type=int, default=50, help="Early stopping 回合數 (預設 50)"
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="XGBoost 運算裝置 (auto / cpu / cuda，預設 auto 自動偵測 GPU)",
    )
    parser.add_argument(
        "--max-workers", type=int, default=4, help="讀取 CSV 執行緒數 (預設 4，避免 Google Drive 併發錯誤)"
    )
    parser.add_argument(
        "--save-predictions",
        action="store_true",
        help="是否匯出各群組測試集之 *_predictions_with_features.csv（供離群值分析）",
    )
    parser.add_argument("--show", action="store_true", help="執行時顯示互動式圖表視窗")
    args = parser.parse_args()

    if not args.show:
        matplotlib.use("Agg")

    data_path = resolve_data_path(args.data_path)
    title_path = resolve_title_path(args.title_path)
    device = detect_device(args.device)

    os.makedirs(args.output_dir, exist_ok=True)
    model_dir = os.path.join(args.output_dir, "models")
    os.makedirs(model_dir, exist_ok=True)

    raw_columns = pd.read_csv(title_path, sep="\t").columns.tolist()
    columns_names = normalize_column_names(raw_columns)

    missing_features = [c for c in MODEL_FEATURES_ORDER if c not in columns_names]
    if missing_features:
        raise ValueError(f"欄位定義檔缺少 predict.py 所需特徵：{missing_features}")

    print("=" * 60)
    print(f"資料目錄：{data_path}")
    print(f"欄位檔案：{title_path}（共 {len(columns_names)} 欄）")
    print(f"輸出目錄：{args.output_dir}")
    print(f"剔除欄位：{DROP_COLUMNS}")
    print(f"過濾條件：略過 'L1 info*' 檔案、剔除 CENTER LINE SPEED < 3000")
    print(f"輸入特徵：嚴格對齊 predict.py 之 {len(MODEL_FEATURES_ORDER)} 項特徵與編碼對照表")
    print(
        f"訓練設定：device={device} | shuffle_batches={args.shuffle_batches} | "
        f"n_estimators={args.n_estimators}, lr={args.learning_rate}, "
        f"max_depth={args.max_depth}, early_stopping={args.early_stopping_rounds}"
    )
    print("=" * 60)

    month_map = get_monthly_folders(data_path, args.months)
    if not month_map:
        raise RuntimeError(f"在 {data_path} 找不到符合 YYYYMMDD 格式的月份資料夾。")

    months_list = list(month_map.keys())
    print(f"偵測到 {len(months_list)} 個月份：{months_list[0]} 至 {months_list[-1]}")

    month_dfs: list[pd.DataFrame] = []
    for month_idx, ym in enumerate(months_list, start=1):
        date_dirs = month_map[ym]
        batch_df, file_count = load_month_data(
            date_dirs, columns_names, max_workers=args.max_workers
        )
        if batch_df.empty:
            print(f"  [Month {ym} ({month_idx}/{len(months_list)})] 無有效資料，略過。")
            continue
        print(
            f"  載入 [Month {ym} ({month_idx}/{len(months_list)})] "
            f"掃描檔案: {file_count} | 有效筆數: {len(batch_df):,}"
        )
        month_dfs.append(batch_df)

    if not month_dfs:
        raise RuntimeError("所有月份皆無有效資料，請檢查來源檔案與過濾條件。")

    full_df = pd.concat(month_dfs, axis=0, ignore_index=True)
    del month_dfs
    gc.collect()

    print(f"\n全量資料合併完成：共 {len(full_df):,} 筆")

    # 先分群（使用原始 Material 與 Coater Number），再依 predict.py 對照表編碼
    full_df["_Group"] = assign_groups(full_df)
    full_df = encode_categoricals_aligned(full_df)

    # 嚴格依 predict.py 的 27 個特徵順序排列
    feature_cols = list(MODEL_FEATURES_ORDER)

    eval_results: dict[str, dict] = {}
    metrics_rows: list[dict] = []

    print(f"\n=== 開始訓練 {len(args.groups)} 個模組 (shuffle_batches={args.shuffle_batches}) ===")
    for grp in args.groups:
        sub_df = full_df if grp == "All_Single_Group" else full_df[full_df["_Group"] == grp]
        if len(sub_df) < 50:
            print(f"[{grp}] 資料不足 ({len(sub_df)} 筆)，略過。")
            continue

        X = sub_df[feature_cols]
        y = sub_df[TARGET]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        print(f"\n--- 訓練 [{grp}] (Train={len(X_train):,}, Test={len(X_test):,}) ---")
        n_batches = max(1, args.shuffle_batches)
        if n_batches == 1:
            model = xgb.XGBRegressor(
                n_estimators=args.n_estimators,
                learning_rate=args.learning_rate,
                max_depth=args.max_depth,
                tree_method="hist",
                device=device,
                early_stopping_rounds=args.early_stopping_rounds,
                n_jobs=-1,
                random_state=42,
            )
            model.fit(
                X_train,
                y_train,
                eval_set=[(X_test, y_test)],
                verbose=200,
            )
        else:
            perm = np.random.default_rng(42).permutation(len(X_train))
            chunks = np.array_split(perm, n_batches)
            model = None
            for b_idx, idx_chunk in enumerate(chunks, start=1):
                print(f"  -> [Shuffle Batch {b_idx}/{n_batches}] 筆數: {len(idx_chunk):,}")
                prev_booster = model.get_booster() if model is not None else None
                model = xgb.XGBRegressor(
                    n_estimators=args.n_estimators,
                    learning_rate=args.learning_rate,
                    max_depth=args.max_depth,
                    tree_method="hist",
                    device=device,
                    early_stopping_rounds=args.early_stopping_rounds,
                    n_jobs=-1,
                    random_state=42 + b_idx,
                )
                model.fit(
                    X_train.iloc[idx_chunk],
                    y_train.iloc[idx_chunk],
                    eval_set=[(X_test, y_test)],
                    verbose=200,
                    xgb_model=prev_booster,
                )

        y_pred = model.predict(X_test)
        y_test_np = y_test.to_numpy()
        r2 = float(r2_score(y_test_np, y_pred))
        mae = float(mean_absolute_error(y_test_np, y_pred))
        rmse = float(np.sqrt(mean_squared_error(y_test_np, y_pred)))
        residuals = y_test_np - y_pred
        best_iter = getattr(model, "best_iteration", args.n_estimators)

        eval_results[grp] = {
            "R2": r2,
            "MAE": mae,
            "RMSE": rmse,
            "y_test": y_test_np,
            "y_pred": y_pred,
            "residuals": residuals,
        }

        model_path = os.path.join(model_dir, f"{grp}_spm_bender_force.json")
        model.save_model(model_path)

        # 同步複製 All_Single_Group 模型至 OUTPUT_DIR 根目錄，方便 predict.py 直接讀取
        if grp == "All_Single_Group":
            root_model_path = os.path.join(args.output_dir, f"{grp}_spm_bender_force.json")
            shutil.copy2(model_path, root_model_path)

        if args.save_predictions:
            pred_df = X_test.copy()
            pred_df["Actual"] = y_test_np
            pred_df["Predicted"] = y_pred
            pred_df["Residual"] = residuals
            pred_csv = os.path.join(args.output_dir, f"{grp}_predictions_with_features.csv")
            pred_df.to_csv(pred_csv, index=False, encoding="utf-8-sig")
            del pred_df

        metrics_rows.append(
            {
                "Group": grp,
                "Train_Rows": len(X_train),
                "Test_Rows": len(X_test),
                "Feature_Count": len(feature_cols),
                "Best_Iteration": best_iter,
                "R2": round(r2, 6),
                "MAE": round(mae, 4),
                "RMSE": round(rmse, 4),
                "Model_Path": model_path,
            }
        )
        print(
            f"==> [{grp:18s}] BestIter={best_iter:4d} | R2={r2:.4f} | MAE={mae:.2f} | RMSE={rmse:.2f}"
        )

        del sub_df, X, y, X_train, X_test, y_train, y_test
        gc.collect()

    metrics_df = pd.DataFrame(metrics_rows)
    metrics_csv = os.path.join(args.output_dir, "SPM_BENDER_FORCE_metrics_comparison.csv")
    metrics_df.to_csv(metrics_csv, index=False, encoding="utf-8-sig")

    res_png = plot_residuals_grid(eval_results, args.output_dir, args.show)
    scatter_png = plot_actual_vs_pred_grid(eval_results, args.output_dir, args.show)

    print("\n=== 6 模組最終對照表 ===")
    print(
        metrics_df[
            ["Group", "Train_Rows", "Test_Rows", "Feature_Count", "Best_Iteration", "R2", "MAE", "RMSE"]
        ].to_string(index=False)
    )
    print(f"\n已儲存評估報表與圖表:\n- {metrics_csv}\n- {res_png}\n- {scatter_png}")


if __name__ == "__main__":
    main()
