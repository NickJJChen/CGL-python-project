#@title 🛠️ 提供給系統商的預測模組 (內建自動篩減、字串轉譯、與新值安全防護機制)
import os
import numpy as np
import xgboost as xgb

# 1. 宣告全域模型變數，避免每次呼叫都重新讀取 JSON，提高預測效率
_model = None

# 2. 100% 嚴格校正的真實鋼種 (Material) 對應表 (18 種)
MATERIAL_MAPPING = {
    'CF1J': 0.0, 'CF2J': 1.0, 'CF3J': 2.0, 'CF4J': 3.0, 
    'CPDJ': 4.0, 'CPFJ': 5.0, 'CQ1J': 6.0, 'CQSJ': 7.0, 
    'CREJ': 8.0, 'CRGJ': 9.0, 'CRKJ': 10.0, 'CSDJ': 11.0, 
    'CSGJ': 12.0, 'CWFJ': 13.0, 'CWHJ': 14.0, 'CYPJ': 15.0, 
    'CYRJ': 16.0, 'CYTJ': 17.0
}

# 3. 真實塗佈機台 (Coater Number) 對應表 (3 種)
COATER_MAPPING = {
    '0': 0.0,
    '1': 1.0,
    '2': 2.0
}

# 4. 模型所需的 27 個特徵排列順序（嚴格對齊，排除 Time, Length, Line Speed 與 SPM BENDER FORCE）
MODEL_FEATURES_ORDER = [
    'Z profile-1', 'Z profile-2', 'Z profile-3', 'Z profile-4', 'Z profile-5',
    'OP-DR', 'Slope', 'Order Width', 'Order Thickness', 'Crown',
    'Material', 'Coater Number', 'Width', 'BR.6 Tension', 'CENTER LINE SPEED',
    'SPM ROLL FORCE', 'SPM ROLL FORCE WS-DS', 'SPM ENTRY TENSION', 'SPM DEL TENSION',
    'SPM ELONGATION', 'SPM TOP WR DIAMETER', 'SPM BOT WR DIAMETER', 'TL TENSION',
    'TL ELONGATION', 'TL NO.3 ROLL INTERMESH', 'TL NO.5 ROLL NTERMESH', 'TL NO.9 ROLL INTERMESH'
]

def load_model_if_needed(model_path="C:/Users/User/Desktop/01 python test/06 1CGL/All_Single_Group_spm_bender_force.json"):
    """
    載入 XGBoost 預測模型（請引導系統商將路徑配置為機台本機之絕對路徑）
    """
    global _model
    if _model is None:
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"找不到模型檔案，請確認路徑：{model_path}")
        _model = xgb.XGBRegressor()
        _model.load_model(model_path)
        print("✅ XGBoost 預測模型載入成功！")

def preprocess_and_convert(raw_31_features_dict):
    """
    前處理函數：自 31 欄中自動剔除不必要參數，進行字串去空白與安全轉譯。
    """
    processed_vector = []
    
    for col in MODEL_FEATURES_ORDER:
        if col not in raw_31_features_dict:
            raise ValueError(f"❌ 傳入的字典中缺少必要特徵欄位: {col}")
            
        raw_value = raw_31_features_dict[col]
        
        # A. 處理 Material (鋼種字串)
        if col == 'Material':
            clean_str = str(raw_value).strip() if raw_value is not None else ""
            # 若在對照表內無對應參數，則一律先以 0.0 代入
            mapped_val = MATERIAL_MAPPING.get(clean_str, 0.0)
            processed_vector.append(mapped_val)
            
        # B. 處理 Coater Number (塗佈機字串)
        elif col == 'Coater Number':
            clean_str = str(raw_value).strip() if raw_value is not None else ""
            # 若在對照表內無對應參數，則一律先以 0.0 代入
            mapped_val = COATER_MAPPING.get(clean_str, 0.0)
            processed_vector.append(mapped_val)
            
        # C. 處理其餘 25 個數值型特徵
        else:
            try:
                processed_vector.append(float(raw_value))
            except (ValueError, TypeError):
                # 若數值型出現空值或無法轉成 Float，以安全防護值 0.0 帶入
                processed_vector.append(0.0)
                
    return processed_vector

def predict_spm_bender_force(raw_31_features_dict, model_path="All_Single_Group_spm_bender_force.json"):
    """
    主進入點函數 (供 LabVIEW Python Node 直接呼叫使用)
    
    參數:
    raw_31_features_dict (dict): 包含現場讀取之 31 個完整原始欄位（含 Time、Material 等字串）。
    
    回傳:
    float: 模型預測出的 SPM BENDER FORCE 數值。
    """
    try:
        # 確保模型已就緒
        load_model_if_needed(model_path)
        
        # 執行篩減（自動排除 Time, Length, Line Speed 等不合用特徵）與類別字串轉換
        final_27_features = preprocess_and_convert(raw_31_features_dict)
        
        # 轉為 XGBoost 輸入形狀 (1, 27)
        input_data = np.array(final_27_features, dtype=np.float32).reshape(1, -1)
        
        # 進行模型推理
        prediction = _model.predict(input_data)
        return float(prediction[0])
        
    except Exception as e:
        print(f"❌ 預測執行期間錯誤: {str(e)}")
        return -9999.0  # 傳回錯誤標記值