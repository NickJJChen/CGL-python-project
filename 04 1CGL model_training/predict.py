import xgboost as xgb
import numpy as np
import os

# 1. 建立一個全域變數來儲存模型，避免每次預測都重新載入檔案，增加延遲
_model = None

def load_model_if_needed():
    global _model
    if _model is None:
        # 請將這裡替換成實際模型檔案的路徑 (最好是絕對路徑)
        model_path = "C:/path/to/your/model/All_Single_Group_spm_bender_force.json"
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"找不到模型檔案：{model_path}")
        
        # 載入 XGBoost 模型
        _model = xgb.XGBRegressor()
        _model.load_model(model_path)
        print("模型載入成功！")

def predict_spm_bender_force(features_list):
    """
    LabVIEW Python Node 會呼叫這個函數
    
    參數:
    features_list (list): 由 LabVIEW 傳遞過來的 1D Array，包含所有特徵數值
                          例如: [Order_Width, Thickness, Crown, Line_Speed, ...]
                          請注意：特徵的「順序」與「數量」必須與訓練時完全一致！
    
    回傳:
    float: 預測的 SPM BENDER FORCE 數值
    """
    try:
        # 確保模型已載入
        load_model_if_needed()
        
        # 2. 將 LabVIEW 傳來的 List 轉換為 numpy array
        # XGBoost 預期輸入的 shape 是 (n_samples, n_features)，因此需要 reshape(1, -1)
        input_data = np.array(features_list, dtype=np.float32).reshape(1, -1)
        
        # 3. 執行預測
        prediction = _model.predict(input_data)
        
        # 4. 回傳預測結果 (轉回標準 float)
        return float(prediction[0])
        
    except Exception as e:
        # 如果有錯誤，可以在這裡處理或回傳特定錯誤碼給 LabVIEW
        return -9999.0 # 錯誤代碼範例

# ==========================================
# 測試區塊 (LabVIEW 呼叫時不會執行這裡)
# ==========================================
if __name__ == "__main__":
    # 模擬從機台讀取到的 24 個特徵數值 (請依照實際欄位數填寫)
    # 這裡的數值僅為示意，請確保長度與訓練集特徵數量 (len(X.columns)) 相同
    dummy_features = [1200.0, 1.2, 5.0, 80.0, 20.0, 10.0, 1000.0, 0.5, 0.1, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10]
    
    # 補齊特徵長度以符合您的 24 或 25 個輸入特徵 (依照您之前 print 出的 columns 為準)
    # 假設需要 24 個特徵
    # result = predict_spm_bender_force(dummy_features)
    # print(f"測試預測結果 SPM BENDER FORCE = {result:.2f}")
    print("提供給 LabVIEW 的預測腳本已準備就緒。")