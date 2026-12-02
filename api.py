import json
import joblib
import numpy as np
import pandas as pd
from typing import Optional
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

app = FastAPI(title="兒童氣喘 MCS 2年新發風險預測 API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def home():
    return {"status": "OK", "message": "兒童氣喘 MCS 預測 API 運作中！"}

# 載入 MCS 雙年齡模型與特徵設定
xgb_3to5 = joblib.load("xgb_3to5.joblib")
xgb_5to7 = joblib.load("xgb_5to7.joblib")

with open("meta_3to5.json", "r", encoding="utf-8") as f:
    meta_3to5 = json.load(f)
with open("meta_5to7.json", "r", encoding="utf-8") as f:
    meta_5to7 = json.load(f)

def bool_to_float(val: Optional[bool]) -> float:
    if val is True:
        return 1.0
    if val is False:
        return 0.0
    return np.nan

class MCSPatientInput(BaseModel):
    # 【必填基本資料】
    age: float = Field(..., ge=0, le=120, description="年齡(歲)")
    sex: str = Field(..., description="性別 ('male'/'female' 或 '男'/'女')")
    height_cm: float = Field(..., gt=0, description="身高(cm)")
    weight_kg: float = Field(..., gt=0, description="體重(kg)")

    # 【選填項目】(全部允許 null 空值！沒資料就不必填)
    smoke_exposure: Optional[bool] = None         # 二手菸/三手菸暴露
    allergic_rhinitis: Optional[bool] = None      # 過敏性鼻炎
    atopic_dermatitis: Optional[bool] = None      # 異位性皮膚炎/濕疹
    family_asthma: Optional[bool] = None          # 直系親屬有氣喘
    family_severe_allergy: Optional[bool] = None  # 直系親屬有嚴重過敏病史
    pet_exposure: Optional[bool] = None           # 寵物接觸
    dust_mite_exposure: Optional[bool] = None     # 居家潮濕/塵蟎暴露

    # 呼吸道症狀與出生史 (選填，允許空值)
    wheezing: Optional[bool] = None               # 過去12個月呼吸喘鳴聲
    wheeze_ever: Optional[bool] = None            # 曾經有過呼吸喘鳴聲
    night_disturb: Optional[bool] = None          # 夜間喘鳴/咳嗽影響睡眠
    limits_speech: Optional[bool] = None          # 喘鳴嚴重到影響說話
    birth_weight_kg: Optional[float] = None       # 出生體重 (kg)
    preterm: Optional[bool] = None                # 是否早產

@app.post("/predict")
def predict_mcs_risk(data: MCSPatientInput):
    # 依年齡自動選擇 3to5 或 5to7 模型
    if data.age < 5.0:
        chosen_model = xgb_3to5
        meta = meta_3to5
        p = "s2_"
        model_label = "MCS 3→5歲新發氣喘模型"
    else:
        chosen_model = xgb_5to7
        meta = meta_5to7
        p = "s3_"
        model_label = "MCS 5→7歲新發氣喘模型"

    features = meta["features"]
    medians = meta["medians"]
    row = {feat: np.nan for feat in features}

    # --- 基本資料 ---
    bmi = data.weight_kg / ((data.height_cm / 100.0) ** 2)
    sex_str = data.sex.strip().lower()
    if sex_str in ["male", "m", "男", "1"]:
        sex_male = 1.0
    elif sex_str in ["female", "f", "女", "0"]:
        sex_male = 0.0
    else:
        sex_male = np.nan

    row[f"{p}age_years"] = float(data.age)
    row[f"{p}height_cm"] = float(data.height_cm)
    row[f"{p}weight_kg"] = float(data.weight_kg)
    row[f"{p}bmi"] = float(bmi)
    row["sex_male"] = sex_male

    # --- 出生史 (沒填維持 NaN) ---
    if data.birth_weight_kg is not None:
        row["birth_weight_kg"] = float(data.birth_weight_kg)
    row["preterm"] = bool_to_float(data.preterm)

    # --- 個人過敏史 ---
    if data.allergic_rhinitis is True or data.atopic_dermatitis is True:
        row[f"{p}eczema_or_hayfever"] = 1.0
    elif data.allergic_rhinitis is False and data.atopic_dermatitis is False:
        row[f"{p}eczema_or_hayfever"] = 0.0

    if p == "s3_":
        row["s3_hayfever"] = bool_to_float(data.allergic_rhinitis)
        row["s3_eczema"] = bool_to_float(data.atopic_dermatitis)

    # --- 呼吸道喘鳴症狀 ---
    row[f"{p}wheeze_12m"] = bool_to_float(data.wheezing)
    if data.wheezing is True:
        row[f"{p}wheeze_ever"] = 1.0
    else:
        row[f"{p}wheeze_ever"] = bool_to_float(data.wheeze_ever)

    if p == "s3_" and data.wheezing is False:
        row["s3_wheeze_attacks_lvl"] = 0.0

    row[f"{p}wheeze_sleep_disturb"] = bool_to_float(data.night_disturb)
    row[f"{p}wheeze_limits_speech"] = bool_to_float(data.limits_speech)

    # --- 家族遺傳史 ---
    if data.family_asthma is True:
        row["parent_asthma_any"] = 1.0
    elif data.family_asthma is False:
        row["parent_asthma_any"] = 0.0
        row["mother_asthma"] = 0.0
        row["father_asthma"] = 0.0

    if data.family_severe_allergy is True:
        row["parent_atopy_any"] = 1.0
    elif data.family_severe_allergy is False:
        for col in [
            "parent_atopy_any", "parent_hayfever_any", "parent_eczema_any",
            "mother_hayfever", "mother_eczema", "father_hayfever", "father_eczema"
        ]:
            row[col] = 0.0

    # --- 環境暴露 ---
    if data.smoke_exposure is True:
        row[f"{p}any_parent_smoker"] = 1.0
        row[f"{p}smoke_same_room"] = 1.0
    elif data.smoke_exposure is False:
        row[f"{p}any_parent_smoker"] = 0.0
        row[f"{p}smoke_same_room"] = 0.0
        row[f"{p}household_cigs_day"] = 0.0

    if data.pet_exposure is True:
        row[f"{p}pet_any"] = 1.0
        row[f"{p}pet_furry_any"] = 1.0
    elif data.pet_exposure is False:
        for col in [f"{p}pet_any", f"{p}pet_furry_any", f"{p}pet_dog", f"{p}pet_cat"]:
            row[col] = 0.0
        if "s1_pet_furry_1styr" in row:
            row["s1_pet_furry_1styr"] = 0.0

    if data.dust_mite_exposure is True:
        row[f"{p}any_damp"] = 1.0
    elif data.dust_mite_exposure is False:
        row[f"{p}any_damp"] = 0.0
        row[f"{p}damp_level"] = 0.0

    # --- 網頁未詢問的居住背景變數，使用中位數補齊 ---
    housing_bg_cols = [
        f"{p}num_rooms", f"{p}homeowner", f"{p}central_heating",
        f"{p}gas_fire", f"{p}solid_fuel_fire"
    ]
    for col in housing_bg_cols:
        if col in row and col in medians:
            row[col] = float(medians[col])

    input_df = pd.DataFrame([row])[features].astype(float)

    prob = float(chosen_model.predict_proba(input_df)[0][1])
    risk_percent = round(prob * 100, 1)

    if risk_percent >= 15.0:
        risk_level = "高風險"
    elif risk_percent >= 7.0:
        risk_level = "中度風險"
    else:
        risk_level = "正常"

    return {
        "risk_percent": risk_percent,
        "risk_level": risk_level,
        "model_used": model_label,
        "bmi": round(bmi, 1),
        "baseline_prevalence_percent": round(meta["test_prevalence"] * 100, 1)
    }