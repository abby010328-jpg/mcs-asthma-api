import os
import json
import joblib
import numpy as np
import pandas as pd
from typing import Optional
from google import genai
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

app = FastAPI(title="兒童氣喘 MCS 2年新發風險預測 API (含 AI衛教)", version="2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def home():
    return {"status": "OK", "message": "兒童氣喘 MCS 預測 API (含 AI 衛教) 運作中！"}

# 載入 MCS 模型與特徵設定
xgb_3to5 = joblib.load("xgb_3to5.joblib")
xgb_5to7 = joblib.load("xgb_5to7.joblib")

with open("meta_3to5.json", "r", encoding="utf-8") as f:
    meta_3to5 = json.load(f)
with open("meta_5to7.json", "r", encoding="utf-8") as f:
    meta_5to7 = json.load(f)

gemini_key = os.environ.get("GEMINI_API_KEY")
gemini_client = genai.Client(api_key=gemini_key) if gemini_key else None

def bool_to_float(val: Optional[bool]) -> float:
    if val is True:
        return 1.0
    if val is False:
        return 0.0
    return np.nan

def generate_mcs_ai_explanation(age, sex_label, bmi, risk_percent, risk_level, model_label, baseline_pct, active_factors):
    if not gemini_client:
        return "（尚未設定 GEMINI_API_KEY，僅顯示模型風險分數與分級。）"

    factors_text = "、".join(active_factors) if active_factors else "目前未勾選額外陽性風險因子"

    prompt = f"""
你是一位親切、專業的台灣兒科氣喘衛教助理。請根據以下「未來 2 年新發氣喘追蹤模型 (MCS)」的評估結果，用淺顯易懂的繁體中文向家長說明（字數約 180~250 字，條列重點，語氣溫和勿過度恐嚇）：

【兒童資料與評估結果】
- 年齡：{age} 歲 / 性別：{sex_label} / BMI：{bmi}
- 採用模型：{model_label}
- 預測未來 2 年新發氣喘真實風險：{risk_percent}%（風險等級：{risk_level}）
- 同年齡兒童一般基礎發生率：{baseline_pct}%
- 已確認出現的風險因子：{factors_text}

【請輸出內容】
1. 解釋 {risk_percent}% 與同年齡一般基礎值（{baseline_pct}%）相比代表什麼意義（不可更改模型算出的數字）。
2. 針對上述已確認的風險因子說明影響（若有未填寫項目屬正常篩檢情境，無須臆測未填項目）。
3. 給予 2 點具體可行的日常照護或後續觀察建議。
4. 結尾附上一句簡短提醒：本評估僅供健康篩檢參考，不能取代專業醫師診斷。
"""
    try:
        response = gemini_client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
        )
        return (response.text or "").strip() or f"未來 2 年新發氣喘預測風險為 {risk_percent}%（{risk_level}）。"
    except Exception:
        return f"目前評估為「{risk_level}」（未來 2 年新發氣喘風險 {risk_percent}%），建議持續觀察兒童呼吸道變化並視需要諮詢小兒科醫師。（AI 詳細文字解說暫時忙碌中）"

class MCSPatientInput(BaseModel):
    age: float = Field(..., ge=0, le=120)
    sex: str
    height_cm: float = Field(..., gt=0)
    weight_kg: float = Field(..., gt=0)

    smoke_exposure: Optional[bool] = None
    allergic_rhinitis: Optional[bool] = None
    atopic_dermatitis: Optional[bool] = None
    family_asthma: Optional[bool] = None
    family_severe_allergy: Optional[bool] = None
    pet_exposure: Optional[bool] = None
    dust_mite_exposure: Optional[bool] = None

    wheezing: Optional[bool] = None
    wheeze_ever: Optional[bool] = None
    night_disturb: Optional[bool] = None
    limits_speech: Optional[bool] = None
    birth_weight_kg: Optional[float] = None
    preterm: Optional[bool] = None

@app.post("/predict")
def predict_mcs_risk(data: MCSPatientInput):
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

    bmi = round(data.weight_kg / ((data.height_cm / 100.0) ** 2), 1)
    sex_str = data.sex.strip().lower()
    if sex_str in ["male", "m", "男", "1"]:
        sex_male = 1.0
        sex_label = "男"
    elif sex_str in ["female", "f", "女", "0"]:
        sex_male = 0.0
        sex_label = "女"
    else:
        sex_male = np.nan
        sex_label = "未指定"

    row[f"{p}age_years"] = float(data.age)
    row[f"{p}height_cm"] = float(data.height_cm)
    row[f"{p}weight_kg"] = float(data.weight_kg)
    row[f"{p}bmi"] = float(bmi)
    row["sex_male"] = sex_male

    if data.birth_weight_kg is not None:
        row["birth_weight_kg"] = float(data.birth_weight_kg)
    row["preterm"] = bool_to_float(data.preterm)

    if data.allergic_rhinitis is True or data.atopic_dermatitis is True:
        row[f"{p}eczema_or_hayfever"] = 1.0
    elif data.allergic_rhinitis is False and data.atopic_dermatitis is False:
        row[f"{p}eczema_or_hayfever"] = 0.0

    if p == "s3_":
        row["s3_hayfever"] = bool_to_float(data.allergic_rhinitis)
        row["s3_eczema"] = bool_to_float(data.atopic_dermatitis)

    row[f"{p}wheeze_12m"] = bool_to_float(data.wheezing)
    if data.wheezing is True:
        row[f"{p}wheeze_ever"] = 1.0
    else:
        row[f"{p}wheeze_ever"] = bool_to_float(data.wheeze_ever)

    if p == "s3_" and data.wheezing is False:
        row["s3_wheeze_attacks_lvl"] = 0.0

    row[f"{p}wheeze_sleep_disturb"] = bool_to_float(data.night_disturb)
    row[f"{p}wheeze_limits_speech"] = bool_to_float(data.limits_speech)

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
    baseline_pct = round(meta["test_prevalence"] * 100, 1)

    if risk_percent >= 15.0:
        risk_level = "高風險"
    elif risk_percent >= 7.0:
        risk_level = "中度風險"
    else:
        risk_level = "正常"

    active_factors = []
    if data.smoke_exposure is True: active_factors.append("二手菸/三手菸暴露")
    if data.allergic_rhinitis is True: active_factors.append("過敏性鼻炎")
    if data.atopic_dermatitis is True: active_factors.append("異位性皮膚炎/濕疹")
    if data.family_asthma is True: active_factors.append("直系親屬有氣喘史")
    if data.family_severe_allergy is True: active_factors.append("直系親屬有過敏病史")
    if data.pet_exposure is True: active_factors.append("家中有寵物接觸")
    if data.dust_mite_exposure is True: active_factors.append("居家潮濕/塵蟎暴露")
    if data.wheezing is True: active_factors.append("近12個月有呼吸喘鳴聲")
    if data.wheeze_ever is True and data.wheezing is not True: active_factors.append("過去曾有呼吸喘鳴聲")
    if data.night_disturb is True: active_factors.append("夜間喘鳴/咳嗽影響睡眠")
    if data.limits_speech is True: active_factors.append("喘鳴嚴重影響說話")
    if data.preterm is True: active_factors.append("早產病史")
    if data.birth_weight_kg is not None and data.birth_weight_kg < 2.5:
        active_factors.append(f"低出生體重 ({data.birth_weight_kg} kg)")

    ai_explanation = generate_mcs_ai_explanation(
        data.age, sex_label, bmi, risk_percent, risk_level,
        model_label, baseline_pct, active_factors
    )

    return {
        "risk_percent": risk_percent,
        "risk_level": risk_level,
        "model_used": model_label,
        "bmi": bmi,
        "baseline_prevalence_percent": baseline_pct,
        "ai_explanation": ai_explanation
    }
