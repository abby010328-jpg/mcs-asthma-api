import io
import os
import re
import json
import time
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from typing import Optional
from google import genai
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

app = FastAPI(title="兒童氣喘 MCS 風險預測 API (單筆 + Excel批次匯入)", version="4.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def home():
    return {
        "status": "OK",
        "message": "兒童氣喘 MCS 預測 API v4.0 (支援單筆 /predict 與 Excel批次 /predict_batch) 運作中！"
    }

xgb_3to5 = joblib.load("xgb_3to5.joblib")
xgb_5to7 = joblib.load("xgb_5to7.joblib")

with open("meta_3to5.json", "r", encoding="utf-8") as f:
    meta_3to5 = json.load(f)
with open("meta_5to7.json", "r", encoding="utf-8") as f:
    meta_5to7 = json.load(f)

gemini_key = (os.environ.get("GEMINI_API_KEY") or "").strip()
gemini_client = genai.Client(api_key=gemini_key) if gemini_key else None
WORKING_MODEL = None

def bool_to_float(val: Optional[bool]) -> float:
    if val is True:
        return 1.0
    if val is False:
        return 0.0
    return np.nan

def get_xgb_contribs(xgb_clf, input_df: pd.DataFrame) -> dict:
    try:
        dmat = xgb.DMatrix(input_df)
        try:
            iter_range = (0, xgb_clf.best_iteration + 1)
            contribs = xgb_clf.get_booster().predict(dmat, pred_contribs=True, iteration_range=iter_range)[0]
        except Exception:
            contribs = xgb_clf.get_booster().predict(dmat, pred_contribs=True)[0]
        return {col: float(contribs[i]) for i, col in enumerate(input_df.columns)}
    except Exception:
        return {col: 0.0 for col in input_df.columns}

def _invoke_gemini(model_name: str, prompt: str) -> str:
    response = gemini_client.models.generate_content(model=model_name, contents=prompt)
    return (response.text or "").strip()

def _run_with_timeout(model_name: str, prompt: str, timeout_sec: int = 20) -> str:
    ex = ThreadPoolExecutor(max_workers=1)
    future = ex.submit(_invoke_gemini, model_name, prompt)
    try:
        return future.result(timeout=timeout_sec)
    finally:
        ex.shutdown(wait=False, cancel_futures=True)

def call_gemini_safely(prompt: str) -> tuple[str, str]:
    global WORKING_MODEL
    if not gemini_client:
        return "", "尚未設定 GEMINI_API_KEY"

    errors = []
    base_candidates = [
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash",
        "gemini-3.1-flash-lite",
        "gemma-4-31b-it",
    ]
    if WORKING_MODEL and WORKING_MODEL in base_candidates:
        ordered = [WORKING_MODEL] + [m for m in base_candidates if m != WORKING_MODEL]
    else:
        ordered = base_candidates

    retry_plan = [
        (ordered[0], 20, 0.0),
        (ordered[0], 20, 1.5),
    ] + [(m, 18, 0.5) for m in ordered[1:]]

    for model_name, timeout_sec, wait_sec in retry_plan:
        if wait_sec > 0:
            time.sleep(wait_sec)
        try:
            text = _run_with_timeout(model_name, prompt, timeout_sec=timeout_sec)
            if text:
                WORKING_MODEL = model_name
                return text, ""
            errors.append(f"{model_name}=>Empty")
        except FuturesTimeoutError:
            errors.append(f"{model_name}=>Timeout({timeout_sec}s)")
        except Exception as e:
            errors.append(f"{model_name}=>{type(e).__name__}:{str(e)[:60]}")

    print("Gemini 所有備援皆失敗:", " | ".join(errors))
    return "", " | ".join(errors)

@app.get("/check_ai")
def check_ai():
    if not gemini_client:
        return {"ok": False, "error": "未設定 GEMINI_API_KEY"}
    text, err = call_gemini_safely("請用繁體中文回覆：連線測試成功")
    return {"ok": bool(text), "working_model": WORKING_MODEL, "reply": text, "error": err}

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

def build_mcs_clinical_reference(age: float, risk_level: str, data: MCSPatientInput) -> dict:
    has_wheeze = (data.wheezing is True) or (data.night_disturb is True) or (data.limits_speech is True)
    recommend_eval = (risk_level in ["高風險", "中度風險"]) or has_wheeze

    if risk_level == "高風險":
        urgency = "建議儘早安排小兒過敏氣喘科門診進行專業評估"
    elif risk_level == "中度風險" or has_wheeze:
        urgency = "建議安排小兒科門診進一步評估與追蹤"
    else:
        urgency = "目前未來 2 年新發氣喘風險屬一般範圍，持續日常觀察即可"

    symptoms_to_watch = [
        "過去或近期出現反覆高音調呼吸喘鳴聲（wheezing）",
        "夜間因咳嗽或喘鳴影響睡眠、清晨乾咳",
        "呼吸喘鳴嚴重到影響說話或活動耐受度下降"
    ]

    assessments = ["完整病史詢問（喘鳴發作頻率、過敏共病與家族氣喘史）"]
    if age < 5:
        assessments.append("未滿 5 歲幼童若臨床需要，可評估脈衝震盪肺功能（IOS）測量氣道阻力")
    else:
        assessments.append("5 歲以上可評估安排標準肺功能檢查（Spirometry: FEV1、FEV1/FVC）")
    if data.allergic_rhinitis is True or data.atopic_dermatitis is True or data.family_severe_allergy is True:
        assessments.append("可與醫師討論是否檢測血清 IgE、過敏原或血液嗜酸性白血球（Eosinophil）")

    follow_up = "建議記錄每次呼吸道症狀發作頻率與夜間睡眠受影響次數，並注意環境菸害與潮濕黴菌/塵蟎控制；"
    follow_up += "建議 2 至 4 週內攜帶症狀紀錄回診。" if recommend_eval else "若後續新出現喘鳴或反覆夜咳，請儘速就醫。"

    return {
        "recommend_medical_evaluation": recommend_eval,
        "evaluation_urgency": urgency,
        "symptoms_to_watch": symptoms_to_watch,
        "recommended_assessments": assessments,
        "follow_up_direction": follow_up,
        "disclaimer": "以上風險分析與建議僅供臨床參考與健康篩檢輔助，不應由 AI 直接替醫師下診斷或決定治療。"
    }

def predict_single_mcs_core(data: MCSPatientInput) -> dict:
    """核心單筆 MCS 預測與 TreeSHAP 分析 (供單筆與批次共用，極速執行)"""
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
    sex_str = str(data.sex).strip().lower()
    if sex_str in ["male", "m", "男", "1", "1.0"]:
        sex_male = 1.0
        sex_label = "男"
    elif sex_str in ["female", "f", "女", "0", "0.0"]:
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
    shap_dict = get_xgb_contribs(chosen_model, input_df)

    risk_percent = round(prob * 100, 1)
    baseline_pct = round(meta["test_prevalence"] * 100, 1)
    risk_level = "高風險" if risk_percent >= 15.0 else ("中度風險" if risk_percent >= 7.0 else "正常")

    def sum_shap(cols):
        return sum(shap_dict.get(c, 0.0) for c in cols)

    concept_groups = [
        ("兒童年齡", [f"{p}age_years"], True, None),
        (f"生理性別 ({sex_label})", ["sex_male"], not np.isnan(sex_male), None),
        (f"身高體重 / BMI ({bmi})", [f"{p}height_cm", f"{p}weight_kg", f"{p}bmi"], True, None),
        ("家族氣喘病史", ["parent_asthma_any", "mother_asthma", "father_asthma"], data.family_asthma is not None, data.family_asthma),
        ("家族嚴重過敏病史", ["parent_atopy_any", "parent_hayfever_any", "parent_eczema_any", "mother_hayfever", "mother_eczema", "father_hayfever", "father_eczema"], data.family_severe_allergy is not None, data.family_severe_allergy),
        ("二手菸/三手菸暴露", [f"{p}any_parent_smoker", f"{p}smoke_same_room", f"{p}household_cigs_day"], data.smoke_exposure is not None, data.smoke_exposure),
        ("寵物接觸", [f"{p}pet_any", f"{p}pet_furry_any", f"{p}pet_dog", f"{p}pet_cat", "s1_pet_furry_1styr"], data.pet_exposure is not None, data.pet_exposure),
        ("居家潮濕/塵蟎暴露", [f"{p}any_damp", f"{p}damp_level"], data.dust_mite_exposure is not None, data.dust_mite_exposure),
        ("近12個月呼吸喘鳴聲", [f"{p}wheeze_12m", "s3_wheeze_attacks_lvl"], data.wheezing is not None, data.wheezing),
        ("過去曾有呼吸喘鳴聲", [f"{p}wheeze_ever"], (data.wheeze_ever is not None or data.wheezing is True), (True if data.wheezing is True else data.wheeze_ever)),
        ("夜間喘鳴/咳嗽影響睡眠", [f"{p}wheeze_sleep_disturb"], data.night_disturb is not None, data.night_disturb),
        ("喘鳴嚴重影響說話", [f"{p}wheeze_limits_speech"], data.limits_speech is not None, data.limits_speech),
        ("早產病史", ["preterm"], data.preterm is not None, data.preterm),
        ("出生體重", ["birth_weight_kg"], data.birth_weight_kg is not None, (data.birth_weight_kg < 2.5 if data.birth_weight_kg is not None else None)),
    ]

    if p == "s3_":
        concept_groups.append(("過敏性鼻炎", ["s3_hayfever", "s3_eczema_or_hayfever"], data.allergic_rhinitis is not None, data.allergic_rhinitis))
        concept_groups.append(("異位性皮膚炎/濕疹", ["s3_eczema"], data.atopic_dermatitis is not None, data.atopic_dermatitis))
    else:
        has_allergy_info = (data.allergic_rhinitis is not None) or (data.atopic_dermatitis is not None)
        any_allergy = (data.allergic_rhinitis is True) or (data.atopic_dermatitis is True)
        concept_groups.append(("個人過敏史 (過敏性鼻炎/濕疹)", ["s2_eczema_or_hayfever"], has_allergy_info, any_allergy if has_allergy_info else None))

    computed = [(name, sum_shap(cols), provided, flag) for name, cols, provided, flag in concept_groups]
    total_abs = sum(abs(c) for _, c, prov, _ in computed if prov) or 1.0

    primary_risks, protective_list, factor_table = [], [], []
    for name, contrib, provided, flag in computed:
        if not provided:
            factor_table.append({
                "factor": name,
                "analysis_result": "未填寫（以模型缺失值處理）",
                "impact_direction": "未提供",
                "relative_impact_percent": 0.0
            })
            continue

        rel_pct = round(abs(contrib) / total_abs * 100, 1)
        if contrib > 0.02 or (flag is True and contrib >= 0):
            status = "有相關風險訊號"
            direction = "風險因子"
            primary_risks.append({"factor": name, "status": status, "direction": direction, "shap_log_odds": round(contrib, 3), "relative_impact_percent": rel_pct})
        elif contrib < -0.02:
            status = "無相關風險訊號（保護傾向）"
            direction = "保護因子"
            protective_list.append({"factor": name, "status": status, "direction": direction, "shap_log_odds": round(contrib, 3), "relative_impact_percent": rel_pct})
        else:
            status = "影響屬中性"
            direction = "中性因子"

        factor_table.append({
            "factor": name,
            "analysis_result": status,
            "impact_direction": "增加風險" if direction == "風險因子" else ("降低風險" if direction == "保護因子" else "中性"),
            "relative_impact_percent": rel_pct
        })

    primary_risks.sort(key=lambda x: x["shap_log_odds"], reverse=True)
    protective_list.sort(key=lambda x: x["shap_log_odds"])

    top_names = [x["factor"] for x in primary_risks[:4]]
    if top_names:
        case_summary = f"本個案（{data.age}歲，{sex_label}）經 {model_label} 計算後，最顯著的風險貢獻來源為「{'、'.join(top_names)}」，建議醫師優先關注上述特徵與臨床症狀變化。"
    else:
        case_summary = f"本個案（{data.age}歲，{sex_label}）已填寫之項目未見明顯正向風險訊號，多項因子偏向保護或中性。"

    clinical_ref = build_mcs_clinical_reference(data.age, risk_level, data)

    return {
        "risk_percent": risk_percent,
        "risk_level": risk_level,
        "model_used": model_label,
        "bmi": bmi,
        "sex_label": sex_label,
        "baseline_prevalence_percent": baseline_pct,
        "risk_factor_analysis": {
            "primary_risk_factors": primary_risks,
            "protective_factors": protective_list,
            "factor_table": factor_table,
            "case_summary": case_summary
        },
        "clinical_reference": clinical_ref
    }

def generate_mcs_ai_explanation(age, sex_label, bmi, risk_percent, risk_level, model_label, baseline_pct, primary_risks, protective_list, clinical_ref):
    risk_text = "、".join([f"{r['factor']}(影響{r['relative_impact_percent']}%)" for r in primary_risks]) or "無明顯陽性風險因子"
    prot_text = "、".join([p['factor'] for p in protective_list]) or "無顯著保護因子"

    prompt = f"""
你是一位專業、溫和的台灣兒科氣喘衛教助理。請根據以下「未來 2 年新發氣喘追蹤模型 (MCS)」的評估與個別因子分析，用淺顯易懂的繁體中文撰寫家長衛教報告（約 280~350 字，務必嚴格按照以下五個標題分段輸出）：

【個案評估數據】
- 年齡：{age} 歲 / 性別：{sex_label} / BMI：{bmi}
- 採用模型：{model_label}
- 未來 2 年新發氣喘真實風險：{risk_percent}%（風險等級：{risk_level}；同年齡一般基礎發生率：{baseline_pct}%）
- 主要風險因子與相對影響：{risk_text}
- 保護傾向因子：{prot_text}
- 醫療評估建議：{clinical_ref['evaluation_urgency']}

【請依序輸出以下 5 段】
1. 【風險結果白話說明】：解釋 {risk_percent}% 與同年齡一般基礎值 {baseline_pct}% 相比的意義，不可更改數字。
2. 【個案風險因子整理】：點出這位兒童值得家長與醫師留意的風險因子與保護因子（未填寫之選填項目勿自行臆測）。
3. 【家長需要注意的症狀】：提醒家長觀察喘鳴、夜咳影響睡眠或說話受限等警訊。
4. 【日常環境與暴露注意事項】：針對個案情況提供二手菸、寵物、潮濕/塵蟎等居家環境注意事項。
5. 【後續就醫及追蹤提醒】：說明後續醫療專業評估與追蹤方向，並明確註明「本報告僅供健康篩檢與臨床參考，不應由 AI 直接取代醫師診斷或決定治療」。
"""
    text, err = call_gemini_safely(prompt)
    if text:
        return text
    return f"目前評估為「{risk_level}」（未來 2 年新發氣喘風險 {risk_percent}%），{clinical_ref['evaluation_urgency']}。（AI 暫時忙碌，{err[:280]}）"

# ==============================================================================
# 單筆預測接口 (/predict)
# ==============================================================================
@app.post("/predict")
def predict_mcs_risk(data: MCSPatientInput):
    core = predict_single_mcs_core(data)
    ai_explanation = generate_mcs_ai_explanation(
        data.age, core["sex_label"], core["bmi"], core["risk_percent"], core["risk_level"],
        core["model_used"], core["baseline_prevalence_percent"],
        core["risk_factor_analysis"]["primary_risk_factors"],
        core["risk_factor_analysis"]["protective_factors"],
        core["clinical_reference"]
    )
    return {
        "risk_percent": core["risk_percent"],
        "risk_level": core["risk_level"],
        "model_used": core["model_used"],
        "bmi": core["bmi"],
        "baseline_prevalence_percent": core["baseline_prevalence_percent"],
        "risk_factor_analysis": core["risk_factor_analysis"],
        "clinical_reference": core["clinical_reference"],
        "ai_explanation": ai_explanation
    }

# ==============================================================================
# 醫生端 Excel 批次處理區 (/batch_template, /predict_batch, /predict_batch_excel)
# ==============================================================================
COLUMN_ALIASES = {
    "patient_id": ["chart number", "chart_number", "病歷號", "id", "patient_id", "編號"],
    "patient_name": ["name", "姓名", "patient_name", "個案姓名"],
    "age": ["age", "年齡", "年齡(歲)", "age_years"],
    "sex": ["gender", "sex", "性別"],
    "height_cm": ["height", "height_cm", "身高", "身高(cm)"],
    "weight_kg": ["weight", "weight_kg", "體重", "體重(kg)"],
    "smoke_exposure": ["smoking exposure", "smoke_exposure", "二手菸", "二手菸/三手菸暴露", "菸害暴露"],
    "allergic_rhinitis": ["allergic_rhinitis", "過敏性鼻炎"],
    "atopic_dermatitis": ["atopic_dermatitis", "異位性皮膚炎", "濕疹", "異位性皮膚炎/濕疹"],
    "family_asthma": ["family_asthma", "直系親屬有氣喘", "家族氣喘", "家族氣喘病史"],
    "family_severe_allergy": ["family_severe_allergy", "直系親屬有嚴重過敏病史", "家族過敏"],
    "pet_exposure": ["pet_exposure", "寵物接觸", "寵物"],
    "dust_mite_exposure": ["dust_mite_exposure", "塵蟎暴露", "潮濕/塵蟎暴露", "潮濕"],
    "wheezing": ["wheezing", "呼吸喘鳴聲", "近12個月喘鳴"],
    "wheeze_ever": ["wheeze_ever", "曾經有呼吸喘鳴聲", "喘鳴病史"],
    "night_disturb": ["night_disturb", "夜間咳嗽", "夜間喘鳴", "夜間喘鳴/咳嗽影響睡眠"],
    "limits_speech": ["limits_speech", "喘鳴影響說話"],
    "birth_weight_kg": ["birth_weight_kg", "出生體重", "出生體重(kg)"],
    "preterm": ["preterm", "早產", "是否早產"],
}

def _find_col(df_cols, aliases):
    lower_map = {str(c).strip().lower(): c for c in df_cols}
    for alias in aliases:
        if alias.lower() in lower_map:
            return lower_map[alias.lower()]
    return None

def _parse_float(val):
    if pd.isna(val) or str(val).strip() == "":
        return None
    try:
        return float(val)
    except Exception:
        return None

def _parse_bool(val):
    if pd.isna(val) or str(val).strip() == "":
        return None
    s = str(val).strip().lower()
    if s in ["1", "1.0", "true", "yes", "y", "是", "有", "✓", "v"]:
        return True
    if s in ["0", "0.0", "false", "no", "n", "否", "無", "x"]:
        return False
    return None

def _read_uploaded_table(file: UploadFile) -> pd.DataFrame:
    filename = (file.filename or "").lower()
    raw_bytes = file.file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="上傳的檔案是空的。")
    try:
        if filename.endswith(".csv"):
            df = pd.read_csv(io.BytesIO(raw_bytes))
        elif filename.endswith(".xlsx") or filename.endswith(".xls"):
            df = pd.read_excel(io.BytesIO(raw_bytes))
        else:
            raise HTTPException(status_code=400, detail="僅支援 .xlsx、.xls 或 .csv 檔案格式。")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"讀取檔案失敗，請確認檔案格式正確：{str(e)}")

    df = df.dropna(how="all").reset_index(drop=True)
    if len(df) == 0:
        raise HTTPException(status_code=400, detail="檔案內沒有任何有效資料列。")
    if len(df) > 500:
        raise HTTPException(status_code=400, detail="單次批次處理上限為 500 筆資料，請分批上傳。")
    return df

def _run_batch_dataframe(df: pd.DataFrame):
    col_map = {key: _find_col(df.columns, aliases) for key, aliases in COLUMN_ALIASES.items()}
    results = []
    high_cnt = mid_cnt = norm_cnt = err_cnt = 0

    for idx, row_data in df.iterrows():
        row_num = idx + 2  # Excel 實際列號 (第1列為標題)
        pid = row_data[col_map["patient_id"]] if col_map["patient_id"] else None
        pname = row_data[col_map["patient_name"]] if col_map["patient_name"] else None
        pid_str = "" if pd.isna(pid) else str(pid).strip()
        pname_str = "" if pd.isna(pname) else str(pname).strip()

        age = _parse_float(row_data[col_map["age"]]) if col_map["age"] else None
        height_cm = _parse_float(row_data[col_map["height_cm"]]) if col_map["height_cm"] else None
        weight_kg = _parse_float(row_data[col_map["weight_kg"]]) if col_map["weight_kg"] else None
        sex_raw = row_data[col_map["sex"]] if col_map["sex"] else None
        sex_str = "" if (sex_raw is None or pd.isna(sex_raw)) else str(sex_raw).strip()

        if age is None or height_cm is None or weight_kg is None or height_cm <= 0 or weight_kg <= 0 or not sex_str:
            err_cnt += 1
            results.append({
                "row_number": row_num,
                "patient_id": pid_str,
                "patient_name": pname_str,
                "status": "資料不完整（跳過）",
                "error": "缺少必填欄位（年齡、性別、身高、體重需大於0）",
                "risk_percent": None,
                "risk_level": "無法評估",
                "model_used": "",
                "bmi": None,
                "primary_risk_factors": [],
                "evaluation_urgency": ""
            })
            continue

        patient_obj = MCSPatientInput(
            age=age,
            sex=sex_str,
            height_cm=height_cm,
            weight_kg=weight_kg,
            smoke_exposure=_parse_bool(row_data[col_map["smoke_exposure"]]) if col_map["smoke_exposure"] else None,
            allergic_rhinitis=_parse_bool(row_data[col_map["allergic_rhinitis"]]) if col_map["allergic_rhinitis"] else None,
            atopic_dermatitis=_parse_bool(row_data[col_map["atopic_dermatitis"]]) if col_map["atopic_dermatitis"] else None,
            family_asthma=_parse_bool(row_data[col_map["family_asthma"]]) if col_map["family_asthma"] else None,
            family_severe_allergy=_parse_bool(row_data[col_map["family_severe_allergy"]]) if col_map["family_severe_allergy"] else None,
            pet_exposure=_parse_bool(row_data[col_map["pet_exposure"]]) if col_map["pet_exposure"] else None,
            dust_mite_exposure=_parse_bool(row_data[col_map["dust_mite_exposure"]]) if col_map["dust_mite_exposure"] else None,
            wheezing=_parse_bool(row_data[col_map["wheezing"]]) if col_map["wheezing"] else None,
            wheeze_ever=_parse_bool(row_data[col_map["wheeze_ever"]]) if col_map["wheeze_ever"] else None,
            night_disturb=_parse_bool(row_data[col_map["night_disturb"]]) if col_map["night_disturb"] else None,
            limits_speech=_parse_bool(row_data[col_map["limits_speech"]]) if col_map["limits_speech"] else None,
            birth_weight_kg=_parse_float(row_data[col_map["birth_weight_kg"]]) if col_map["birth_weight_kg"] else None,
            preterm=_parse_bool(row_data[col_map["preterm"]]) if col_map["preterm"] else None,
        )

        core = predict_single_mcs_core(patient_obj)
        if core["risk_level"] == "高風險":
            high_cnt += 1
        elif core["risk_level"] == "中度風險":
            mid_cnt += 1
        else:
            norm_cnt += 1

        top_factors = [f["factor"] for f in core["risk_factor_analysis"]["primary_risk_factors"][:3]]
        results.append({
            "row_number": row_num,
            "patient_id": pid_str,
            "patient_name": pname_str,
            "status": "成功",
            "error": "",
            "risk_percent": core["risk_percent"],
            "risk_level": core["risk_level"],
            "model_used": core["model_used"],
            "bmi": core["bmi"],
            "baseline_prevalence_percent": core["baseline_prevalence_percent"],
            "primary_risk_factors": top_factors,
            "case_summary": core["risk_factor_analysis"]["case_summary"],
            "evaluation_urgency": core["clinical_reference"]["evaluation_urgency"]
        })

    summary = {
        "total_rows": len(df),
        "success_count": len(df) - err_cnt,
        "skipped_count": err_cnt,
        "high_risk_count": high_cnt,
        "medium_risk_count": mid_cnt,
        "normal_count": norm_cnt,
    }
    return summary, results

@app.get("/batch_template")
def download_batch_template():
    """提供醫生下載標準 Excel 批次範本檔"""
    template_df = pd.DataFrame([
        {
            "病歷號": "A001", "姓名": "王小明", "年齡": 5, "性別": "男", "身高(cm)": 110, "體重(kg)": 19,
            "二手菸": "是", "過敏性鼻炎": "是", "異位性皮膚炎": "否", "直系親屬有氣喘": "是",
            "直系親屬有嚴重過敏病史": "否", "寵物接觸": "否", "塵蟎暴露": "是",
            "呼吸喘鳴聲": "是", "曾經有呼吸喘鳴聲": "是", "夜間咳嗽": "是", "喘鳴影響說話": "否",
            "出生體重(kg)": 3.1, "是否早產": "否"
        },
        {
            "病歷號": "A002", "姓名": "陳小美", "年齡": 4, "性別": "女", "身高(cm)": 102, "體重(kg)": 16,
            "二手菸": "否", "過敏性鼻炎": "否", "異位性皮膚炎": "", "直系親屬有氣喘": "否",
            "直系親屬有嚴重過敏病史": "", "寵物接觸": "", "塵蟎暴露": "",
            "呼吸喘鳴聲": "否", "曾經有呼吸喘鳴聲": "", "夜間咳嗽": "", "喘鳴影響說話": "",
            "出生體重(kg)": "", "是否早產": ""
        }
    ])
    buf = io.BytesIO()
    template_df.to_excel(buf, index=False, engine="openpyxl")
    buf.seek(0)
    return StreamingResponse(
        buf,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": 'attachment; filename="mcs_batch_template.xlsx"'}
    )

@app.post("/predict_batch")
def predict_batch_json(file: UploadFile = File(...)):
    """上傳 Excel/CSV 並回傳 JSON 批次結果 (供網頁顯示表格)"""
    df = _read_uploaded_table(file)
    summary, results = _run_batch_dataframe(df)

    # 僅呼叫 1 次 Gemini 產出整批去識別化臨床摘要 (避免多次呼叫觸發限流)
    valid_results = [r for r in results if r["status"] == "成功"]
    factor_freq = {}
    for r in valid_results:
        if r["risk_level"] in ["高風險", "中度風險"]:
            for fac in r["primary_risk_factors"]:
                factor_freq[fac] = factor_freq.get(fac, 0) + 1
    top_batch_factors = sorted(factor_freq.items(), key=lambda x: x[1], reverse=True)[:4]
    top_fac_text = "、".join([f"{k}({v}人)" for k, v in top_batch_factors]) or "無集中特定風險因子"

    batch_prompt = f"""
你是一位專業的台灣小兒氣喘臨床研究與衛教助理。醫師剛完成一批兒童 MCS 氣喘風險篩檢（無任何個資），請用 120~180 字提供簡明專業的批次篩檢摘要給醫師參考：
- 有效評估人數：{summary['success_count']} 人（跳過資料不全 {summary['skipped_count']} 人）
- 高風險：{summary['high_risk_count']} 人 / 中度風險：{summary['medium_risk_count']} 人 / 正常：{summary['normal_count']} 人
- 中高風險族群最常見之主要風險因子：{top_fac_text}
請簡述這批篩檢的分層追蹤建議，並提醒本系統結果僅供臨床參考。
"""
    ai_batch_summary, _ = call_gemini_safely(batch_prompt)
    if not ai_batch_summary:
        ai_batch_summary = (
            f"本次共評估 {summary['success_count']} 位兒童：高風險 {summary['high_risk_count']} 位、"
            f"中度風險 {summary['medium_risk_count']} 位、正常 {summary['normal_count']} 位。"
            f"中高風險兒童主要風險因子集中於「{top_fac_text}」，建議優先安排高風險個案回診追蹤。"
        )

    return {
        "summary": summary,
        "batch_ai_summary": ai_batch_summary,
        "results": results,
        "disclaimer": "以上批次預測與因子分析僅供臨床篩檢輔助參考，不應由 AI 直接取代醫師診斷或決定治療。"
    }

@app.post("/predict_batch_excel")
def predict_batch_excel(file: UploadFile = File(...)):
    """上傳 Excel/CSV 並直接下載附帶預測結果的新 Excel 檔案"""
    df = _read_uploaded_table(file)
    _, results = _run_batch_dataframe(df)

    out_df = df.copy()
    out_df["預測氣喘風險(%)"] = [r["risk_percent"] for r in results]
    out_df["風險等級"] = [r["risk_level"] for r in results]
    out_df["使用模型"] = [r["model_used"] for r in results]
    out_df["BMI"] = [r["bmi"] for r in results]
    out_df["主要風險因子(Top3)"] = ["、".join(r["primary_risk_factors"]) for r in results]
    out_df["醫療評估建議"] = [r["evaluation_urgency"] if r["status"] == "成功" else r["error"] for r in results]

    buf = io.BytesIO()
    out_df.to_excel(buf, index=False, engine="openpyxl")
    buf.seek(0)
    return StreamingResponse(
        buf,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": 'attachment; filename="mcs_batch_results.xlsx"'}
    )
