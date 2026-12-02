import os
import re
import json
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from typing import Optional
from google import genai
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

app = FastAPI(title="兒童氣喘 MCS 2年新發風險預測 API (XAI + AI衛教)", version="3.4")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def home():
    return {"status": "OK", "message": "兒童氣喘 MCS 預測 API v3.4 運作中！"}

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

def _run_with_timeout(model_name: str, prompt: str, timeout_sec: int = 15) -> str:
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
    if WORKING_MODEL:
        try:
            text = _run_with_timeout(WORKING_MODEL, prompt, timeout_sec=25)
            if text:
                return text, ""
        except Exception as e:
            errors.append(f"{WORKING_MODEL}=>{type(e).__name__}:{str(e)[:80]}")
            WORKING_MODEL = None

    discovered = []
    try:
        for m in gemini_client.models.list():
            name = getattr(m, "name", "") or ""
            low = name.lower()
            actions = getattr(m, "supported_actions", None) or getattr(m, "supported_generation_methods", None) or []
            if ("gemini" in low or "gemma" in low) and not any(bad in low for bad in ["image", "tts", "audio", "embedding", "veo", "imagen", "robotics", "live", "computer-use", "deep-research", "2.0", "2.5"]):
                if not actions or any("generatecontent" in str(a).lower() for a in actions):
                    discovered.append(name.replace("models/", ""))
    except Exception as e:
        errors.append(f"list_models=>{type(e).__name__}:{str(e)[:80]}")

    def model_priority(name: str):
        low = name.lower()
        is_gemini = 0 if "gemini" in low else 1
        is_flash = 0 if "flash" in low else 1
        is_preview = 1 if ("preview" in low or "exp" in low or "omni" in low) else 0
        m_ver = re.search(r"(?:gemini|gemma)-(\d+(?:\.\d+)?)", low)
        ver = float(m_ver.group(1)) if m_ver else 0.0
        is_lite = 1 if "lite" in low else 0
        return (is_gemini, is_flash, is_preview, -ver, is_lite, low)

    discovered.sort(key=model_priority)
    if not discovered:
        discovered = ["gemini-3.8-flash", "gemini-3.7-flash", "gemini-3.6-flash", "gemini-3.5-flash"]

    for model_name in discovered[:8]:
        try:
            text = _run_with_timeout(model_name, prompt, timeout_sec=18)
            if text:
                WORKING_MODEL = model_name
                return text, ""
        except FuturesTimeoutError:
            errors.append(f"{model_name}=>Timeout(18s)")
        except Exception as e:
            errors.append(f"{model_name}=>{type(e).__name__}:{str(e)[:80]}")

    return "", f"候選={discovered[:6]} | 錯誤={errors[-1] if errors else '無回應'}"
    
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
    ai_explanation = generate_mcs_ai_explanation(
        data.age, sex_label, bmi, risk_percent, risk_level,
        model_label, baseline_pct, primary_risks, protective_list, clinical_ref
    )

    return {
        "risk_percent": risk_percent,
        "risk_level": risk_level,
        "model_used": model_label,
        "bmi": bmi,
        "baseline_prevalence_percent": baseline_pct,
        "risk_factor_analysis": {
            "primary_risk_factors": primary_risks,
            "protective_factors": protective_list,
            "factor_table": factor_table,
            "case_summary": case_summary
        },
        "clinical_reference": clinical_ref,
        "ai_explanation": ai_explanation
    }
