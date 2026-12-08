import io
import os
import math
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
from pydantic import BaseModel

app = FastAPI(title="兒童氣喘 MCS 風險預測 API (純數據輸入 + Excel批次)", version="4.2")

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
        "message": "兒童氣喘 MCS 純數據預測 API v4.2 (支援單筆 /predict 與 Excel批次 /predict_batch) 運作中！"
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

def prob_to_logit(p: float) -> float:
    p = max(min(p, 0.9999), 0.0001)
    return math.log(p / (1.0 - p))

def logit_to_prob(logit: float) -> float:
    return 1.0 / (1.0 + math.exp(-logit))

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

    return "", " | ".join(errors)

@app.get("/check_ai")
def check_ai():
    if not gemini_client:
        return {"ok": False, "error": "未設定 GEMINI_API_KEY"}
    text, err = call_gemini_safely("請用繁體中文回覆：連線測試成功")
    return {"ok": bool(text), "working_model": WORKING_MODEL, "reply": text, "error": err}

# ==============================================================================
# 純數據輸入模型 (無問卷選填A、無二手菸，全欄位皆可選填留空！)
# ==============================================================================
class MCSPatientInput(BaseModel):
    # 基本數值資料
    age: Optional[float] = None
    sex: Optional[str] = None
    height_cm: Optional[float] = None
    weight_kg: Optional[float] = None

    # 傳統肺功能 Spirometry
    fev1_pct: Optional[float] = None
    fvc_pct: Optional[float] = None
    fev_fvc_pct: Optional[float] = None
    mmef_pct: Optional[float] = None

    # 脈衝震盪肺功能 IOS
    r5_pct: Optional[float] = None
    r20_pct: Optional[float] = None
    r5_r20: Optional[float] = None
    x5: Optional[float] = None
    frequency: Optional[float] = None
    ax5: Optional[float] = None

    # 過敏與發炎抽血指標
    ige: Optional[float] = None
    ecp: Optional[float] = None
    eosinophil: Optional[float] = None

    # 上呼吸道影像指標
    an_ratio: Optional[float] = None

# 醫院檢查數值之臨床判讀規則 (名稱, 取得數值, 異常條件函式, 異常說明, 正常說明, 異常delta, 正常delta)
CLINICAL_LAB_RULES = [
    ("FEV1(%)", "fev1_pct", lambda v: v < 80.0, "偏低 (<80%，提示氣道阻塞風險)", "正常範圍 (≥80%)", 0.70, -0.15),
    ("FEV/FVC(%)", "fev_fvc_pct", lambda v: v < 80.0, "偏低 (<80%，提示阻塞性通氣障礙)", "正常範圍 (≥80%)", 0.80, -0.15),
    ("MMEF(%)", "mmef_pct", lambda v: v < 65.0, "偏低 (<65%，提示周邊小氣道流量下降)", "正常範圍 (≥65%)", 0.50, -0.10),
    ("FVC(%)", "fvc_pct", lambda v: v < 80.0, "偏低 (<80%，肺活量下降)", "正常範圍 (≥80%)", 0.30, -0.05),
    ("R5-R20 (IOS小氣道阻力)", "r5_r20", lambda v: v >= 0.30, "偏高 (≥0.30，提示小氣道阻力上升)", "正常範圍 (<0.30)", 0.70, -0.15),
    ("R5(%) (總氣道阻力)", "r5_pct", lambda v: v >= 120.0, "偏高 (≥120%，總氣道阻力上升)", "正常範圍 (<120%)", 0.55, -0.10),
    ("R20(%) (中央氣道阻力)", "r20_pct", lambda v: v >= 120.0, "偏高 (≥120%，中央氣道阻力偏高)", "正常範圍 (<120%)", 0.25, 0.0),
    ("X5 (氣道電抗)", "x5", lambda v: v <= -0.35, "偏負 (≤-0.35，周邊氣道彈性阻力異常)", "正常範圍 (>-0.35)", 0.45, -0.05),
    ("AX5 (電抗面積)", "ax5", lambda v: v >= 3.0, "偏高 (≥3.0，周邊阻塞面積上升)", "正常範圍 (<3.0)", 0.45, -0.05),
    ("Frequency (共振頻率)", "frequency", lambda v: v >= 20.0, "偏高 (≥20 Hz，氣道阻塞訊號)", "正常範圍 (<20 Hz)", 0.30, 0.0),
    ("IgE (免疫球蛋白E)", "ige", lambda v: v >= 100.0, "偏高 (≥100，提示明顯過敏體質)", "正常範圍 (<100)", 0.55, -0.10),
    ("Eosinophil (嗜酸性白血球)", "eosinophil", lambda v: v >= 300.0, "偏高 (≥300，提示嗜酸性氣道發炎)", "正常範圍 (<300)", 0.60, -0.10),
    ("ECP (嗜酸性陽離子蛋白)", "ecp", lambda v: v >= 24.0, "偏高 (≥24，氣道發炎活化訊號)", "正常範圍 (<24)", 0.40, -0.05),
    ("A/N ratio (腺樣體比值)", "an_ratio", lambda v: v >= 0.70, "偏高 (≥0.70，腺樣體肥大上呼吸道共病)", "正常範圍 (<0.70)", 0.20, 0.0),
]

def build_mcs_clinical_reference(age: Optional[float], risk_level: str, data: MCSPatientInput, abnormal_labs: list) -> dict:
    has_abnormal_lung = any(k in abnormal_labs for k in ["FEV1(%)", "FEV/FVC(%)", "MMEF(%)", "R5-R20 (IOS小氣道阻力)", "R5(%) (總氣道阻力)"])
    recommend_eval = (risk_level in ["高風險", "中度風險"]) or has_abnormal_lung

    if risk_level == "高風險":
        urgency = "建議儘早安排小兒過敏氣喘科門診進行專業評估與肺功能追蹤"
    elif risk_level == "中度風險" or has_abnormal_lung:
        urgency = "建議安排小兒科門診進一步複檢與追蹤"
    else:
        urgency = "目前檢查數據與風險評估屬一般範圍，持續定期追蹤觀察即可"

    symptoms_to_watch = [
        "夜間或清晨反覆乾咳、甚至咳醒",
        "呼吸時出現高音調喘鳴聲（wheezing）或胸悶呼吸急促",
        "運動後或氣溫劇烈變化時出現喘息、咳嗽不適"
    ]

    assessments = []
    if data.fev1_pct is None and data.fev_fvc_pct is None:
        if age is not None and age < 5:
            assessments.append("未滿 5 歲幼童若臨床需要，可評估脈衝震盪肺功能（IOS）")
        else:
            assessments.append("可評估補測標準肺功能檢查（Spirometry: FEV1、FEV/FVC、MMEF）或支氣管擴張試驗")
    else:
        assessments.append("可搭配支氣管擴張劑前後反應（BDR）進一步評估氣道可逆性")

    if data.r5_r20 is None and data.r5_pct is None:
        assessments.append("若需評估小氣道早期阻力變化，可考量脈衝震盪肺功能（IOS: R5-R20、X5、AX5）")

    if data.ige is None and data.eosinophil is None:
        assessments.append("視臨床需要可檢測血清總 IgE、特異性過敏原或血液嗜酸性白血球（Eosinophil）")
    else:
        assessments.append("持續比對 IgE / 嗜酸性白血球發炎指標與臨床症狀變化")

    follow_up = "建議醫師結合臨床症狀病史與本次客觀檢查數值判讀；"
    follow_up += "建議於 2 至 4 週內安排回診追蹤肺功能或發炎指標變化。" if recommend_eval else "維持常規門診追蹤即可，若日後出現反覆喘鳴或夜咳請提前評估。"

    return {
        "recommend_medical_evaluation": recommend_eval,
        "evaluation_urgency": urgency,
        "symptoms_to_watch": symptoms_to_watch,
        "recommended_assessments": assessments,
        "follow_up_direction": follow_up,
        "disclaimer": "以上風險分析與數值判讀僅供臨床參考與輔助篩檢，不應由 AI 直接替醫師下診斷或決定治療。"
    }

def predict_single_mcs_core(data: MCSPatientInput) -> dict:
    valid_age = (data.age is not None and 0 <= data.age <= 120)
    if valid_age and data.age < 5.0:
        chosen_model = xgb_3to5
        meta = meta_3to5
        p = "s2_"
        model_label = "MCS 3→5歲基礎模型 + 臨床數值校準"
    elif valid_age:
        chosen_model = xgb_5to7
        meta = meta_5to7
        p = "s3_"
        model_label = "MCS 5→7歲基礎模型 + 臨床數值校準"
    else:
        chosen_model = xgb_5to7
        meta = meta_5to7
        p = "s3_"
        model_label = "MCS 5→7歲基礎模型 + 臨床數值校準（未填年齡預設）"

    features = meta["features"]
    medians = meta["medians"]
    row = {feat: np.nan for feat in features}

    age_val = float(data.age) if valid_age else np.nan
    age_disp = f"{data.age} 歲" if valid_age else "未提供"
    row[f"{p}age_years"] = age_val

    has_h = (data.height_cm is not None and data.height_cm > 0)
    has_w = (data.weight_kg is not None and data.weight_kg > 0)
    row[f"{p}height_cm"] = float(data.height_cm) if has_h else np.nan
    row[f"{p}weight_kg"] = float(data.weight_kg) if has_w else np.nan
    if has_h and has_w:
        bmi = round(data.weight_kg / ((data.height_cm / 100.0) ** 2), 1)
        row[f"{p}bmi"] = float(bmi)
    else:
        bmi = None
        row[f"{p}bmi"] = np.nan

    sex_str = ("" if data.sex is None else str(data.sex)).strip().lower()
    if sex_str in ["male", "m", "男", "1", "1.0"]:
        sex_male = 1.0
        sex_label = "男"
    elif sex_str in ["female", "f", "女", "0", "0.0"]:
        sex_male = 0.0
        sex_label = "女"
    else:
        sex_male = np.nan
        sex_label = "未提供"
    row["sex_male"] = sex_male

    # 未詢問的居住背景使用訓練集中位數，其餘問卷/症狀維持 NaN 交由 XGBoost 原生處理
    housing_bg_cols = [
        f"{p}num_rooms", f"{p}homeowner", f"{p}central_heating",
        f"{p}gas_fire", f"{p}solid_fuel_fire"
    ]
    for col in housing_bg_cols:
        if col in row and col in medians:
            row[col] = float(medians[col])

    input_df = pd.DataFrame([row])[features].astype(float)

    # 1. MCS XGBoost 基礎發生率與 TreeSHAP
    base_prob = float(chosen_model.predict_proba(input_df)[0][1])
    shap_dict = get_xgb_contribs(chosen_model, input_df)
    logit = prob_to_logit(base_prob)

    def sum_shap(cols):
        return sum(shap_dict.get(c, 0.0) for c in cols)

    bmi_label = f"身高體重 / BMI ({bmi})" if bmi is not None else "身高體重 / BMI"
    factor_items = [
        ("兒童年齡", sum_shap([f"{p}age_years"]), valid_age, None, None),
        (f"生理性別 ({sex_label})" if sex_label != "未提供" else "生理性別", sum_shap(["sex_male"]), not np.isnan(sex_male), None, None),
        (bmi_label, sum_shap([f"{p}height_cm", f"{p}weight_kg", f"{p}bmi"]), (has_h or has_w), None, None),
    ]

    # 2. 醫院客觀檢查數值判讀與對數勝算校準
    abnormal_labs = []
    filled_lab_count = 0
    for label, attr, is_abn_fn, abn_msg, norm_msg, abn_delta, norm_delta in CLINICAL_LAB_RULES:
        val = getattr(data, attr)
        if val is None:
            factor_items.append((label, 0.0, False, None, None))
            continue
        filled_lab_count += 1
        if is_abn_fn(float(val)):
            logit += abn_delta
            abnormal_labs.append(label)
            factor_items.append((f"{label}: {val}", abn_delta, True, True, abn_msg))
        else:
            logit += norm_delta
            factor_items.append((f"{label}: {val}", norm_delta, True, False, norm_msg))

    final_prob = logit_to_prob(logit)
    risk_percent = round(final_prob * 100, 1)
    baseline_pct = round(meta["test_prevalence"] * 100, 1)
    risk_level = "高風險" if risk_percent >= 15.0 else ("中度風險" if risk_percent >= 7.0 else "正常")

    total_abs = sum(abs(c) for _, c, prov, _, _ in factor_items if prov) or 1.0
    primary_risks, protective_list, factor_table = [], [], []

    for name, contrib, provided, is_abn, custom_msg in factor_items:
        if not provided:
            factor_table.append({
                "factor": name,
                "analysis_result": "未填寫（空值略過）",
                "impact_direction": "未提供",
                "relative_impact_percent": 0.0
            })
            continue

        rel_pct = round(abs(contrib) / total_abs * 100, 1)
        if custom_msg is not None:
            status = custom_msg
            if is_abn:
                direction = "風險因子"
                primary_risks.append({"factor": name, "status": status, "direction": direction, "shap_log_odds": round(contrib, 3), "relative_impact_percent": rel_pct})
            elif contrib < -0.02:
                direction = "保護因子"
                protective_list.append({"factor": name, "status": status, "direction": direction, "shap_log_odds": round(contrib, 3), "relative_impact_percent": rel_pct})
            else:
                direction = "中性因子"
        else:
            if contrib > 0.02:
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
        case_summary = f"本個案（年齡：{age_disp}，性別：{sex_label}，已填檢查 {filled_lab_count} 項）最需留意之異常/風險訊號為「{'、'.join(top_names)}」，建議醫師結合臨床症狀綜合判讀。"
    else:
        case_summary = f"本個案（年齡：{age_disp}，性別：{sex_label}，已填檢查 {filled_lab_count} 項）目前填寫之數值皆屬正常或中性範圍，未見明顯風險訊號。"

    clinical_ref = build_mcs_clinical_reference(data.age if valid_age else None, risk_level, data, abnormal_labs)

    return {
        "risk_percent": risk_percent,
        "risk_level": risk_level,
        "model_used": model_label,
        "bmi": bmi,
        "age_disp": age_disp,
        "sex_label": sex_label,
        "filled_lab_count": filled_lab_count,
        "baseline_prevalence_percent": baseline_pct,
        "risk_factor_analysis": {
            "primary_risk_factors": primary_risks,
            "protective_factors": protective_list,
            "factor_table": factor_table,
            "case_summary": case_summary
        },
        "clinical_reference": clinical_ref
    }

def generate_mcs_ai_explanation(age_disp, sex_label, bmi, risk_percent, risk_level, model_label, baseline_pct, primary_risks, protective_list, clinical_ref):
    risk_text = "、".join([f"{r['factor']}(影響{r['relative_impact_percent']}%)" for r in primary_risks]) or "無明顯異常風險數值"
    prot_text = "、".join([p['factor'] for p in protective_list]) or "無顯著保護因子"
    bmi_disp = str(bmi) if bmi is not None else "未提供"

    prompt = f"""
你是一位專業、溫和的台灣兒科氣喘衛教與臨床輔助助理。請根據以下模型與醫院客觀檢查數值分析，用淺顯易懂的繁體中文撰寫衛教說明（約 280~350 字，務必嚴格按照以下五個標題分段輸出）：

【個案評估數據】
- 年齡：{age_disp} / 性別：{sex_label} / BMI：{bmi_disp}
- 採用模型：{model_label}
- 評估氣喘風險：{risk_percent}%（風險等級：{risk_level}；同年齡一般基礎值：{baseline_pct}%）
- 主要異常或風險因子：{risk_text}
- 正常或保護傾向指標：{prot_text}
- 醫療評估建議：{clinical_ref['evaluation_urgency']}

【請依序輸出以下 5 段】
1. 【風險結果白話說明】：解釋 {risk_percent}% 與基礎值 {baseline_pct}% 相比的意義，不可更改數字。
2. 【個案檢查與風險因子整理】：點出本次數值中異常或需留意的肺功能/免疫指標及正常指標（未填寫的空值項目勿自行臆測）。
3. 【家長與醫師需注意的症狀】：提醒日常觀察喘鳴、夜咳、運動不適等警訊。
4. 【日常環境與照護注意事項】：提供合適的居家過敏原與呼吸道照護提醒。
5. 【後續就醫及追蹤提醒】：說明後續檢查與門診追蹤方向，並明確註明「本報告僅供健康篩檢與臨床參考，不應由 AI 直接取代醫師診斷或決定治療」。
"""
    text, err = call_gemini_safely(prompt)
    if text:
        return text
    return f"目前評估為「{risk_level}」（風險 {risk_percent}%），{clinical_ref['evaluation_urgency']}。（AI 暫時忙碌，{err[:240]}）"

@app.post("/predict")
def predict_mcs_risk(data: MCSPatientInput):
    core = predict_single_mcs_core(data)
    ai_explanation = generate_mcs_ai_explanation(
        core["age_disp"], core["sex_label"], core["bmi"], core["risk_percent"], core["risk_level"],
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
        "filled_lab_count": core["filled_lab_count"],
        "baseline_prevalence_percent": core["baseline_prevalence_percent"],
        "risk_factor_analysis": core["risk_factor_analysis"],
        "clinical_reference": core["clinical_reference"],
        "ai_explanation": ai_explanation
    }

# ==============================================================================
# 醫生端 Excel 批次處理區 (直接相容醫院 Excel 表頭，全部允許空值)
# ==============================================================================
COLUMN_ALIASES = {
    "patient_id": ["chart number", "chart_number", "病歷號", "id", "patient_id", "編號"],
    "patient_name": ["name", "姓名", "patient_name", "個案姓名"],
    "age": ["age", "年齡", "年齡(歲)", "age_years"],
    "sex": ["gender", "sex", "性別"],
    "height_cm": ["height", "height_cm", "身高", "身高(cm)"],
    "weight_kg": ["weight", "weight_kg", "體重", "體重(kg)"],
    "fev1_pct": ["fev1(%)", "fev1", "fev1_pct"],
    "fvc_pct": ["fvc(%)", "fvc", "fvc_pct"],
    "fev_fvc_pct": ["fev/fvc(%)", "fev1/fvc(%)", "fev_fvc_pct", "fev/fvc"],
    "mmef_pct": ["mmef(%)", "mmef", "mmef_pct"],
    "r5_pct": ["r5(%)", "r5", "r5_pct"],
    "r20_pct": ["r20(%)", "r20", "r20_pct"],
    "r5_r20": ["r5-r20", "r5_r20"],
    "x5": ["x5"],
    "frequency": ["frequency", "fres"],
    "ax5": ["ax5"],
    "ige": ["ige"],
    "ecp": ["ecp"],
    "eosinophil": ["eosinophil", "eos"],
    "an_ratio": ["a/n ratio", "an_ratio", "a/n"],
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
        raise HTTPException(status_code=400, detail=f"讀取檔案失敗：{str(e)}")

    df = df.dropna(how="all").reset_index(drop=True)
    if len(df) == 0:
        raise HTTPException(status_code=400, detail="檔案內沒有任何有效資料列。")
    if len(df) > 500:
        raise HTTPException(status_code=400, detail="單次批次處理上限為 500 筆資料，請分批上傳。")
    return df

def _run_batch_dataframe(df: pd.DataFrame):
    col_map = {key: _find_col(df.columns, aliases) for key, aliases in COLUMN_ALIASES.items()}
    results = []
    high_cnt = mid_cnt = norm_cnt = 0

    for idx, row_data in df.iterrows():
        row_num = idx + 2
        pid = row_data[col_map["patient_id"]] if col_map["patient_id"] else None
        pname = row_data[col_map["patient_name"]] if col_map["patient_name"] else None
        pid_str = "" if pd.isna(pid) else str(pid).strip()
        pname_str = "" if pd.isna(pname) else str(pname).strip()

        sex_raw = row_data[col_map["sex"]] if col_map["sex"] else None
        sex_str = None if (sex_raw is None or pd.isna(sex_raw) or str(sex_raw).strip() == "") else str(sex_raw).strip()

        patient_obj = MCSPatientInput(
            age=_parse_float(row_data[col_map["age"]]) if col_map["age"] else None,
            sex=sex_str,
            height_cm=_parse_float(row_data[col_map["height_cm"]]) if col_map["height_cm"] else None,
            weight_kg=_parse_float(row_data[col_map["weight_kg"]]) if col_map["weight_kg"] else None,
            fev1_pct=_parse_float(row_data[col_map["fev1_pct"]]) if col_map["fev1_pct"] else None,
            fvc_pct=_parse_float(row_data[col_map["fvc_pct"]]) if col_map["fvc_pct"] else None,
            fev_fvc_pct=_parse_float(row_data[col_map["fev_fvc_pct"]]) if col_map["fev_fvc_pct"] else None,
            mmef_pct=_parse_float(row_data[col_map["mmef_pct"]]) if col_map["mmef_pct"] else None,
            r5_pct=_parse_float(row_data[col_map["r5_pct"]]) if col_map["r5_pct"] else None,
            r20_pct=_parse_float(row_data[col_map["r20_pct"]]) if col_map["r20_pct"] else None,
            r5_r20=_parse_float(row_data[col_map["r5_r20"]]) if col_map["r5_r20"] else None,
            x5=_parse_float(row_data[col_map["x5"]]) if col_map["x5"] else None,
            frequency=_parse_float(row_data[col_map["frequency"]]) if col_map["frequency"] else None,
            ax5=_parse_float(row_data[col_map["ax5"]]) if col_map["ax5"] else None,
            ige=_parse_float(row_data[col_map["ige"]]) if col_map["ige"] else None,
            ecp=_parse_float(row_data[col_map["ecp"]]) if col_map["ecp"] else None,
            eosinophil=_parse_float(row_data[col_map["eosinophil"]]) if col_map["eosinophil"] else None,
            an_ratio=_parse_float(row_data[col_map["an_ratio"]]) if col_map["an_ratio"] else None,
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
            "risk_percent": core["risk_percent"],
            "risk_level": core["risk_level"],
            "model_used": core["model_used"],
            "bmi": core["bmi"],
            "filled_lab_count": core["filled_lab_count"],
            "baseline_prevalence_percent": core["baseline_prevalence_percent"],
            "primary_risk_factors": top_factors,
            "case_summary": core["risk_factor_analysis"]["case_summary"],
            "evaluation_urgency": core["clinical_reference"]["evaluation_urgency"]
        })

    summary = {
        "total_rows": len(df),
        "success_count": len(df),
        "skipped_count": 0,
        "high_risk_count": high_cnt,
        "medium_risk_count": mid_cnt,
        "normal_count": norm_cnt,
    }
    return summary, results

@app.get("/batch_template")
def download_batch_template():
    """提供醫生下載純數據 Excel 範本檔 (對齊醫院 Excel 表頭，全部可留空)"""
    template_df = pd.DataFrame([
        {
            "Chart Number": "397607", "Name": "範例一", "Age": 8, "Gender": "男", "Height": 130, "Weight": 25,
            "A/N ratio": 0.42, "R5(%)": 89, "R20(%)": 89, "R5-R20": 0.15, "X5": -0.26, "Frequency": 16.34, "AX5": 1.36,
            "FEV1(%)": 108, "FVC(%)": 99, "FEV/FVC(%)": 94.3, "MMEF(%)": 117,
            "IgE": 104.31, "ECP": 12.8, "Eosinophil": 109.5
        },
        {
            "Chart Number": "382330", "Name": "範例二(缺漏測試)", "Age": 4, "Gender": "女", "Height": 109, "Weight": 17.5,
            "A/N ratio": "", "R5(%)": 130, "R20(%)": 91, "R5-R20": 0.52, "X5": -0.37, "Frequency": 23.69, "AX5": 4.45,
            "FEV1(%)": "", "FVC(%)": "", "FEV/FVC(%)": "", "MMEF(%)": "",
            "IgE": 104, "ECP": "", "Eosinophil": 572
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
    df = _read_uploaded_table(file)
    summary, results = _run_batch_dataframe(df)

    factor_freq = {}
    for r in results:
        if r["risk_level"] in ["高風險", "中度風險"]:
            for fac in r["primary_risk_factors"]:
                key = fac.split(":")[0].strip()
                factor_freq[key] = factor_freq.get(key, 0) + 1
    top_batch_factors = sorted(factor_freq.items(), key=lambda x: x[1], reverse=True)[:4]
    top_fac_text = "、".join([f"{k}({v}人)" for k, v in top_batch_factors]) or "無集中特定異常指標"

    batch_prompt = f"""
你是一位專業的台灣小兒氣喘臨床研究與衛教助理。醫師剛完成一批兒童純數據氣喘篩檢（無任何個資），請用 120~180 字提供簡明專業的批次篩檢摘要給醫師參考：
- 有效評估人數：{summary['success_count']} 人
- 高風險：{summary['high_risk_count']} 人 / 中度風險：{summary['medium_risk_count']} 人 / 正常：{summary['normal_count']} 人
- 中高風險族群最常見之異常指標：{top_fac_text}
請簡述這批篩檢的分層追蹤建議，並提醒本系統結果僅供臨床參考。
"""
    ai_batch_summary, _ = call_gemini_safely(batch_prompt)
    if not ai_batch_summary:
        ai_batch_summary = (
            f"本次共評估 {summary['success_count']} 位兒童：高風險 {summary['high_risk_count']} 位、"
            f"中度風險 {summary['medium_risk_count']} 位、正常 {summary['normal_count']} 位。"
            f"中高風險兒童主要異常指標集中於「{top_fac_text}」，建議優先安排高風險個案回診追蹤。"
        )

    return {
        "summary": summary,
        "batch_ai_summary": ai_batch_summary,
        "results": results,
        "disclaimer": "以上批次預測與數值分析僅供臨床篩檢輔助參考，不應由 AI 直接取代醫師診斷或決定治療。"
    }

@app.post("/predict_batch_excel")
def predict_batch_excel(file: UploadFile = File(...)):
    df = _read_uploaded_table(file)
    _, results = _run_batch_dataframe(df)

    out_df = df.copy()
    out_df["預測氣喘風險(%)"] = [r["risk_percent"] for r in results]
    out_df["風險等級"] = [r["risk_level"] for r in results]
    out_df["使用模型"] = [r["model_used"] for r in results]
    out_df["BMI"] = [r["bmi"] for r in results]
    out_df["主要異常/風險指標(Top3)"] = ["、".join(r["primary_risk_factors"]) for r in results]
    out_df["醫療評估建議"] = [r["evaluation_urgency"] for r in results]

    buf = io.BytesIO()
    out_df.to_excel(buf, index=False, engine="openpyxl")
    buf.seek(0)
    return StreamingResponse(
        buf,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": 'attachment; filename="mcs_batch_results.xlsx"'}
    )
