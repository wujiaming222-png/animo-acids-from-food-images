# -*- coding: utf-8 -*-
import os
import json
import base64
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from openai import OpenAI
from google.cloud import firestore

# 1. 初始化 FastAPI 应用
app = FastAPI(title="食物照片识别与18种氨基酸估算 API (Qwen-VL-Max 版)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 2. 初始化香港区 Firestore 数据库
PROJECT_ID = "animo-acids-from-food-images"
db = firestore.Client(project=PROJECT_ID)

# 3. 初始化 Qwen-VL-Max 客户端（从环境变量安全读取 Key）
qwen_client = OpenAI(
    api_key=os.environ.get("QWEN_API_KEY", ""),
    base_url=os.environ.get("QWEN_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
)

# 4. 数据库检索函数
def find_best_usda_match(usda_name: str):
    docs = db.collection("usda_standards").where("food_name", "==", usda_name).limit(1).stream()
    for doc in docs:
        return doc.to_dict()

    first_word = usda_name.split(',')[0].split(' ')[0].strip("()[],.-").lower()
    if first_word:
        docs = db.collection("usda_standards").where("keywords", "array_contains", first_word).limit(1).stream()
        for doc in docs:
            return doc.to_dict()

    docs = db.collection("usda_standards").where("food_name", ">=", usda_name).limit(1).stream()
    for doc in docs:
        data = doc.to_dict()
        if usda_name.split(',')[0].lower() in data.get("food_name", "").lower():
            return data
    return None

@app.get("/")
def health_check():
    return {"status": "ok", "message": "香港区食物氨基酸分析 API (Qwen-VL-Max) 运行正常！"}

# 5. 核心接口：接收手机上传的照片并返回 JSON
@app.post("/analyze")
async def analyze_food_image(file: UploadFile = File(...)):
    try:
        # 读取图片并转为 Base64 格式发给 Qwen-VL-Max
        image_bytes = await file.read()
        mime_type = file.content_type or "image/jpeg"
        base64_image = base64.b64encode(image_bytes).decode("utf-8")
        image_data_url = f"data:{mime_type};base64,{base64_image}"

        prompt = """
你是一位顶尖的食物营养学专家。请仔细观察这张食物照片：
1. 拆解这盘菜肴，将其分解为独立的基础食材。
2. 给出每样食材在 USDA 数据库中可能存在的标准英文名称（例如 'Pork, cured, roasted'、'Egg, whole, fried'、'Rice, white, cooked'）。
3. 预估每样食材在这盘菜中的实际克重（数字）。

请严格只返回纯 JSON 格式（不要包含 markdown 代码块标记），结构如下：
{
  "meal_description": "对整顿饭的简短中文描述",
  "ingredients": [
    {
      "usda_name_en": "USDA标准英文名",
      "chinese_name": "中文名",
      "estimated_weight_grams": 100
    }
  ]
}
"""
        # 调用 Qwen-VL-Max
        completion = qwen_client.chat.completions.create(
            model="qwen4-max",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": image_data_url}},
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
            response_format={"type": "json_object"},
        )

        raw_text = completion.choices[0].message.content.strip()
        # 兼容清理可能出现的 ```json 标记
        if raw_text.startswith("```"):
            raw_text = raw_text.strip("`").replace("json\n", "", 1).strip()
        ai_result = json.loads(raw_text)

        # 查库并累加营养与 18 种氨基酸
        total_summary = {
            "calories": 0.0,
            "proteinGrams": 0.0,
            "aminoAcidsMilligrams": {}
        }
        item_details = []

        for ing in ai_result.get("ingredients", []):
            usda_name = ing["usda_name_en"]
            weight = float(ing["estimated_weight_grams"])
            ratio = weight / 100.0
            usda_data = find_best_usda_match(usda_name)

            if usda_data:
                nutrition = usda_data.get("per_100g", {})
                cal_calc = (nutrition.get("energy_kcal", 0.0) or 0.0) * ratio
                prot_calc = (nutrition.get("protein_g", 0.0) or 0.0) * ratio
                total_summary["calories"] += cal_calc
                total_summary["proteinGrams"] += prot_calc

                usda_aminos = nutrition.get("amino_acids_mg", {})
                item_aminos = {}
                for aa_name, aa_value in usda_aminos.items():
                    aa_mg = (aa_value or 0.0) * ratio
                    item_aminos[aa_name] = round(aa_mg, 1)
                    total_summary["aminoAcidsMilligrams"][aa_name] = (
                        total_summary["aminoAcidsMilligrams"].get(aa_name, 0.0) + aa_mg
                    )

                item_details.append({
                    "chineseName": ing["chinese_name"],
                    "usdaName": usda_data.get("food_name"),
                    "weightGrams": weight,
                    "proteinGrams": round(prot_calc, 2),
                    "aminoAcids": item_aminos
                })
            else:
                item_details.append({
                    "chineseName": ing["chinese_name"],
                    "usdaName": usda_name,
                    "weightGrams": weight,
                    "proteinGrams": 0.0,
                    "aminoAcids": {}
                })

        total_summary["calories"] = round(total_summary["calories"], 1)
        total_summary["proteinGrams"] = round(total_summary["proteinGrams"], 2)
        for aa in total_summary["aminoAcidsMilligrams"]:
            total_summary["aminoAcidsMilligrams"][aa] = round(total_summary["aminoAcidsMilligrams"][aa], 1)

        final_record = {
            "mealDescription": ai_result.get("meal_description", ""),
            "timestamp": firestore.SERVER_TIMESTAMP,
            "totalSummary": total_summary,
            "items": item_details
        }
        _, doc_ref = db.collection("food_analyses").add(final_record)

        return {
            "documentId": doc_ref.id,
            "mealDescription": ai_result.get("meal_description", ""),
            "totalSummary": total_summary,
            "items": item_details
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
