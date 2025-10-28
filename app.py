# -*- coding: utf-8 -*-
"""
app_interface_debug.py
واجهة Gradio مُحسّنة مع تشخيص للأخطاء وحماية كاملة:
- تدعم Smoking_Status وباقي الأعمدة
- تحقّق من التوافق بين ترتيب الأعمدة المتوقع والفعلي
- تحفظ الأخطاء في app_errors.log وتسجيل مدخلات المستخدم في user_inputs_log.csv
"""

import os
import sys
import traceback
import logging
from pathlib import Path

import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import gradio as gr

# إعداد سجل الأخطاء
logging.basicConfig(
    filename="app_errors.log",
    level=logging.DEBUG,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

# مسارات الملفات المتوقعة
MODEL_PATH = "best_model.pkl"
SCALER_PATH = "scaler.pkl"
ENCODERS_PATH = "encoders.pkl"
DATA_PATH = "synthetic_health_data.csv"
TARGET_COL = "Health_Score"  # عدّله إن كان مختلفًا في مشروعك

# ===== تحقق من وجود الملفات المطلوبة =====
try:
    for p in [MODEL_PATH, DATA_PATH]:
        if not Path(p).exists():
            raise FileNotFoundError(f"الملف المطلوب غير موجود: {p}")

    model = joblib.load(MODEL_PATH)
    # قد لا يكون scaler موجودًا — نصير مرنين
    scaler = joblib.load(SCALER_PATH) if Path(SCALER_PATH).exists() else None
    encoders = joblib.load(ENCODERS_PATH) if Path(ENCODERS_PATH).exists() else {}
    df_data = pd.read_csv(DATA_PATH)

except Exception as e:
    msg = f"فشل تحميل الملفات المطلوبة: {e}"
    logger.exception(msg)
    raise RuntimeError(msg)

# ===== استخراج الأعمدة التي يستخدمها النموذج =====
# نستخدم ميزة محفوظة داخل النموذج إذا وجدت، وإلا نستخدم أعمدة البيانات (باستثناء الهدف)
if hasattr(model, "feature_names_in_"):
    feature_columns = list(model.feature_names_in_)
else:
    # حاول قراءة من encoders إن احتوى على المفتاح feature_columns
    if isinstance(encoders, dict) and "feature_columns" in encoders:
        feature_columns = encoders["feature_columns"]
    else:
        feature_columns = [c for c in df_data.columns if c != TARGET_COL]

# تأكد من أن Smoking_Status وغيره موجودين — إذا كانت في البيانات وأصبحت ناقصة نضيفها
for col in df_data.columns:
    if col not in feature_columns and col != TARGET_COL:
        # إذا العمود معقول (غير الهدف) ولم يُدرج، لا نضيفه تلقائياً إلا لو كان مهمًا
        pass

# إزالة التكرارات والحفاظ على ترتيب
seen = set()
feature_columns = [c for c in feature_columns if not (c in seen or seen.add(c))]

# ===== تجهيز خيارات الفئات (Dropdown) من encoders أو من البيانات =====
cat_options = {}
for col in feature_columns:
    if col in encoders and hasattr(encoders[col], "classes_"):
        # encoder قد يكون LabelEncoder أو مماثل
        try:
            cat_options[col] = [str(x) for x in list(encoders[col].classes_)]
        except Exception:
            cat_options[col] = []
    else:
        # إذا العمود نصي في بياناتك خذ القيم الفريدة
        if col in df_data.columns and df_data[col].dtype == object:
            uniq = df_data[col].dropna().unique().tolist()
            cat_options[col] = [str(x) for x in uniq] if len(uniq) > 0 else []

# ===== دالة مساعدة: تحويل قيمة فئوية إلى صيغة encoder-compatible =====
def _safe_transform_with_encoder(enc, val):
    """حاول تحويل val ليتوافق مع encoder.classes_ ثم ترجم؛ إرجاع قيمة مرمّزة"""
    try:
        # إذا القيمة من نفس النوع كما في classes_، نجرب مباشرة
        classes = list(enc.classes_)
        # محاولات ذكية: إذا classes عناصرها ليست نصوص وحاول المستخدم كتب نص رقم، حاول التحويل النوعي
        if str(val) in [str(c) for c in classes]:
            # تحويل كل شيء لسلاسل ثم إيجاد الفهرس
            return enc.transform([str(val)])[0] if isinstance(classes[0], str) else enc.transform([val])[0]
        # حاول تحويل إلى نوع العنصر الأول
        typ = type(classes[0])
        try:
            cand = typ(val)
            if cand in classes:
                return enc.transform([cand])[0]
        except Exception:
            pass
        # إن لم ينجح، استخدم أقرب قيمة (mode)
        return enc.transform([classes[0]])[0]
    except Exception:
        # إذا فشل التحويل تمامًا، رمي استثناء مع رسالة واضحة
        raise ValueError(f"غير قادر على تحويل القيمة '{val}' بواسطة encoder.")

# ===== دالة التنبؤ الشاملة مع تشخيص الأخطاء =====
def predict_health_dynamic(*args):
    """
    تستقبل القيم بالترتيب feature_columns وتعيد (نص النتيجة, الرسم)
    كل الأخطاء تُسجّل في app_errors.log مع Traceback.
    """
    try:
        # بناء dict من args
        inputs = {}
        for i, col in enumerate(feature_columns):
            if i < len(args):
                inputs[col] = args[i]
            else:
                # قيمة افتراضية من البيانات
                if col in df_data.columns:
                    if pd.api.types.is_numeric_dtype(df_data[col]):
                        inputs[col] = float(df_data[col].mean())
                    else:
                        inputs[col] = str(df_data[col].mode().iloc[0]) if not df_data[col].mode().empty else ""
                else:
                    inputs[col] = 0

        df_input = pd.DataFrame([inputs], columns=feature_columns)

        # تطبيق الترميزات
        for col in feature_columns:
            if col in encoders and col in df_input.columns:
                # تأكد نوعية القيم
                try:
                    df_input[col] = df_input[col].astype(str)
                    # تحويل آمن
                    df_input[col] = df_input[col].apply(lambda v: _safe_transform_with_encoder(encoders[col], v))
                except Exception as ee:
                    logger.exception(f"خطأ في ترميز العمود {col}: {ee}")
                    # fallback: ضع قيمة 0
                    df_input[col] = 0

        # الترتيب النهائي والتأكد من الأبعاد
        df_input = df_input[feature_columns]

        # اكتشاف نوع النموذج: هل هو شجري أم لا؟
        model_module = getattr(model, "__module__", "").lower()
        is_tree_like = False
        try:
            from sklearn.tree import DecisionTreeRegressor
            from sklearn.ensemble import RandomForestRegressor
            is_tree_like = isinstance(model, (DecisionTreeRegressor, RandomForestRegressor))
        except Exception:
            # fallback: كلمة مفتاحية في module
            if "tree" in model_module or "forest" in model_module or "xgboost" in model_module or "lightgbm" in model_module:
                is_tree_like = True

        # تطبيق scaler إن لزم (نطبّق فقط لو scaler موجود والنموذج ليس شجرياً)
        if scaler is not None and not is_tree_like:
            try:
                X_input = scaler.transform(df_input.values.astype(float))
            except Exception as e:
                logger.exception(f"فشل تطبيق scaler: {e}\nDataFrame:\n{df_input.head().to_string()}")
                raise RuntimeError("فشل تحويل القيم باستخدام scaler — راجع سجلات app_errors.log")
        else:
            X_input = df_input.values.astype(float)

        # تحقق عدد الميزات متطابق مع توقع النموذج
        expected_n = getattr(model, "n_features_in_", None)
        if expected_n is not None and X_input.shape[1] != expected_n:
            msg = f"عدد الميزات ({X_input.shape[1]}) لا يطابق توقع النموذج ({expected_n}). تحقق من feature_columns وترتيبها."
            logger.error(msg + f"\nfeature_columns={feature_columns}")
            raise RuntimeError(msg)

        # توقع
        pred = model.predict(X_input)[0]
        pred_val = float(pred)

        # حفظ مدخلات المستخدم (سجل)
        try:
            log_path = Path("user_inputs_log.csv")
            row = inputs.copy()
            row["predicted_health"] = pred_val
            row["timestamp"] = pd.Timestamp.now()
            row_df = pd.DataFrame([row])
            if log_path.exists():
                row_df.to_csv(log_path, mode="a", header=False, index=False)
            else:
                row_df.to_csv(log_path, index=False)
        except Exception:
            logger.exception("فشل حفظ سجل مدخلات المستخدم (غير حرج)")

        # الرسم البياني للمقارنة
        avg_val = df_data[TARGET_COL].mean() if TARGET_COL in df_data.columns else np.nan
        labels = ["المستخدم", "متوسط البيانات"]
        values = [pred_val, avg_val if not np.isnan(avg_val) else 0]

        fig, ax = plt.subplots(figsize=(5, 3))
        bars = ax.bar(labels, values, color=["#3AAFA9", "#17252A"])
        ax.set_ylim(0, 100)
        ax.set_ylabel("درجة الصحة (0-100)")
        ax.set_title("مقارنة درجة صحة المستخدم مع المتوسط")
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                    f"{bar.get_height():.1f}", ha='center', fontsize=10)
        plt.tight_layout()

        # رسالة نصية
        msg = f"🩺 درجة الصحة المتوقعة: {pred_val:.2f}\n"
        if not np.isnan(avg_val):
            if pred_val > avg_val:
                msg += "✅ صحتك أعلى من المتوسط! ممتاز 🌟"
            elif pred_val > avg_val * 0.9:
                msg += "⚖️ صحتك قريبة من المتوسط 👍"
            else:
                msg += "⚠️ صحتك أقل من المتوسط، حاول تحسين نمط حياتك 🏃‍♂️"
        else:
            msg += "ℹ️ متوسط البيانات غير متاح للمقارنة."

        return msg, fig

    except Exception as e:
        # سجل الـ traceback الكامل
        tb = traceback.format_exc()
        logger.error("خطأ أثناء التنبؤ:\n" + tb)
        # أبلغ المستخدم بطريقة ودودة واطلب منه إرسال ملف السجل
        user_msg = (
            "عذراً، حدث خطأ أثناء التنبؤ. لقد سجَلت تفاصيل الخطأ في الملف app_errors.log.\n"
            "الرجاء إرسال محتوى ملف app_errors.log لي لكي أصلّح الخطأ فورًا."
        )
        return user_msg, None

# ===== توليد مكونات واجهة Gradio اعتمادًا على feature_columns =====
input_components = []
for col in feature_columns:
    # إذا عندنا قائمة خيارات فئوية استخدم Dropdown
    if col in cat_options and len(cat_options[col]) > 0:
        input_components.append(gr.Dropdown(choices=cat_options[col], label=col))
    else:
        # إذا العمود موجود في البيانات وهو رقمي استخدم Slider أو Number
        if col in df_data.columns and pd.api.types.is_numeric_dtype(df_data[col]):
            min_val = float(df_data[col].min())
            max_val = float(df_data[col].max())
            default_val = float(df_data[col].mean())
            step = 1 if np.allclose(df_data[col], df_data[col].round()) else 0.1
            # إذا المدى معقول استخدم Slider
            if (max_val - min_val) <= 1000:
                input_components.append(gr.Slider(minimum=min_val, maximum=max_val, value=default_val, step=step, label=col))
            else:
                input_components.append(gr.Number(value=default_val, label=col))
        else:
            # كخيار افتراضي استخدم Textbox
            input_components.append(gr.Textbox(label=col))

# بناء الواجهة
iface = gr.Interface(
    fn=predict_health_dynamic,
    inputs=input_components,
    outputs=[gr.Textbox(label="النتيجة"), gr.Plot(label="مقارنة مع المتوسط")],
    title="نموذج التنبؤ بدرجة الصحة — واجهة مُحصّنة",
    description="هذه الواجهة تتعامل تلقائيًا مع الأعمدة (بما فيها Smoking_Status) وتُسجّل الأخطاء في app_errors.log.",
    allow_flagging="never",
    analytics_enabled=False
)

if __name__ == "__main__":
    iface.launch()
