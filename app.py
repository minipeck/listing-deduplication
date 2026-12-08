from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Сравнить объявления")
st.title("Это повторная публикация?")
path = Path("artifacts/model.joblib")
if not path.is_file():
    st.info("Сначала обучите модель командой python train.py")
    st.stop()


@st.cache_resource
def load_model(filename, modified):
    return joblib.load(filename)


features, model, columns, threshold = load_model(path, path.stat().st_mtime_ns)
with st.form("pair"):
    items = []
    for i, col in enumerate(st.columns(2)):
        with col:
            st.subheader(f"Объявление {i + 1}")
            title = st.text_input("Заголовок", key=f"title{i}")
            description = st.text_area("Описание", key=f"desc{i}")
            price = st.number_input("Цена, ₽", min_value=0, value=None, key=f"price{i}")
            items.append(dict(title=title, description=description, price=price))
    submitted = st.form_submit_button("Сравнить")
if submitted:
    if not all(item["title"].strip() for item in items):
        st.warning("Введите оба заголовка.")
        st.stop()
    x = features.transform(pd.DataFrame(items), pd.DataFrame({"itemID_1": [0], "itemID_2": [1]}))
    score = model.predict_proba(x[columns])[0, 1]
    st.metric("Оценка сходства моделью", f"{score:.3f}")
    if threshold is not None:
        st.write("Пара отмечена для проверки." if score >= threshold else "Оценка ниже порога проверки.")
    st.caption("Признаки пары")
    st.dataframe(x.rename(columns={"title_words":"Слова заголовков","description_words":"Слова описаний",
                                    "title_chars":"Фрагменты слов","number_overlap":"Совпадение чисел",
                                    "log_price_gap":"Разница логарифмов цен"}), hide_index=True)
