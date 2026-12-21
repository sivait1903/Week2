import os
import io
import base64
import streamlit as st
from typing import List
from concurrent.futures import ThreadPoolExecutor
from pydantic import BaseModel, Field
from dotenv import load_dotenv, find_dotenv
from PIL import Image, ImageOps

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser, PydanticOutputParser
from langchain_core.messages import HumanMessage, AIMessage
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from openai import OpenAI

load_dotenv(find_dotenv(), override=True)
API_KEY = os.getenv("OPENAI_API_KEY")
CHAT_MODEL = "gpt-4.1-mini"
EMBED_MODEL = os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")
IMAGE_MODEL = os.getenv("OPENAI_IMAGE_MODEL", "gpt-image-2.6-flare")
IMAGE_FALLBACKS = list(dict.fromkeys([IMAGE_MODEL, "gpt-image-2.6-sunburst", "gpt-image-2.6-flare"]))
PASSPORT_SIZE = (413, 531)   # 35x45 mm @ 300 dpi
DISPLAY_WIDTH = 200

st.set_page_config(page_title="Healthy Meal Planner", page_icon="🥗", layout="wide")
if not API_KEY:
    st.error("OPENAI_API_KEY not found in .env")
    st.stop()

MEALS = {
    ("veg", "breakfast"): ["Vegetable oats upma with peas and carrots", "Moong dal chilla with mint chutney",
        "Greek yogurt parfait with berries and nuts", "Ragi dosa with sambar", "Avocado whole-wheat toast with seeds"],
    ("veg", "lunch"): ["Quinoa vegetable pulao with raita", "Chickpea spinach curry with brown rice",
        "Paneer tikka salad bowl", "Dal tadka with multigrain roti and sauteed greens", "Rajma with cucumber salad"],
    ("veg", "dinner"): ["Grilled tofu with stir-fried vegetables", "Vegetable lentil soup with whole-grain bread",
        "Palak paneer with one roti", "Mixed vegetable khichdi with curd", "Zucchini noodles with tomato basil sauce"],
    ("nonveg", "breakfast"): ["Egg white veggie omelette with whole-wheat toast", "Boiled eggs with avocado and sprouts",
        "Chicken and spinach breakfast wrap", "Smoked salmon on rye toast", "Scrambled eggs with mushrooms and tomatoes"],
    ("nonveg", "lunch"): ["Grilled chicken breast with quinoa and broccoli", "Fish curry with brown rice",
        "Chicken salad bowl with olive oil dressing", "Tandoori chicken with mint chutney and salad",
        "Egg curry with multigrain roti"],
    ("nonveg", "dinner"): ["Baked salmon with asparagus and lemon", "Chicken vegetable clear soup",
        "Grilled fish with sauteed greens", "Turkey and vegetable stir-fry", "Lean chicken tikka with cucumber salad"],
}

def build_docs() -> List[Document]:
    return [Document(page_content=dish, metadata={"diet": d, "meal": m})
            for (d, m), dishes in MEALS.items() for dish in dishes]

@st.cache_resource(show_spinner="Building FAISS index...")
def get_vectorstore(embed_model: str):
    emb = OpenAIEmbeddings(model=embed_model, api_key=API_KEY)
    path = f"faiss_index_{embed_model}"
    if os.path.exists(path):
        return FAISS.load_local(path, emb, allow_dangerous_deserialization=True)
    vs = FAISS.from_documents(build_docs(), emb)
    vs.save_local(path)
    return vs

class DayPlan(BaseModel):
    day: int
    dish: str
    calories: int = Field(description="approx calories")
    why_healthy: str

class WeekPlan(BaseModel):
    days: List[DayPlan]

parser = PydanticOutputParser(pydantic_object=WeekPlan)

plan_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a nutritionist. Use ONLY the dishes from the context. "
               "Diet: {diet}. Meal: {meal}. Give exactly {days} days, one distinct "
               "dish per day (reuse only if fewer dishes than days).\n{format_instructions}"),
    ("placeholder", "{history}"),
    ("human", "Context dishes:\n{context}\n\nCreate my {days}-day healthy {meal} plan."),
])
stream_prompt = ChatPromptTemplate.from_messages([
    ("system", "Write a short, friendly summary of this {days}-day healthy {diet} {meal} "
               "plan with a nutrition tip per day."),
    ("human", "{plan}"),
])

llm = ChatOpenAI(model=CHAT_MODEL, temperature=0.4, streaming=True, api_key=API_KEY)
plan_chain = plan_prompt | llm | parser
stream_chain = stream_prompt | llm | StrOutputParser()

@st.cache_resource
def image_cache() -> dict:
    return {}

def to_passport(raw: bytes) -> bytes:
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    img = ImageOps.fit(img, PASSPORT_SIZE, Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=80, optimize=True)
    return buf.getvalue()

def generate_image(dish: str) -> bytes:
    client = OpenAI(api_key=API_KEY)
    prompt = (f"Close-up professional food photo of {dish}, centered, plated, "
              f"natural light, simple background")
    last_err = None
    for model in IMAGE_FALLBACKS:
        for extra in ({"quality": "low", "output_format": "jpeg", "output_compression": 60}, {}):
            try:
                r = client.images.generate(model=model, prompt=prompt,
                                           size="1024x1024", n=1, **extra)
                item = r.data[0]
                if getattr(item, "b64_json", None):
                    return to_passport(base64.b64decode(item.b64_json))
                if getattr(item, "url", None):
                    import requests
                    return to_passport(requests.get(item.url, timeout=60).content)
            except Exception as e:
                last_err = e
    raise RuntimeError(f"Image generation failed: {last_err}")

def get_image(dish: str):
    cache = image_cache()
    if dish in cache:
        return cache[dish]
    try:
        cache[dish] = generate_image(dish)
        return cache[dish]
    except Exception as e:
        return e

def get_images_parallel(dishes: List[str]) -> dict:
    unique = list(dict.fromkeys(dishes))
    with ThreadPoolExecutor(max_workers=min(len(unique), 6)) as ex:
        results = list(ex.map(get_image, unique))
    return dict(zip(unique, results))

# ---------- UI ----------
st.title("🥗 Healthy Meal Planner")
st.caption("Personalised healthy meal plans with dish images")

if "history" not in st.session_state:
    st.session_state.history = []

with st.sidebar:
    diet = st.radio("Diet", ["veg", "nonveg"],
                    format_func=lambda x: "🥦 Veg" if x == "veg" else "🍗 Non-Veg")
    meal = st.selectbox("Meal", ["breakfast", "lunch", "dinner"])
    days = st.slider("Days", 1, 7, 5)
    go = st.button("Generate plan", type="primary")
    if st.button("Clear history"):
        st.session_state.history = []

if go:
    vs = get_vectorstore(EMBED_MODEL)
    retriever = vs.as_retriever(
        search_kwargs={"k": 5, "filter": {"diet": diet, "meal": meal}, "fetch_k": 50})
    docs = retriever.invoke(f"healthy {diet} {meal}")
    context = "\n".join(f"- {d.page_content}" for d in docs)

    try:
        with st.spinner("Creating your plan..."):
            plan: WeekPlan = plan_chain.invoke({
                "diet": diet, "meal": meal, "days": days, "context": context,
                "history": st.session_state.history,
                "format_instructions": parser.get_format_instructions(),
            })
    except Exception as e:
        st.error(f"OpenAI request failed: {e}")
        st.stop()

    with st.spinner("Generating dish images..."):
        images = get_images_parallel([d.dish for d in plan.days])

    st.subheader(f"{days}-day healthy {meal} plan ({'Veg' if diet == 'veg' else 'Non-Veg'})")
    cols = st.columns(min(days, 5))
    for i, d in enumerate(plan.days):
        with cols[i % len(cols)]:
            st.markdown(f"**Day {d.day}: {d.dish}**")
            img = images[d.dish]
            if isinstance(img, Exception):
                st.warning(f"Image failed: {img}")
            else:
                st.image(img, width=DISPLAY_WIDTH)
            st.caption(f"~{d.calories} kcal · {d.why_healthy}")

    st.subheader("Nutrition notes (streaming)")
    summary = st.write_stream(stream_chain.stream({
        "days": days, "diet": diet, "meal": meal, "plan": plan.model_dump_json()}))

    st.session_state.history += [
        HumanMessage(content=f"{days}-day {diet} {meal} plan"),
        AIMessage(content=summary),
    ]