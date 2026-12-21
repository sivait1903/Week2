import os
from typing import List
from dotenv import load_dotenv, find_dotenv
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

load_dotenv(find_dotenv())

class Breakfast(BaseModel):
    name: str = Field(description="Dish name")
    calories: int = Field(description="Approx calories per serving")
    why_healthy: str = Field(description="One short sentence")

class Breakfasts(BaseModel):
    items: List[Breakfast] = Field(min_length=5, max_length=5)

llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0.4,
                 api_key=os.getenv("OPENAI_API_KEY"))

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a nutritionist. Be specific: name real dishes, not categories."),
    ("human", "Give exactly 5 healthy breakfast ideas under 400 calories each, "
              "with a mix of high-protein and high-fiber options."),
])

# 1) The message-object point: invoke() returns an AIMessage, not a str
msg = (prompt | llm).invoke({})
print(type(msg).__name__)   # AIMessage
print(msg.content)          # the actual text

# 2) The vague-ask point: a schema forces five concrete, typed items
result = (prompt | llm.with_structured_output(Breakfasts)).invoke({})
for i, b in enumerate(result.items, 1):
    print(f"{i}. {b.name} (~{b.calories} kcal): {b.why_healthy}")