#Step 1: Install and set your key
#In the terminal:
#pip install langchain langchain-openai
#Then set your OpenAI key (Windows PowerShell):
#env:openai_api_key = ""

#Step 2: Create the three pieces
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
import os
import gc

load_dotenv()

myapi_key = os.getenv("openai_api_key")

#1. Prompt: a template with a blank {topic} to fill in
prompt = ChatPromptTemplate.from_template("Explain {topic} in one simple sentence.")

#2. Model: the OpenAI chat model
model = ChatOpenAI(model="gpt-4o-mini", api_key = myapi_key)

#3. Output parser: turn the model's reply into plain text
output_parser = StrOutputParser()

print("All three pieces are ready!")


#Step 3: Join them into a chain
chain = prompt | model | output_parser
print("Chain is ready!")

#Step 4: Run the chain
answer = chain.invoke({"topic": "JavaScript"})
print(answer)


tip_prompt = ChatPromptTemplate.from_template(
    "Give one short, friendly tip for a beginner learning {skill}."
)

tip_chain = tip_prompt | model | output_parser

print(tip_chain.invoke({"skill": "HTML"}))