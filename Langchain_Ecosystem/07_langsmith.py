#Step 1: Get a free LangSmith key
#Go to **https://smith.langchain.com** and sign up (free).
#Open Settings → API Keys and create a key.
#Copy the key — you'll use it below.

#Step 2: Install
#In the terminal:
#pip install langsmith langchain langchain-openai

#Step 3: Connect by setting 4 environment variables
#LangSmith turns on automatically when these are set. You can set them in PowerShell before starting Jupyter:

from dotenv import load_dotenv
import os
load_dotenv()
myapi_key = os.getenv("OPENAI_API_KEY")
print("API key loaded:", bool(myapi_key))
my_langsmith_key = os.getenv("LANGSMITH_API_KEY")
print("LangSmith key loaded:", bool(my_langsmith_key))


# Turn LangSmith tracking ON
os.environ["LANGSMITH_TRACING"] = "true"
os.environ["LANGSMITH_PROJECT"] = "my1st"     # any name you like
print("LangSmith is connected!")


#Step 4: Run a LangChain chain — it is traced automatically
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

prompt = ChatPromptTemplate.from_template("Explain {topic} in one simple sentence.")
model = ChatOpenAI(model="gpt-4o-mini")
chain = prompt | model | StrOutputParser()


# This run is automatically recorded in LangSmith.
print(chain.invoke({"topic": "physics"}))

#Step 5: Track your OWN functions with @traceable
from langsmith import traceable

@traceable
def make_greeting(name):
    return f"Hello {name}, welcome to GenAI!"
# This call is now recorded in LangSmith as its own step.
print(make_greeting("SK"))


#Step 6: Track the raw OpenAI client with wrap_openai
from openai import OpenAI
from langsmith.wrappers import wrap_openai

# wrap_openai is the ONLY change needed for tracking.
client = wrap_openai(OpenAI())

response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "Say hello in one word."}],
)

print(response.choices[0].message.content)
