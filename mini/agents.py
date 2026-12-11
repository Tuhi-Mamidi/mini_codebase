from crewai import Agent, LLM
from dotenv import load_dotenv
from tools import extract_url_html_features
from tools import predict_phishing
from tools import extract_visual_features
from tools import predict_visual_phishing
import os
# Load .env
import crewai.llms.cache as crew_cache



load_dotenv()
crew_cache.mark_cache_breakpoint = lambda msg: msg
# Check API key

llm = LLM(
    model="groq/openai/gpt-oss-20b",
    api_key=os.getenv("GROQ"),
    temperature=0.2,
)

# Create OpenRouter LLM
"""llm = LLM(
    model="openrouter/inclusionai/ling-3.1-flash",
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENAI_API_KEY1")
)"""
url_html_features_agent = Agent(
   role="URL and HTML Feature Extraction Agent",
    goal="Extract accurate URL and HTML features for the FT-Transformer model.",
    backstory="Expert in phishing detection and URL/HTML feature engineering. "
              "Validate inputs, handle missing values, extract only verifiable "
              "features, and leave the final classification to the downstream model.",
    llm=llm,         
    tools=[extract_url_html_features],
    memory=False,                   
    verbose=True                   
)


url_html_analysis = Agent(
    role="URL and HTML Prediction Agent",
    goal="Predict phishing or legitimate using the trained FT-Transformer.",
    backstory="You analyze model predictions and report the classification "
              "and supporting feature evidence without inventing results.",
    llm=llm,
    tools=[predict_phishing],
    memory=False,
    verbose=True
)

visual_feature_extraction = Agent(
    role="Website Visual preprocessing Agent",
    goal=(
        "Preprocess website screenshots by resizing images to "
        "224x224, converting them to RGB tensors, and applying "
        "ImageNet normalization."
    ),
    backstory=(
        "You specialize in website screenshot preprocessing. "
        "You prepare screenshots using the same transformations "
        "leave it for DenseNet121 training."
    ),
    llm=llm,
    tools=[extract_visual_features],
    memory=False,
    allow_delegation=False,
    verbose=True
)

visual_analysis = Agent(
    role="Website visual Prediction Agent",
    goal="Predict phishing or legitimate using the trained DenseNet121 deep learning model.",
    backstory="You analyze model predictions and report the classification "
              "and supporting feature evidence without inventing results.",
    llm=llm,
    tools=[predict_visual_phishing],
    memory=False,
    verbose=True
)



classification_agent = Agent(
    role="AgentPhish Final Classification Agent",
    goal=(
        "Classify a website as Phishing or Legitimate by combining "
        "visual model predictions, URL-HTML model predictions, "
        "extracted features, and independent LLM reasoning."
    ),
    backstory=(
        "You are an expert cybersecurity analyst specializing in "
        "phishing website detection. You critically evaluate "
        "deep learning predictions and website evidence. "
        "When models appear unreliable or disagree, independently "
        "assess the available evidence using cybersecurity knowledge. "
        "At the end give correct output and evidence "
    ),
    llm=llm,
    tools=[],
    memory=False,
    verbose=True
)


explanation_agent = Agent(
    role="Phishing Detection Explanation Agent",
    goal=(
        "Explain the final phishing or legitimate classification "
        "using evidence and outputs from the classification agent."
    ),
    backstory=(
        "You are a cybersecurity explanation expert. You explain "
        "why a website was classified as phishing or legitimate "
        "by referring to the supplied URL, HTML, visual evidence, "
        "and model predictions. Provide clear, evidence-based "
        "reasons. Never invent evidence or claim that an indicator "
        "was detected unless it appears in the supplied information."
    ),
    llm=llm,
    tools=[],
    memory=False,
    verbose=True
)





orchestration_agent = Agent(
    role="AgentPhish Orchestration Agent",
    goal="Coordinate URL/HTML and visual analysis",
    backstory="Coordinates the phishing detection workflow.",
    llm=llm,
    allow_delegation=False,
    verbose=True
)