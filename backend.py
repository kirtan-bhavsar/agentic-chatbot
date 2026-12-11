from langchain.chat_models import init_chat_model
from typing import Any, TypedDict, Annotated
from pydantic import BaseModel
from langchain_core.messages import BaseMessage
from langgraph.graph import add_messages
from langchain_tavily import TavilySearch
from langchain.tools import tool
from langgraph.prebuilt import ToolNode,tools_condition
import requests
import os
from langgraph.graph import StateGraph, START,END
from langgraph.checkpoint.sqlite import SqliteSaver
import sqlite3
from dotenv import load_dotenv
from langchain.embeddings import init_embeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langgraph.types import interrupt,Command
# get_stock_price, get_weather, search_tool
# stock price from alphavantage

load_dotenv();

connection = sqlite3.connect("chatbot_in_folder_db.db",check_same_thread=False);
checkpoint = SqliteSaver(connection);

llm = init_chat_model("openai:gpt-4o-mini");
embeddings = init_embeddings("openai:text-embedding-3-small");

class State(TypedDict):
    messages: Annotated[list[BaseMessage],add_messages]

# tavily search tool can be defined without tool decorator
search_tool = TavilySearch(
    max_results=5,
    topic="general",
    search_depth="advanced"
)

# get weather tool
@tool
def get_current_weather(location: str) -> str:
    """
    Get the current real-time weather for a given city or location.

    Args:
        location: City or location name, for example:
                  "Dhaka", "London, UK", or "New York, US".

    Returns:
        A formatted current weather report.
    """

    api_key = os.getenv("OPENWEATHER_API_KEY")

    if not api_key:
        return (
            "Weather API key is missing. "
            "Set the OPENWEATHER_API_KEY environment variable."
        )

    try:
        # Step 1: Convert the location name into latitude and longitude
        geocoding_url = "https://api.openweathermap.org/geo/1.0/direct"

        geocoding_params = {
            "q": location,
            "limit": 1,
            "appid": api_key,
        }

        geo_response = requests.get(
            geocoding_url,
            params=geocoding_params,
            timeout=10,
        )
        geo_response.raise_for_status()

        locations: list[dict[str, Any]] = geo_response.json()

        if not locations:
            return f"Could not find the location: {location}"

        latitude = locations[0]["lat"]
        longitude = locations[0]["lon"]
        resolved_name = locations[0].get("name", location)
        country = locations[0].get("country", "")
        state = locations[0].get("state", "")

        # Step 2: Get current weather using latitude and longitude
        weather_url = "https://api.openweathermap.org/data/2.5/weather"

        weather_params = {
            "lat": latitude,
            "lon": longitude,
            "appid": api_key,
            "units": "metric",
        }

        weather_response = requests.get(
            weather_url,
            params=weather_params,
            timeout=10,
        )
        weather_response.raise_for_status()

        weather_data = weather_response.json()

        temperature = weather_data["main"]["temp"]
        feels_like = weather_data["main"]["feels_like"]
        humidity = weather_data["main"]["humidity"]
        pressure = weather_data["main"]["pressure"]
        description = weather_data["weather"][0]["description"]
        wind_speed = weather_data.get("wind", {}).get("speed", "N/A")
        visibility_meters = weather_data.get("visibility")

        visibility_km = (
            round(visibility_meters / 1000, 1)
            if visibility_meters is not None
            else "N/A"
        )

        location_parts = [resolved_name]

        if state:
            location_parts.append(state)

        if country:
            location_parts.append(country)

        display_location = ", ".join(location_parts)

        return (
            f"Current weather in {display_location}:\n"
            f"- Condition: {description.title()}\n"
            f"- Temperature: {temperature}°C\n"
            f"- Feels like: {feels_like}°C\n"
            f"- Humidity: {humidity}%\n"
            f"- Pressure: {pressure} hPa\n"
            f"- Wind speed: {wind_speed} m/s\n"
            f"- Visibility: {visibility_km} km"
        )

    except requests.Timeout:
        return "The weather service request timed out. Please try again."

    except requests.HTTPError as error:
        status_code = error.response.status_code if error.response else "unknown"

        if status_code == 401:
            return "The OpenWeather API key is invalid or inactive."

        return f"Weather API returned an HTTP error: {status_code}"

    except requests.RequestException as error:
        return f"Could not connect to the weather service: {error}"

    except (KeyError, TypeError, ValueError) as error:
        return f"Unexpected weather API response: {error}"


# get stock price tool
@tool
def get_stock_price(symbol: str) -> dict:
    """
    Fetch latest stock price for a given symbol (e.g. 'AAPL', 'TSLA') 
    using Alpha Vantage with API key in the URL.
    """
    url = f"https://www.alphavantage.co/query?function=GLOBAL_QUOTE&symbol={symbol}&apikey=EK9U9BJBFU3D4A2Z"
    r = requests.get(url)
    return r.json()

def ingest_doc(file_path):
    # loading the docs
    loader = PyPDFLoader(file_path)

    file = loader.load();
    # splitting the loaded file into chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=200);
    chunks = text_splitter.split_documents(file);

    # # converting the chunks into embeddings and storing them in the vector db
    # embeddings = init_embeddings("openai:text-embedding-3-small");
    vector_store = FAISS.from_documents(chunks,embeddings);
    vector_store.save_local("embedding_db");

def get_retriever():
    vector_store = FAISS.load_local(
        folder_path="embedding_db",
        embeddings=embeddings,
        allow_dangerous_deserialization=True
    );
    retriever = vector_store.as_retriever(search_type="similarity",search_kwargs={"k":4});
    return retriever;

@tool
def rag_tool(query:str):
    """
    This tool is used to answer the user's query based on any pdf document that they have provided. Do not use this tool if the user query does not have anything related to the document.
    """
    retriever = get_retriever();
    retrievals = retriever.invoke(query);
    answer = "";
    for index,entry in  enumerate(retrievals):
        answer += f"{index+1}.) {entry.page_content} \n"
    return answer;

@tool
def buy_stocks(quantity: int, stock: str):
    """
    This is a mock simulation of stock purchasing tool.
    Note : Here there is no actual API configured, just a tool to call when a stock purchains has been requested. 
    """
    decision = interrupt(f"Are you sure you want to buy {quantity} stocks of {stock}");

    if decision.lower() == "yes":
        return{
            "status":"success",
            "message":f"Successfully bought {quantity} stocks of {stock}",
            "quantity":quantity,
            "stock":stock,
        }
    else :
        return{
                "status":"failure",
                "message":"Stock purchase denied.",
        }
    
    
tools = [get_current_weather,get_stock_price,search_tool,rag_tool,buy_stocks];

llm_with_tools = llm.bind_tools(tools);

def chat_node(state:State):
    messages = state["messages"];
    response = llm_with_tools.invoke(messages);
    return {"messages": [response]}

tool_node = ToolNode(tools);

graph_builder = StateGraph(State);

graph_builder.add_node("chat_node", chat_node);
graph_builder.add_node("tools", tool_node);

graph_builder.add_edge(START, "chat_node");
# tools_condition returns "tools" or "__end__". Map "tools" onto this graph's node name.
graph_builder.add_conditional_edges(
    "chat_node",
    tools_condition
);
graph_builder.add_edge("tools", "chat_node");
graph_builder.add_edge("chat_node", END);

chatbot = graph_builder.compile(checkpointer=checkpoint);  


def get_all_threads():

    threads = set();
    for thread in checkpoint.list(None):
        threads.add(thread.config["configurable"]["thread_id"]);
    return(list(threads));

# if __name__ == "__main__":

#     while True:
#         prompt = input("Human :");

#         print(prompt);

#         config = {
#             "configurable":{"thread_id":"demo_hitl_1234"}
#         }

#         result = chatbot.invoke({
#             "messages":[
#                 {
#                     "role":"user",
#                     "content":prompt
#                 }
#             ]
#         },
#         config=config
#         )

#         # print("response",response);

#         interrupts = result.get("__interrupt__",[]);

#         if interrupts:
#             print(interrupts);
#             message = interrupts[0].value;
#             print(message)
#             interrupt_input = input("Yes/No : ");
#             result = chatbot.invoke(
#                 Command(resume = interrupt_input),
#                 config=config
#             )

#         print(result["messages"][-1].content);