import os

os.environ["CREWAI_DISABLE_TELEMETRY"] = "true"

import streamlit as st
from crewai import Agent, Crew, LLM, Task
from dotenv import load_dotenv
from google.genai.errors import APIError

load_dotenv()

STORY_TYPES = {
    "Adventure": "Adventure",
    "Mystery": "Mystery",
    "Funny": "Funny",
    "Scary": "Scary",
}

st.set_page_config(
    page_title="My Story Book Creator",
    page_icon="📚",
    layout="wide",
)

st.title("My Story Book Creator")

with st.sidebar:
    st.header("Story Details")
    hero_name = st.text_input("Hero Name", placeholder="Enter the hero's name")
    story_type = st.selectbox("Story Type", list(STORY_TYPES.keys()))
    power = st.text_input("Hero Power", placeholder="e.g. flying, invisibility")
    place = st.text_input("Story Place", placeholder="e.g. magical forest")


def build_story(hero_name: str, story_type: str, power: str, place: str):
    load_dotenv(override=True)

    llm = LLM(
        model="gemini/gemini-2.5-flash",
        api_key=os.getenv("GEMINI_API_KEY"),
    )

    writer = Agent(
        role="writer",
        goal="make a kids story",
        backstory="writes simple stories for kids",
        llm=llm,
    )

    reviewer = Agent(
        role="review person",
        goal="check if story is okay",
        backstory="helps improve stories a bit",
        llm=llm,
    )

    final_editor = Agent(
        role="final editor",
        goal="finish the story",
        backstory="prepares the final version",
        llm=llm,
    )

    task1 = Task(
        description=(
            f"Write a {story_type} story for children with a hero named {hero_name} "
            f"who has the power of {power} in {place}."
        ),
        expected_output="story text",
        agent=writer,
    )

    task2 = Task(
        description="Review the story and suggest improvements for clarity, fun, and simplicity.",
        expected_output="feedback",
        agent=reviewer,
    )

    task3 = Task(
        description=(
            f"Create the final version of the {story_type} children's story for {hero_name} "
            f"using the review feedback. Keep it engaging and easy to read."
        ),
        expected_output="final story",
        agent=final_editor,
    )

    crew = Crew(
        agents=[writer, reviewer, final_editor],
        tasks=[task1, task2, task3],
        verbose=True,
    )

    return crew.kickoff()


if st.button("Generate Story"):
    hero_name = hero_name.strip() or "Hero"
    power = power.strip()
    place = place.strip()

    if not power:
        st.error("Please enter the hero's power.")
        st.stop()
    if not place:
        st.error("Please enter the story place.")
        st.stop()

    with st.spinner("Generating your story..."):
        try:
            result = build_story(hero_name, STORY_TYPES[story_type], power, place)
            st.subheader(f"{hero_name}'s Story")
            st.write(result)
        except APIError as exc:
            if "RESOURCE_EXHAUSTED" in str(exc):
                st.error("API rate limit exceeded. Wait a bit and try again.")
            else:
                st.error(f"API error: {exc}")
        except Exception as exc:
            st.error(f"An error occurred: {exc}")
