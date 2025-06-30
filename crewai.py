import streamlit as st
from typing import Type
from pydantic import BaseModel, Field
from crewai import Agent, Task, Crew, Process, LLM
from crewai.tools import BaseTool


# ---------- LLM Setup (Gemini) ----------
llm = LLM(
    model="gemini/gemini-2.0-flash",
    temperature=0.7,
    api_key="AIzaSyDpLFPHv3b6PzwbUrxXG1BuHzZlCkQVGhw"
)

# ---------- Tool Schemas ----------
class TextInput(BaseModel):
    input: str = Field(..., description="Input text")

# ---------- Custom Tools ----------
class FeatureNameTool(BaseTool):
    name: str = "FeatureNaming"
    description: str = "Generates product names and key features"
    args_schema: Type[BaseModel] = TextInput

    def _run(self, input: str) -> str:
        return (
            f"Generated for project: {input}\n"
            "Product Names:\n"
            "1. TaskFlow - Focuses on tasks\n"
            "2. FlowMate - Friendly branding\n"
            "3. Prodo - Productivity simplified\n"
            "\nPrioritized Features:\n"
            "- Smart Scheduling\n"
            "- Collaboration Dashboard\n"
            "- Task Prioritization\n"
            "- Custom Dashboards\n"
            "- Progress Analytics\n"
        )

class PrototypeRefineTool(BaseTool):
    name: str = "PrototypeRefiner"
    description: str = "Suggests UX/UI improvements"
    args_schema: Type[BaseModel] = TextInput

    def _run(self, input: str) -> str:
        return (
            f"Prototype feedback for: {input}\n"
            "- Reduce tap count in checkout flow\n"
            "- Add icon-based navigation\n"
            "- Improve contrast ratios for accessibility\n"
        )

class PitchDeckTool(BaseTool):
    name: str = "PitchDeckComposer"
    description: str = "Creates slides and script"
    args_schema: Type[BaseModel] = TextInput

    def _run(self, input: str) -> str:
        return (
            f"Pitch Deck for project: {input}\n"
            "Slides:\n"
            "1. Problem & Impact\n2. Target Audience\n3. Product Overview\n"
            "4. Execution Plan\n5. Business Model\n6. Demo Screens\n"
            "\nScript:\n[00:00] Intro... [01:00] Problem... [02:30] Solution... [03:00] End."
        )

class TestPlanTool(BaseTool):
    name: str = "UserTestingPlanner"
    description: str = "Creates a user testing plan"
    args_schema: Type[BaseModel] = TextInput

    def _run(self, input: str) -> str:
        return (
            f"User Testing Plan for: {input}\n"
            "Objectives:\n- Evaluate UX\n- Test key features\n- Collect qualitative feedback\n"
            "Recommended: 8 diverse users. Mode: Remote with video + survey."
        )

class FeedbackTool(BaseTool):
    name: str = "FeedbackRefiner"
    description: str = "Analyzes feedback and suggests improvements"
    args_schema: Type[BaseModel] = TextInput

    def _run(self, input: str) -> str:
        return (
            f"Refinement suggestions based on feedback:\n"
            "- Simplify UI flow\n- Add dark mode\n- Improve icon clarity\n"
        )

# Tool instances
tools = {
    "features": FeatureNameTool(),
    "prototype": PrototypeRefineTool(),
    "pitch": PitchDeckTool(),
    "test": TestPlanTool(),
    "feedback": FeedbackTool(),
}

# Agents
def create_agent(role, goal, tool=None):
    return Agent(
        role=role,
        goal=goal,
        backstory=f"Agent responsible for {goal.lower()}.",
        llm=llm,
        tools=[tool] if tool else [],
    )

feature_agent = create_agent("Feature Agent", "Generate product names and features", tools["features"])
prototype_agent = create_agent("Prototype Agent", "Refine UX/UI prototype", tools["prototype"])
pitch_agent = create_agent("Pitch Agent", "Generate pitch deck and script", tools["pitch"])
test_agent = create_agent("Testing Agent", "Create user testing plan", tools["test"])
feedback_agent = create_agent("Feedback Agent", "Refine based on user feedback", tools["feedback"])
manager = create_agent("Manager Agent", "Oversee and compile results")

# ---------- Streamlit UI ----------
st.set_page_config(page_title="Agentic Product Pitcher", layout="wide")
st.title("🚀 Agentic AI Product Development")

project_metadata = st.text_area("📌 Project Metadata (purpose, users, etc.)", height=150)
prototype_details = st.text_area("🎨 Prototype Details (UX/UI notes or links)", height=150)
feedback_data = st.text_area("🗣️ User Feedback", height=150)
run_button = st.button("🔁 Run Full Agent Pipeline")

if run_button:
    if not project_metadata or not prototype_details:
        st.error("Please fill in both Project Metadata and Prototype Details.")
    else:
        with st.spinner("🤖 Agents are working..."):
            task1 = Task(
                description=f"Generate product names and features based on: {project_metadata}",
                expected_output="Readable list of names and features",
                agent=feature_agent
            )
            task2 = Task(
                description=f"Refine UX/UI from: {prototype_details}",
                expected_output="List of 3+ improvements",
                agent=prototype_agent
            )
            task3 = Task(
                description="Write pitch deck and 3-minute script",
                expected_output="6 slides and 500-word script",
                agent=pitch_agent
            )
            task4 = Task(
                description=f"Create user testing strategy for project: {project_metadata}",
                expected_output="Objectives, testers, method",
                agent=test_agent
            )
            task5 = Task(
                description=f"Refine outputs using feedback: {feedback_data}",
                expected_output="3 improvement suggestions",
                agent=feedback_agent
            )

            crew = Crew(
                agents=[feature_agent, prototype_agent, pitch_agent, test_agent, feedback_agent],
                tasks=[task1, task2, task3, task4, task5],
                manager_agent=manager,
                process=Process.hierarchical
            )

            crew.verbose = True
            result = crew.kickoff()

        st.success("✅ Pipeline Complete!")
        st.subheader("📋 Final Output")
        st.text_area("Agent Output", result, height=500)
