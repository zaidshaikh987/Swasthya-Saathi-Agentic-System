"""
LangGraph State Graph for SwasthyaSaathi AI Agent.

Wires all node functions into a single sequential pipeline:

  START → collect_symptoms ──┐
               ↑ (loop)      │
               └──────────────┘ (if more questions needed)
                              │ (all questions done)
                              ↓
                     classify_severity
                      ├── (EMERGENCY) → handle_emergency → END
                      └── (MILD/MOD)  → analyze_symptoms
                                           → suggest_remedies
                                              → connect_doctor → END

Exposes:
  - run_initial_assessment(message) — for /start endpoint
  - run_follow_up(message, session_state) — for /respond endpoint
  - run_complete_assessment(session_state) — for /complete endpoint
"""

import logging

from langgraph.graph import StateGraph, END

from app.agents.state import AgentState
from app.agents.nodes import (
    collect_symptoms,
    classify_severity,
    analyze_symptoms_node,
    suggest_remedies,
    connect_doctor,
    handle_emergency,
)

logger = logging.getLogger(__name__)


# ─── Routing Functions ────────────────────────────────────

def _route_after_collect(state: AgentState) -> str:
    """Route after symptom collection: continue collecting or classify."""
    next_step = state.get("next_step", "collect")

    # If emergency was detected early, go straight to emergency
    if state.get("is_emergency") and next_step != "classify":
        return "classify_severity"

    if next_step == "classify":
        return "classify_severity"
    else:
        return END  # Return response to user, wait for next input


def _route_after_classify(state: AgentState) -> str:
    """Route after classification: emergency or analysis."""
    if state.get("is_emergency"):
        return "handle_emergency"
    else:
        return "analyze_symptoms"


# ─── Build the Graph ──────────────────────────────────────

def _build_graph() -> StateGraph:
    """Build and compile the LangGraph state graph."""
    graph = StateGraph(AgentState)

    # Add all nodes
    graph.add_node("collect_symptoms", collect_symptoms)
    graph.add_node("classify_severity", classify_severity)
    graph.add_node("analyze_symptoms", analyze_symptoms_node)
    graph.add_node("suggest_remedies", suggest_remedies)
    graph.add_node("connect_doctor", connect_doctor)
    graph.add_node("handle_emergency", handle_emergency)

    # Set entry point
    graph.set_entry_point("collect_symptoms")

    # Add conditional edges
    graph.add_conditional_edges(
        "collect_symptoms",
        _route_after_collect,
        {
            "classify_severity": "classify_severity",
            END: END,
        },
    )

    graph.add_conditional_edges(
        "classify_severity",
        _route_after_classify,
        {
            "handle_emergency": "handle_emergency",
            "analyze_symptoms": "analyze_symptoms",
        },
    )

    # Sequential edges for the normal flow
    graph.add_edge("analyze_symptoms", "suggest_remedies")
    graph.add_edge("suggest_remedies", "connect_doctor")
    graph.add_edge("connect_doctor", END)
    graph.add_edge("handle_emergency", END)

    return graph.compile()


# Cache the compiled graph
_compiled_graph = None


def _get_graph():
    """Get or create the compiled graph (singleton)."""
    global _compiled_graph
    if _compiled_graph is None:
        logger.info("Building LangGraph state graph...")
        _compiled_graph = _build_graph()
        logger.info("LangGraph state graph built successfully.")
    return _compiled_graph


# ═══════════════════════════════════════════════════════════
# PUBLIC API
# ═══════════════════════════════════════════════════════════

def run_initial_assessment(message: str) -> dict:
    """
    Run the initial symptom assessment.
    Called by /api/symptom-agent/start.

    This runs the graph with the patient's first message.
    The graph will:
      1. Identify symptom category
      2. Check for immediate emergency (via DistilBERT)
      3. Generate the first follow-up question
          OR trigger emergency response if critical

    Args:
        message: Patient's initial symptom description.

    Returns:
        dict with agent_response, is_emergency, category, severity, etc.
    """
    graph = _get_graph()

    initial_state: AgentState = {
        "patient_message": message,
        "initial_message": message,
        "conversation_history": [],
        "identified_symptoms": [],
        "questions_asked": [],
        "current_question_index": 0,
        "extracted_data": {},
        "red_flags": [],
        "is_emergency": False,
        "severity": None,
        "distilbert_score": 0.0,
        "next_step": "collect",
        "current_node": "",
        "total_questions": 0,
    }

    # Run the graph
    result = graph.invoke(initial_state)

    return {
        "agent_response": result.get("agent_response", ""),
        "is_emergency": result.get("is_emergency", False),
        "emergency_reason": result.get("emergency_reason"),
        "category": result.get("category"),
        "severity": result.get("severity"),
        "identified_symptoms": result.get("identified_symptoms", []),
        "distilbert_score": result.get("distilbert_score", 0.0),
        "questions_asked": result.get("questions_asked", []),
        "current_question_index": result.get("current_question_index", 0),
        "extracted_data": result.get("extracted_data", {}),
        "red_flags": result.get("red_flags", []),
        "total_questions": result.get("total_questions", 0),
        "next_step": result.get("next_step", "collect"),
        "triage_result": result.get("triage_result"),
        "remedies": result.get("remedies", []),
        "recommendations": result.get("recommendations", []),
        "warning_signs": result.get("warning_signs", []),
    }


def run_follow_up(message: str, session_state: dict) -> dict:
    """
    Process a follow-up response from the patient.
    Called by /api/symptom-agent/{session_id}/respond.

    Resumes the graph with the existing session state
    and the patient's new message.

    Args:
        message: Patient's response to the last question.
        session_state: Previous conversation state from the session.

    Returns:
        dict with agent_response, updated state, etc.
    """
    graph = _get_graph()

    # Rebuild state from session
    state: AgentState = {
        "patient_message": message,
        "initial_message": session_state.get("initial_message", ""),
        "conversation_history": session_state.get("conversation_history", []),
        "category": session_state.get("category"),
        "identified_symptoms": session_state.get("identified_symptoms", []),
        "questions_asked": session_state.get("questions_asked", []),
        "current_question_index": session_state.get("current_question_index", 0),
        "extracted_data": session_state.get("extracted_data", {}),
        "red_flags": session_state.get("red_flags", []),
        "is_emergency": session_state.get("is_emergency", False),
        "severity": session_state.get("severity"),
        "distilbert_score": session_state.get("distilbert_score", 0.0),
        "next_step": "collect",  # Start from collection node
        "current_node": "",
        "total_questions": session_state.get("total_questions", 0),
    }

    # Run the graph
    result = graph.invoke(state)

    return {
        "agent_response": result.get("agent_response", ""),
        "is_emergency": result.get("is_emergency", False),
        "emergency_reason": result.get("emergency_reason"),
        "category": result.get("category"),
        "severity": result.get("severity"),
        "identified_symptoms": result.get("identified_symptoms", []),
        "distilbert_score": result.get("distilbert_score", 0.0),
        "questions_asked": result.get("questions_asked", []),
        "current_question_index": result.get("current_question_index", 0),
        "extracted_data": result.get("extracted_data", {}),
        "red_flags": result.get("red_flags", []),
        "total_questions": result.get("total_questions", 0),
        "next_step": result.get("next_step", "collect"),
        "triage_result": result.get("triage_result"),
        "remedies": result.get("remedies", []),
        "recommendations": result.get("recommendations", []),
        "warning_signs": result.get("warning_signs", []),
    }


def run_complete_assessment(session_state: dict) -> dict:
    """
    Force-complete the assessment and run through classification,
    analysis, remedies, and doctor/emergency nodes.
    Called by /api/symptom-agent/{session_id}/complete.

    Args:
        session_state: Current conversation state.

    Returns:
        dict with full triage results, remedies, recommendations.
    """
    graph = _get_graph()

    state: AgentState = {
        "patient_message": "",
        "initial_message": session_state.get("initial_message", ""),
        "conversation_history": session_state.get("conversation_history", []),
        "category": session_state.get("category"),
        "identified_symptoms": session_state.get("identified_symptoms", []),
        "questions_asked": session_state.get("questions_asked", []),
        "current_question_index": session_state.get("current_question_index", 0),
        "extracted_data": session_state.get("extracted_data", {}),
        "red_flags": session_state.get("red_flags", []),
        "is_emergency": session_state.get("is_emergency", False),
        "severity": session_state.get("severity"),
        "distilbert_score": session_state.get("distilbert_score", 0.0),
        "next_step": "classify",  # Skip collection, go straight to classify
        "current_node": "",
        "total_questions": session_state.get("total_questions", 0),
    }

    result = graph.invoke(state)

    return {
        "agent_response": result.get("agent_response", ""),
        "is_emergency": result.get("is_emergency", False),
        "severity": result.get("severity", "moderate"),
        "triage_result": result.get("triage_result", {}),
        "remedies": result.get("remedies", []),
        "recommendations": result.get("recommendations", []),
        "warning_signs": result.get("warning_signs", []),
        "urgency_score": result.get("urgency_score", 5),
    }
