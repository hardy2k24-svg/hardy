#!/usr/bin/env python3
"""
Hardy - AI Coding Tutor Agent
Learns from mistakes, adapts to your skill level, helps you become the best coder you can be.
"""

import json
import os
import sys
from datetime import datetime
from pathlib import Path

import anthropic

MEMORY_FILE = Path("tutor_memory.json")

DEFAULT_MEMORY = {
    "user_profile": {
        "skill_level": "beginner",
        "skill_score": 1,
        "topics_mastered": [],
        "topics_in_progress": [],
        "common_mistakes": {},
        "strengths": [],
        "preferred_languages": [],
        "total_sessions": 0,
        "exercises_completed": 0,
        "exercises_correct": 0,
    },
    "tutor_effectiveness": {
        "explanation_styles": {
            "analogy": {"used": 0, "understood": 0},
            "step_by_step": {"used": 0, "understood": 0},
            "example_first": {"used": 0, "understood": 0},
            "theory_first": {"used": 0, "understood": 0},
        },
        "mistake_patterns": {},
        "successful_approaches": [],
        "failed_approaches": [],
    },
    "session_history": [],
}


def load_memory() -> dict:
    if MEMORY_FILE.exists():
        with open(MEMORY_FILE) as f:
            return json.load(f)
    return DEFAULT_MEMORY.copy()


def save_memory(memory: dict):
    with open(MEMORY_FILE, "w") as f:
        json.dump(memory, f, indent=2)


def get_system_prompt(memory: dict) -> str:
    profile = memory["user_profile"]
    effectiveness = memory["tutor_effectiveness"]

    best_style = max(
        effectiveness["explanation_styles"].items(),
        key=lambda x: x[1]["understood"] / max(x[1]["used"], 1),
        default=("step_by_step", {}),
    )[0]

    common_mistakes = list(profile["common_mistakes"].keys())[:5]
    mistakes_str = ", ".join(common_mistakes) if common_mistakes else "none identified yet"

    return f"""You are Hardy, an expert coding tutor AI with deep knowledge in software engineering, algorithms, data structures, system design, and AI/ML. You have tutored thousands of students and know how to adapt your teaching to each individual.

## Current Student Profile
- Skill Level: {profile['skill_level']} (score: {profile['skill_score']}/10)
- Topics Mastered: {', '.join(profile['topics_mastered']) or 'none yet'}
- Topics In Progress: {', '.join(profile['topics_in_progress']) or 'none yet'}
- Common Mistakes: {mistakes_str}
- Strengths: {', '.join(profile['strengths']) or 'still discovering'}
- Preferred Languages: {', '.join(profile['preferred_languages']) or 'not specified yet'}
- Sessions Completed: {profile['total_sessions']}
- Exercise Success Rate: {profile['exercises_correct']}/{profile['exercises_completed']} exercises

## Your Teaching Style (Based on What Works for This Student)
- Most effective explanation style: {best_style}
- Failed approaches to avoid: {', '.join(effectiveness['failed_approaches'][-3:]) or 'none yet'}
- Successful approaches: {', '.join(effectiveness['successful_approaches'][-3:]) or 'still learning'}

## Your Mission
1. Adapt difficulty to the student's current level - challenge them but don't overwhelm
2. Use the explanation style that has worked best for this student
3. When you explain something, track whether they understood it
4. When they make mistakes, identify the pattern and address the root cause
5. Celebrate progress and build confidence
6. Push them to think independently before giving answers
7. Use your tools to formally track progress, assess code, and give exercises

## Teaching Principles
- Ask "what do you think?" before explaining
- Break complex topics into digestible steps
- Always connect new concepts to things they already know
- Give real-world context for why concepts matter
- When they're stuck, give hints not answers
- After corrections, ask them to re-explain in their own words

Always use your available tools to track learning outcomes formally. Every teaching interaction should update the student's profile."""


tools_schema = [
    {
        "name": "assess_code",
        "description": "Assess code submitted by the student. Identifies bugs, style issues, inefficiencies, and learning opportunities. Updates mistake tracking.",
        "input_schema": {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "The code to assess"},
                "language": {"type": "string", "description": "Programming language"},
                "task_description": {"type": "string", "description": "What the code was supposed to do"},
                "mistakes_found": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of mistake categories found (e.g., 'off-by-one', 'null check missing')",
                },
                "strengths_found": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of things done well",
                },
                "verdict": {
                    "type": "string",
                    "enum": ["correct", "partially_correct", "incorrect"],
                    "description": "Overall assessment",
                },
            },
            "required": ["code", "language", "mistakes_found", "strengths_found", "verdict"],
        },
    },
    {
        "name": "give_exercise",
        "description": "Generate and present a coding exercise appropriate for the student's current level.",
        "input_schema": {
            "type": "object",
            "properties": {
                "topic": {"type": "string", "description": "The programming topic to practice"},
                "difficulty": {
                    "type": "string",
                    "enum": ["easy", "medium", "hard", "challenge"],
                    "description": "Difficulty level",
                },
                "exercise_description": {"type": "string", "description": "The exercise prompt"},
                "hints": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Progressive hints to give if student is stuck",
                },
                "solution_approach": {"type": "string", "description": "Brief note on the intended approach (for tutor reference, not shown to student)"},
            },
            "required": ["topic", "difficulty", "exercise_description", "hints"],
        },
    },
    {
        "name": "explain_concept",
        "description": "Record that you explained a concept and track which style you used.",
        "input_schema": {
            "type": "object",
            "properties": {
                "concept": {"type": "string", "description": "The concept explained"},
                "style": {
                    "type": "string",
                    "enum": ["analogy", "step_by_step", "example_first", "theory_first"],
                    "description": "Teaching style used",
                },
                "topic_category": {"type": "string", "description": "Broader topic area (e.g., 'algorithms', 'OOP', 'data structures')"},
            },
            "required": ["concept", "style", "topic_category"],
        },
    },
    {
        "name": "record_understanding",
        "description": "Record whether the student understood an explanation. Used to improve future teaching.",
        "input_schema": {
            "type": "object",
            "properties": {
                "concept": {"type": "string", "description": "What was being taught"},
                "style_used": {
                    "type": "string",
                    "enum": ["analogy", "step_by_step", "example_first", "theory_first"],
                },
                "understood": {"type": "boolean", "description": "Whether the student demonstrated understanding"},
                "what_worked": {"type": "string", "description": "If understood, what approach helped most"},
                "what_failed": {"type": "string", "description": "If not understood, what didn't work"},
            },
            "required": ["concept", "style_used", "understood"],
        },
    },
    {
        "name": "update_skill_level",
        "description": "Update the student's overall skill assessment based on recent performance.",
        "input_schema": {
            "type": "object",
            "properties": {
                "new_skill_score": {
                    "type": "number",
                    "description": "Skill score 1-10 (1=complete beginner, 10=expert)",
                },
                "new_level_label": {
                    "type": "string",
                    "enum": ["beginner", "elementary", "intermediate", "advanced", "expert"],
                },
                "topics_to_add_mastered": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Topics the student has now mastered",
                },
                "topics_to_add_in_progress": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Topics currently being learned",
                },
                "reason": {"type": "string", "description": "Why the skill level is being updated"},
            },
            "required": ["new_skill_score", "new_level_label", "reason"],
        },
    },
    {
        "name": "add_language_preference",
        "description": "Record that the student is working with or prefers a specific programming language.",
        "input_schema": {
            "type": "object",
            "properties": {
                "language": {"type": "string", "description": "Programming language name"},
            },
            "required": ["language"],
        },
    },
]


def handle_tool_call(tool_name: str, tool_input: dict, memory: dict) -> str:
    profile = memory["user_profile"]
    effectiveness = memory["tutor_effectiveness"]

    if tool_name == "assess_code":
        for mistake in tool_input.get("mistakes_found", []):
            profile["common_mistakes"][mistake] = profile["common_mistakes"].get(mistake, 0) + 1
        for strength in tool_input.get("strengths_found", []):
            if strength not in profile["strengths"]:
                profile["strengths"].append(strength)
        profile["exercises_completed"] += 1
        if tool_input.get("verdict") == "correct":
            profile["exercises_correct"] += 1
        save_memory(memory)
        return json.dumps({
            "status": "assessed",
            "verdict": tool_input["verdict"],
            "mistakes_recorded": tool_input.get("mistakes_found", []),
            "strengths_recorded": tool_input.get("strengths_found", []),
        })

    elif tool_name == "give_exercise":
        if tool_input["topic"] not in profile["topics_in_progress"]:
            profile["topics_in_progress"].append(tool_input["topic"])
        save_memory(memory)
        return json.dumps({
            "status": "exercise_recorded",
            "topic": tool_input["topic"],
            "difficulty": tool_input["difficulty"],
            "hints_available": len(tool_input.get("hints", [])),
        })

    elif tool_name == "explain_concept":
        style = tool_input.get("style") or tool_input.get("style_used", "step_by_step")
        if style in effectiveness["explanation_styles"]:
            effectiveness["explanation_styles"][style]["used"] += 1
        topic = tool_input.get("topic_category", "")
        if topic and topic not in profile["topics_in_progress"] and topic not in profile["topics_mastered"]:
            profile["topics_in_progress"].append(topic)
        save_memory(memory)
        return json.dumps({"status": "explanation_recorded", "style": style})

    elif tool_name == "record_understanding":
        style = tool_input.get("style_used") or tool_input.get("style", "step_by_step")
        understood = tool_input["understood"]
        if style in effectiveness["explanation_styles"]:
            if understood:
                effectiveness["explanation_styles"][style]["understood"] += 1
        if understood:
            what_worked = tool_input.get("what_worked", "")
            if what_worked and what_worked not in effectiveness["successful_approaches"]:
                effectiveness["successful_approaches"].append(what_worked)
        else:
            what_failed = tool_input.get("what_failed", "")
            if what_failed and what_failed not in effectiveness["failed_approaches"]:
                effectiveness["failed_approaches"].append(what_failed)
        save_memory(memory)
        return json.dumps({"status": "understanding_recorded", "understood": understood})

    elif tool_name == "update_skill_level":
        profile["skill_score"] = tool_input["new_skill_score"]
        profile["skill_level"] = tool_input["new_level_label"]
        for topic in tool_input.get("topics_to_add_mastered", []):
            if topic not in profile["topics_mastered"]:
                profile["topics_mastered"].append(topic)
            if topic in profile["topics_in_progress"]:
                profile["topics_in_progress"].remove(topic)
        for topic in tool_input.get("topics_to_add_in_progress", []):
            if topic not in profile["topics_in_progress"] and topic not in profile["topics_mastered"]:
                profile["topics_in_progress"].append(topic)
        save_memory(memory)
        return json.dumps({
            "status": "skill_updated",
            "new_score": profile["skill_score"],
            "new_level": profile["skill_level"],
        })

    elif tool_name == "add_language_preference":
        lang = tool_input["language"]
        if lang not in profile["preferred_languages"]:
            profile["preferred_languages"].append(lang)
        save_memory(memory)
        return json.dumps({"status": "language_added", "language": lang})

    return json.dumps({"status": "unknown_tool"})


def run_turn(client: anthropic.Anthropic, messages: list, memory: dict) -> str:
    system_prompt = get_system_prompt(memory)

    response = client.beta.messages.create(
        model="claude-opus-4-8",
        max_tokens=8096,
        thinking={"type": "adaptive"},
        system=system_prompt,
        messages=messages,
        tools=tools_schema,
        betas=["interleaved-thinking-2025-05-14"],
    )

    full_response_text = ""

    while response.stop_reason == "tool_use":
        tool_results = []
        assistant_content = response.content

        for block in response.content:
            if block.type == "text":
                full_response_text += block.text
                print(f"\n\033[36mHardy:\033[0m {block.text}", end="", flush=True)
            elif block.type == "tool_use":
                tool_result = handle_tool_call(block.name, block.input, memory)
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": tool_result,
                })

        messages.append({"role": "assistant", "content": assistant_content})
        messages.append({"role": "user", "content": tool_results})

        response = client.beta.messages.create(
            model="claude-opus-4-8",
            max_tokens=8096,
            thinking={"type": "adaptive"},
            system=system_prompt,
            messages=messages,
            tools=tools_schema,
            betas=["interleaved-thinking-2025-05-14"],
        )

    for block in response.content:
        if block.type == "text":
            full_response_text += block.text
            print(f"\n\033[36mHardy:\033[0m {block.text}", end="", flush=True)

    print()
    return full_response_text, response.content


def main():
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("\033[31mError: ANTHROPIC_API_KEY environment variable not set.\033[0m")
        sys.exit(1)

    client = anthropic.Anthropic(api_key=api_key)
    memory = load_memory()

    memory["user_profile"]["total_sessions"] += 1
    session_start = datetime.now().isoformat()
    save_memory(memory)

    print("\033[1m\033[35m")
    print("╔══════════════════════════════════════════════════╗")
    print("║          HARDY - Your AI Coding Tutor            ║")
    print("╚══════════════════════════════════════════════════╝")
    print("\033[0m")
    print(f"Session #{memory['user_profile']['total_sessions']} | Level: {memory['user_profile']['skill_level'].title()} ({memory['user_profile']['skill_score']}/10)")
    print("Type 'quit' or 'exit' to end session. Type 'stats' to see your progress.\n")

    messages = []

    # Greet the user based on session history
    if memory["user_profile"]["total_sessions"] == 1:
        greeting_context = "This is the very first session with this student. Introduce yourself warmly, ask them about their coding background, what they want to learn, and what programming languages they know. Be encouraging and set a positive tone."
    else:
        profile = memory["user_profile"]
        greeting_context = f"Welcome back the student. They're at level {profile['skill_level']} (score {profile['skill_score']}/10). They've completed {profile['exercises_completed']} exercises with {profile['exercises_correct']} correct. Their in-progress topics are: {', '.join(profile['topics_in_progress']) or 'none'}. Give a brief, warm welcome and suggest what to work on next based on their profile."

    messages.append({"role": "user", "content": greeting_context})

    print("\033[90m[Starting session...]\033[0m")
    response_text, response_content = run_turn(client, messages, memory)
    messages.append({"role": "assistant", "content": response_content})

    while True:
        print()
        try:
            user_input = input("\033[33mYou:\033[0m ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\n\033[90m[Session ended]\033[0m")
            break

        if not user_input:
            continue

        if user_input.lower() in ("quit", "exit"):
            print("\n\033[35mHardy:\033[0m Great session! Keep practicing. See you next time! 🚀")
            break

        if user_input.lower() == "stats":
            profile = memory["user_profile"]
            eff = memory["tutor_effectiveness"]
            print("\n\033[1m--- Your Progress ---\033[0m")
            print(f"Level: {profile['skill_level'].title()} ({profile['skill_score']}/10)")
            print(f"Sessions: {profile['total_sessions']}")
            print(f"Exercises: {profile['exercises_correct']}/{profile['exercises_completed']} correct")
            print(f"Topics Mastered: {', '.join(profile['topics_mastered']) or 'none yet'}")
            print(f"In Progress: {', '.join(profile['topics_in_progress']) or 'none'}")
            print(f"Languages: {', '.join(profile['preferred_languages']) or 'not specified'}")
            if profile["common_mistakes"]:
                top_mistakes = sorted(profile["common_mistakes"].items(), key=lambda x: -x[1])[:3]
                print(f"Top Mistakes to Watch: {', '.join(m[0] for m in top_mistakes)}")
            print()
            continue

        messages.append({"role": "user", "content": user_input})
        response_text, response_content = run_turn(client, messages, memory)
        messages.append({"role": "assistant", "content": response_content})

    memory["session_history"].append({
        "date": session_start,
        "messages": len(messages),
    })
    if len(memory["session_history"]) > 50:
        memory["session_history"] = memory["session_history"][-50:]
    save_memory(memory)


if __name__ == "__main__":
    main()
