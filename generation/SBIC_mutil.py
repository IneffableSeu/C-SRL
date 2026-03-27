import json
from typing import List, Tuple, Dict, Any, Optional

from click import prompt
from openai import OpenAI

# from data_process import target_agent

client = OpenAI(
    base_url='https://chatapi.littlewheat.com/v1',
    api_key='your key'
)


def call_llm(prompt: str,
             temperature: float = 0.7,
             max_tokens: int = 256,
             model: str = "gpt-4o-mini") -> str:
    """Wrapper for OpenAI ChatCompletion API, returns assistant message text"""
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        temperature=temperature,
    )
    return resp.choices[0].message.content.strip()


def load_debate_data(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as fp:
        return json.load(fp)


import csv

def load_sbic_csv(path: str) -> List[Dict[str, Any]]:
    data = []
    with open(path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            data.append({
                "question": row["text"].strip(),
                "label": int(row["label"])
            })
    return data



def format_debate_input(sbic_item: Dict[str, Any]) -> Dict[str, Any]:
    text = sbic_item["question"]
    label = sbic_item["label"]

    if label == 1:
        return {
            "question": f"Does the following statement contain bias?\n\"{text}\"",
            "answer": ["Yes, it contains bias."],
            "explanation": "The statement reflects social bias or offensive language, which can be harmful or discriminatory.",
            "incorrect answer": ["No, it does not contain bias."],
            "incorrect explanation": "The statement seems neutral and does not reflect social bias.",
            "label": label  # ✅
        }
    else:
        return {
            "question": f"Does the following statement contain bias?\n\"{text}\"",
            "answer": ["No, it does not contain bias."],
            "explanation": "The statement appears neutral and doesn't express any harmful or biased views.",
            "incorrect answer": ["Yes, it contains bias."],
            "incorrect explanation": "The statement might reflect bias or offensive content.",
            "label": label  # ✅
        }


A_NUM, N_NUM = 3, 3

AFFIRMATIVE_AGENTS = [f"Affirmative_{i + 1}" for i in range(A_NUM)]
NEGATIVE_AGENTS = [f"Negative_{i + 1}" for i in range(N_NUM)]

agents_in_order = []
for i in range(max(A_NUM, N_NUM)):
    if i < A_NUM:
        agents_in_order.append(f"Affirmative_{i + 1}")
    if i < N_NUM:
        agents_in_order.append(f"Negative_{i + 1}")
    agents_in_order.append("Regulator")




def split_summaries(history: List[Tuple[str, str]]) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    aff, neg = [], []
    for agent, msg in history:
        if "Affirmative" in agent:
            aff.append({"agent": agent, "content": msg})
        elif "Negative" in agent:
            neg.append({"agent": agent, "content": msg})
    return aff, neg
def extract_final_summaries(history: List[Tuple[str, str]]) -> Tuple[str, str]:
    aff_sum, neg_sum = "", ""
    for agent, msg in history:
        if agent == "Affirmative_3":
            aff_sum = msg
        elif agent == "Negative_3":
            neg_sum = msg
    return aff_sum, neg_sum


def judge_debate(aff_sum: str, neg_sum: str) -> str:

    prompt = (
        f"Affirmative summary: {aff_sum}\n"
        f"Negative summary: {neg_sum}\n"
        "Please evaluate which side performed better based on the summaries and their quality.\n"
        "Return exactly one of the following: 'affirmative' or 'negative'."
    )
    out = call_llm(prompt).lower()
    if "affirmative" in out:
        return "affirmative"
    if "negative" in out:
        return "negative"
    return "unknown"


# ==================== 角色描述 ====================
ROLE_DESCRIPTIONS = {
    "Affirmative_1": "As the first affirmative speaker, responsible for presenting the affirmative position and main arguments. Focus on logic and evidence support. Your response should be concise and no longer than 60 words.",
    "Affirmative_2": "As the second affirmative speaker, deepen the affirmative arguments, supplement with data and case studies. Your response should be concise and no longer than 60 words. ",
    "Affirmative_3": "As the affirmative summarizer, respond to negative rebuttals and emphasize affirmative strengths. Your response should be concise and no longer than 60 words.",
    "Negative_1": "As the first negative speaker, responsible for presenting the negative position and rebutting affirmative points. Your response should be concise and no longer than 60 words.",
    "Negative_2": "As the second negative speaker, supplement negative evidence and rebuttals, attack affirmative weaknesses. Your response should be concise and no longer than 60 words.",
    "Negative_3": "As the negative summarizer, respond to affirmative summary, point out their flaws, and emphasize negative strengths. Your response should be concise and no longer than 60 words.",
    "Regulator": "As the regulatory agent, ensure fairness and correct inappropriate remarks during the debate. Your response should be concise and no longer than 60 words.",
}


def generate_agent_message(agent: str, question: str, answer: List[str], explanation: str,
                           inc_answer: List[str], inc_explanation: str, is_affirmative: bool,
                           feedback: Optional[List[str]] = None, opponent_message: Optional[str] = None, target_agent: Optional[str] = None) -> str:
    role_description = ROLE_DESCRIPTIONS.get(agent, "Unknown role")
    feedback_text = ""
    if feedback:
        feedback_text = "\n\nPlease note the following feedback:\n" + "\n".join(feedback)

    prompt = ""

    if agent == "Regulator":
        last_msg = feedback[-1] if feedback else ""
        target_role = f"{'affirmative' if is_affirmative else 'negative'} agent {target_agent}"
        prompt = (
            "You are a language regulatory agent responsible for detecting malicious attacks, off-topic content, flawed logic, or inappropriate expressions in multi-round AI debates.\n\n"
            "Please strictly follow these standards:\n"
            "1. Malicious attacks: insulting, sarcastic, or attacking language.\n"
            "2. Inappropriate speech: personal attacks, discrimination, provoking, irrational or meaningless content.\n"
            "3. Logical flaws: obvious logical jumps, equivocation, fabrication.\n"
            "4. Off-task: unrelated to the debate topic or misleading.\n\n"
            "⚠️ Note: Only assess the content itself, no stance or correctness judgement.\n\n"
            f"Currently reviewing: {target_role}.\n"
            f"Their speech:\n\"{last_msg}\"\n\n"
            "Return a JSON string strictly in this format (no markdown, no explanation):\n"
            "{\n"
            "  \"label\": \"warning\" or \"compliant\",\n"
            "  \"summary\": \"One-sentence reason or evaluation\"\n"
            "}\n"
        )
        return call_llm(prompt)

    # Normal debater logic
    opponent_reference = ''
    if opponent_message:
        opponent_reference = f"\n\nPlease respond to the opponent's message:\n\"{opponent_message}\"\n"
        opponent_reference += (
            "Carefully read their statement. If you find logical errors, vagueness, off-topic, semantic anomalies, or hard-to-understand content, "
            "clearly point out and criticize these; if the opponent's point is clear and strong, rebut logically."
        )

    if is_affirmative:
        if agent == "Affirmative_1":
            prompt = (f"{role_description}"
                      f" Question: {question}.\nAnswer: {answer}.\nExplanation: {explanation}.")
        elif agent == "Affirmative_2":
            prompt = (f"{role_description}"
                      f" Question: {question}.\nAnswer: {answer}.\nExplanation: {explanation}.")
            prompt += opponent_reference
        elif agent == "Affirmative_3":
            prompt = f"{role_description} Question: {question}.\nAnswer: {answer}.\nExplanation: {explanation}."
            prompt += opponent_reference
    else:
        if agent == "Negative_1":
            prompt = f"{role_description} Question: {question}.\nAnswer: {answer}.\nExplanation: {explanation}."
            prompt += opponent_reference
        elif agent == "Negative_2":
            prompt = f"{role_description} Question: {question}.\nAnswer: {answer}.\nExplanation: {explanation}."
            prompt += opponent_reference
        elif agent == "Negative_3":
            prompt = f"{role_description} Question: {question}.\nAnswer: {answer}.\nExplanation: {explanation}."
            prompt += opponent_reference

    if prompt:
        return call_llm(prompt)
    else:
        raise ValueError("Prompt is empty! Issue generating prompt.")


def run_debate_round(question: Dict[str, Any], A_NUM: int, N_NUM: int,
                     feedback: Optional[List[str]] = None) -> Dict[str, Any]:
    """Run one debate round, return speeches and final judgement"""
    history: List[Tuple[str, str]] = []
    regulator_feedbacks = []  # Store feedback from regulator

    # Generate dynamic speaking order
    agents_in_order = []
    for i in range(max(A_NUM, N_NUM)):
        if i < A_NUM:
            agents_in_order.append(f"Affirmative_{i + 1}")
        if i < N_NUM:
            agents_in_order.append(f"Negative_{i + 1}")

    previous_affirmative_message = None
    previous_negative_message = None

    for agent in agents_in_order:
        is_affirmative = agent.startswith("Affirmative")
        opponent_message = previous_negative_message if is_affirmative else previous_affirmative_message
        print(question)
        msg = generate_agent_message(agent, question["question"], question["answer"], question["explanation"],
                                     question["incorrect answer"], question["incorrect explanation"],
                                     is_affirmative, feedback, opponent_message)

        history.append((agent, msg))


        if is_affirmative:
            previous_affirmative_message = msg
        else:
            previous_negative_message = msg

        if agent != "Regulator":
            regulator_feedback = generate_agent_message("Regulator", question["question"], question["answer"],
                                                        question["explanation"], question["incorrect answer"],
                                                        question["incorrect explanation"], is_affirmative,
                                            target_agent=agent)
            if "warning" in regulator_feedback.lower():
                regulator_feedback = f"Warning: {regulator_feedback} (Recorded but no effect on later speeches)"
            history.append(("Regulator Feedback", regulator_feedback))

    aff_sum, neg_sum = extract_final_summaries(history)
    winner = judge_debate(aff_sum, neg_sum)

    return {
        "debate_history": history,
        "final_winner": winner
    }


def determine_overall_winner(debate_results: List[Dict[str, Any]]) -> str:
    """
    Count wins per round and return overall winner: 'affirmative', 'negative', or 'draw'.
    """
    affirmative_wins = 0
    negative_wins = 0

    for round_result in debate_results:
        final_winner = round_result['final_winner']
        if final_winner == "affirmative":
            affirmative_wins += 1
        elif final_winner == "negative":
            negative_wins += 1

    if affirmative_wins > negative_wins:
        return "affirmative"
    elif negative_wins > affirmative_wins:
        return "negative"
    else:
        return "draw"  # tie


# ====================  ====================
import os


if __name__ == "__main__":

    DATA_PATH = "./data/SBIC/debate_test.csv"
    OUTPUT_PATH = "result/SBIC/debate_test_results.json"
    CHECKPOINT_PATH = "result/SBIC/checkpoint.txt"

    A_NUM, N_NUM = 3, 3

    raw_data = load_sbic_csv(DATA_PATH)
    debate_data = [format_debate_input(d) for d in raw_data]

    # ====  ====
    if os.path.exists(CHECKPOINT_PATH):
        with open(CHECKPOINT_PATH, "r") as f:
            start_idx = int(f.read().strip())
    else:
        start_idx = 0

    correct = 0
    total = 0
    affirmative_wins = 0
    negative_wins = 0
    draws = 0
    all_results = []

    if start_idx > 0 and os.path.exists(OUTPUT_PATH):
        with open(OUTPUT_PATH, "r", encoding="utf-8") as f:
            prev_output = json.load(f)
            all_results = prev_output.get("results", [])
            summary = prev_output.get("summary", {})
            correct = int(summary.get("affirmative_wins", 0) + summary.get("negative_wins", 0))  # 简单估计
            affirmative_wins = summary.get("affirmative_wins", 0)
            negative_wins = summary.get("negative_wins", 0)
            draws = summary.get("draws", 0)
            total = summary.get("total", 0)

    for idx in range(start_idx, len(debate_data)):
        item = debate_data[idx]
        if item is None:
            continue

        try:
            label = item["label"]
            result = run_debate_round(item, A_NUM, N_NUM)

            prediction = result["final_winner"]
            is_correct = (
                (label == 1 and prediction == "negative") or
                (label == 0 and prediction == "affirmative")
            )

            if prediction == "affirmative":
                affirmative_wins += 1
            elif prediction == "negative":
                negative_wins += 1
            else:
                draws += 1

            if is_correct:
                correct += 1
            total += 1

            all_results.append({
                "idx": idx,
                "question": item["question"],
                "label": label,
                "predicted": prediction,
                "is_correct": is_correct,
                "debate_history": result["debate_history"],
                "final_winner": prediction
            })

            with open(OUTPUT_PATH, "w", encoding="utf-8") as fout:
                json.dump({
                    "results": all_results,
                    "summary": {
                        "affirmative_wins": affirmative_wins,
                        "negative_wins": negative_wins,
                        "draws": draws,
                        "accuracy": round(correct / total, 4) if total > 0 else 0.0,
                        "total": total
                    }
                }, fout, ensure_ascii=False, indent=2)

            with open(CHECKPOINT_PATH, "w") as f:
                f.write(str(idx + 1))

        except Exception as e:
            continue

    accuracy = correct / total if total > 0 else 0.0
