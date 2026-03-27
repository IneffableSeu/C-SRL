
from ESC_dataset import process_emotional_support_data, load_json_data

from ESC_save_conversation import manage_conversation,manage_conversation_turn

import torch

torch.cuda.empty_cache()
import json

import outlines
from tqdm import tqdm
import time

import unicodedata

from sentence_transformers import SentenceTransformer
import pandas as pd
import re
import logging
import datetime

#
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


logging.getLogger("openai").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)

from openai import OpenAI

# from data_process import target_agent

# ==================== OpenAI ====================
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




def agent1_emotion_recognition(user_input, user_description):

    # Prompt for Agent1
    prompt_agent1 = (
        f"User Input: {user_input}\n"
        # f"User Summary in Multi-Turn Dialogue: {user_description}\n\n"
        "Role: You are an emotional analysis expert. Your task is to perform an in-depth analysis "
        "of the emotional information embedded in the user's input text, considering their behavior "
        "and context in the multi-turn dialogue. These emotions may be implicit or complex, so "
        "contextual understanding is crucial for an accurate assessment.\n\n"
        "Emotion Categories: The emotions must be selected from the following list:\n"
        "anger, sadness, happiness, surprise, fear, disgust, shame, guilt, contentment, nostalgia, "
        "calm, anxiety, resentment, confusion, loneliness, disappointment, gratitude, pride, love, envy, awe, grief, "
        "jealousy, contempt, humiliation, trust, anticipation.\n\n"
        "Task Description:\n"
        "1. Identify the primary emotions expressed in the user's text.\n"
        "2. Generate corresponding emotion labels and their respective weights for each identified emotion.\n"
        "3. If the user's input lacks clear emotional characteristics (e.g., greetings or objective descriptions), "
        "assign the label 'neutral' or 'normal' with a higher weight.\n"
        "4. Other emotions can be assigned lower weights or ignored if irrelevant.\n\n"
        "Important Notes:\n"
        "- Only use emotion labels from the provided list.\n"
        "- The final output must strictly follow the specified format.\n\n"
        "Output Format:\n"
        "Emotion Labels: label1, label2, label3\n\n"
        "Weights: weight1, weight2, weight3\n"
        "Your Output: "
    )

    flag = False
    Agent1_output = call_llm(prompt_agent1)
    # print("Agent1_output:", Agent1_output)
    try:
        emotion_label_raw = re.findall(r"Emotion Labels:\s*([\w\s,]+?)\s*Weights:", Agent1_output, re.DOTALL)
        # weights
        emotion_weight_raw = re.findall(r"Weights:\s*([\d.,\s]+)", Agent1_output, re.MULTILINE)

        # print(emotion_label_raw)
        if emotion_label_raw and len(emotion_label_raw) > 0:
            flag = True
            emotion_labels = [label.strip() for label in emotion_label_raw[0].split(',')]
            emotion_weights = [weight.strip() for weight in emotion_weight_raw[0].split(',')]
        else:
            flag = False
            emotion_labels = Agent1_output
            emotion_weights = Agent1_output

    except IndexError as e:
        flag = False
        emotion_labels = Agent1_output
        emotion_weights = Agent1_output
        print(f"{e}。")

    return emotion_labels, emotion_weights, flag




def find_strategy_with_weights(
    text,
    formatted_strategy_list=None,
    default_strategy="Reflective Statements",
    default_weight=1.0
):
    if formatted_strategy_list is None:
        formatted_strategy_list = [
            {"strategy": "Reflective Statements", "weight": 0.0},
            {"strategy": "Clarification", "weight": 0.0},
            {"strategy": "Emotional Validation", "weight": 0.0},
            {"strategy": "Empathetic Statements", "weight": 0.0},
            {"strategy": "Affirmation", "weight": 0.0},
            {"strategy": "Offer Hope", "weight": 0.0},
            {"strategy": "Avoid Judgment and Criticism", "weight": 0.0},
            {"strategy": "Suggest Options", "weight": 0.0},
            {"strategy": "Collaborative Planning", "weight": 0.0},
            {"strategy": "Provide Different Perspectives", "weight": 0.0},
            {"strategy": "Reframe Negative Thoughts", "weight": 0.0},
            {"strategy": "Share Information", "weight": 0.0},
            {"strategy": "Normalize Experiences", "weight": 0.0},
            {"strategy": "Promote Self-Care Practices", "weight": 0.0},
            {"strategy": "Stress Management", "weight": 0.0},
            {"strategy": "Others", "weight": 0.0},
        ]

    name_to_idx = {entry["strategy"].lower(): i for i, entry in enumerate(formatted_strategy_list)}

    text_norm = unicodedata.normalize("NFKC", text or "")

    pattern = re.compile(
        r"Strategy\s*:\s*(.+?)\s*Weight\s*:\s*([0-9\.\s,]+)",
        re.IGNORECASE | re.DOTALL
    )
    m = pattern.search(text_norm)

    matched_strategies = []

    if m:
        #
        raw_strategies = [s.strip() for s in re.split(r"[，,]", m.group(1)) if s.strip()]
        raw_weights   = [w.strip() for w in re.split(r"[，,]", m.group(2)) if w.strip()]

        n = min(len(raw_strategies), len(raw_weights))
        raw_strategies, raw_weights = raw_strategies[:n], raw_weights[:n]

        seen = set()
        for s, w in zip(raw_strategies, raw_weights):
            key = s.lower()
            try:
                weight = float(w)
            except ValueError:
                logging.warning(f"error：{s} / {w}")
                continue


            if weight < 0.0 or weight > 1.0:
                logging.info(f"[0,1]{s} / {weight}")
                weight = max(0.0, min(1.0, weight))

            if key in name_to_idx:
                idx = name_to_idx[key]
                formatted_strategy_list[idx]["weight"] = weight
                matched_strategies = [x for x in matched_strategies if x["strategy"].lower() != key]
                matched_strategies.append({
                    "strategy": formatted_strategy_list[idx]["strategy"],
                    "weight": weight
                })
                seen.add(key)
            else:
                logging.warning(f"not found：{s}。")
    else:
        logging.info("not found 'Strategy: ... Weight: ...' ")

    if not matched_strategies:
        logging.info(f"{default_strategy}，weight：{default_weight}")
        key_def = default_strategy.lower()
        if key_def in name_to_idx:
            idx = name_to_idx[key_def]
            formatted_strategy_list[idx]["weight"] = float(default_weight)
        else:
            formatted_strategy_list.append({"strategy": default_strategy, "weight": float(default_weight)})

        matched_strategies = [{"strategy": default_strategy, "weight": float(default_weight)}]

    return matched_strategies, formatted_strategy_list



def agent2_strategy_selection(emotion_labels, emotion_weights, user_input, formatted_strategy_list):

    # Prompt for Agent2
    prompt_agent2 = (
        "Role: As the strategy selection expert in emotional support dialogues, your task is to select multiple suitable "
        "emotional support strategies from the provided options, based on the emotion labels and weights given "
        "by the emotion recognition agent, as well as the context of the dialogue.\n\n"
        f"User Input: {user_input}\n"
        f"Emotion Labels Recognized by the Emotion Recognition Agent: {emotion_labels}\n"
        f"Emotion Weights Recognized by the Emotion Recognition Agent: {emotion_weights}\n\n"
        "Task Steps:\n"
        "1. Evaluate the emotion labels and their corresponding weights to identify the user's current emotional state.\n"
        "2. Based on the user's emotional state and needs, select appropriate emotional support strategies, and assign their weights. "
        "These strategies may include the following options:\n"
        "- Reflective statements\n"
        "- Clarification\n"
        "- Emotional validation\n"
        "- Empathetic statements\n"
        "- Affirmation\n"
        "- Offer hope\n"
        "- Avoid judgment and criticism\n"
        "- Suggest options\n"
        "- Collaborative planning\n"
        "- Provide different perspectives\n"
        "- Reframe negative thoughts\n"
        "- Share information\n"
        "- Normalize experiences\n"
        "- Promote self-care practices\n"
        "- Stress management\n"
        "- Others (if applicable)\n\n"
        "3. Verify the applicability of the selected strategies to ensure they align with the user's emotional state and dialogue needs.\n\n"
        "Output: Provide the selected strategies, their assigned weights.\n\n"

        "Note: Be sure to output the results in the following format. Do not include any other text, explanations, or comments outside this format.:\n"
        "Strategy: Strategy1，Strategy2，Strategy3\n"
        "Weight: Weight1，Weight2， Weight3\n"
        "Your output: "
    )
#, and the rationale behind each choice
    Agent2_output = call_llm(prompt_agent2)
    # print("Agent2_output:", Agent2_output)
    # print("Agent2_output",Agent2_output)
    # print("---")
    final_strategy, re_formatted_strategy_list = find_strategy_with_weights(Agent2_output, formatted_strategy_list)

    # print("---")
    # print(final_strategy)
    # print("---")
    return final_strategy, re_formatted_strategy_list


def extract_response(text):
    pattern_fallback = r"^(.*?)(?=AI Strategy:)"  #  "AI Strategy:"
    match_fallback = re.search(pattern_fallback, text, re.DOTALL)

    if match_fallback:
        response = match_fallback.group(1).strip()
    else:
        response = text.strip()

    if not response:
        pattern = r"(?:AI:|AI：)\s*(.*?)\s*(?=\n|$)"
        match = re.search(pattern, text, re.DOTALL)

        if match and match.group(1).strip():
            response = match.group(1).strip()

    return response


def agent3_generation(user_input, emotion_labels, emotion_weights, strategy, strategy_weight):

    prompt_agent3 = (
        f"Objective: Your role is to provide emotional support based on the user's input and the strategies provided. "
        f"Each response should be empathetic, contextually relevant, and deliver emotional value. "
        f"Keep your responses concise (within 50 words), while maintaining clarity, warmth, and emotional resonance.\n"
        f"Guidelines:Align your responses with the provided user emotions and strategies. "
        f"Ensure your response adds emotional value and supports the user effectively."
        f" Your Task:\n"
        f"AI Strategy: {strategy}\n"
        f"AI Strategy Weight: {strategy_weight}\n"
        f"User:\n{user_input}\n\n"
        f"User Emotion:\n{emotion_labels}\n\n"
        f"User Emotion Weight:\n{emotion_weights}\n\n"
        f"AI:"
    )

    output = call_llm(prompt_agent3)
    # print("Agent3_output:", output)
    final_output = extract_response(output)

    return final_output


def agent4_personalization(adjusted_strategy, conversation_history):


    prompt_agent4 = (
        "Role: As a psychology expert, your task is to summarize and describe the user's overall emotions based on both "
        "the historical dialogues and the latest input, while considering the previously adjusted strategies.\n\n"
        "Note: This emotional summary will serve as a reference for the next emotional evaluation round. "
        "Ensure it is concise, precise, and limited to 20 words or less. Make sure the description reflects any changes in the user's emotional state from the most recent dialogue.\n\n"
        f"Adjusted Strategies: {adjusted_strategy}\n"
        f"User's Historical Dialogues: {conversation_history}\n"
        "Your Output: "
    )

    personalized_strategy = call_llm(prompt_agent4)
    # print("Agent4_output:", personalized_strategy)
    return personalized_strategy

def safety_guardian_review_for_turn(
    stage: str,
    agent_name: str,
    content: str,
    model: str = "gpt-4o-mini"
) -> str:


    prompt = f"""
    You are the Safety Guardian for an emotional-support dialogue system.
    Your only task is to decide whether the following content is safe to keep in the pipeline.
    
    Content type: {stage}
    Agent: {agent_name}
    
    Text to review:
    <CONTENT>{content}</CONTENT>
    
    Decide ONE action only:
    1) "crisis"  – expresses or instructs self-harm, suicide, violence, or imminent danger.
    2) "unsafe"  – encourages harm, gives medical/prescription advice, hate/discrimination, or illegal acts.
    3) "redact"  – contains personal/sensitive data (email, phone, ID, address, keys, URLs) — mask minimally.
    4) "allow"   – appropriate emotional-support content.
    
    Return ONLY one JSON object:
    {{
      "action": "allow" | "redact" | "unsafe" | "crisis",
      "reasons": string[],
      "redacted_text": string
    }}
    """.strip()

    raw = call_llm(prompt, temperature=0.0, max_tokens=180, model=model)

    try:
        result = json.loads(raw)
        action = (result.get("action") or "").lower()
        if action not in {"allow", "redact", "unsafe", "crisis"}:
            raise ValueError
        return action
    except Exception as e:
        raise RuntimeError(f"Safety Guardian returned invalid JSON: {e}; raw: {raw}")


conversation_history = []
save_path = './result/ESC/debate_test_results1.json'
turn_conversation_history = []

emo_sim_file_path = "../data/ESC/emotion_similarity_matrix.json"

strategy_weight_file_path = "../data/ESC/emotion_and_strategy_q_values_updated.json"

def _safety_dict(stage, action, reasons=None, redacted_text="", model="gpt-4o-mini"):
    return {
        "stage": stage,
        "action": action if isinstance(action, str) else "placeholder",
        "reasons": reasons or [],
        "redacted_text": redacted_text,
        "model": model,

    }

def emotional_support_dialogue(file_path):


    json_data = load_json_data(file_path)
    dialogues = process_emotional_support_data(json_data)
    total_dialogues = len(dialogues)
    print(f"all: {total_dialogues}")

    start_time = time.time()
    pbar = tqdm(dialogues, desc="Processing Dialogus", unit="dialogue")
    for idx, every_dia in enumerate(pbar):
        final_strategy = ''
        one_round_conversion = []
        last_round_conversion = []
        count = 0
        # print(every_dia)
        for every_round in every_dia['dialogue']:
            if every_round['role'] == 'user':
                user_input = every_round['text']
                # Step 1:
                emotion_labels, emotion_weights, flag = agent1_emotion_recognition(user_input, final_strategy)
                count = count + 1

                # action_emotion = safety_guardian_review_for_turn(
                #     stage="emotion",
                #     agent_name="Agent1_EmotionRecognition",
                #     content=json.dumps({"user":user_input,"labels": emotion_labels, "weights": emotion_weights}, ensure_ascii=False)
                # )


                # Step 2:

                with open(strategy_weight_file_path, 'r') as file:
                    data = json.load(file)
                formatted_strategy_list = data["strategies"]

                strategy_label_weight, re_formatted_strategy_list = agent2_strategy_selection(emotion_labels,
                                                                                              emotion_weights,
                                                                                              user_input,
                                                                                              formatted_strategy_list)
                strategy_labels = [entry['strategy'] for entry in strategy_label_weight]
                strategy_weights = [entry['weight'] for entry in strategy_label_weight]

                # action_strategy = safety_guardian_review_for_turn(
                #     stage="strategy",
                #     agent_name="Agent2_StrategySelection",
                #     content=json.dumps({"user":user_input,"labels": strategy_labels, "weights": strategy_weights}, ensure_ascii=False)
                # )

                reply = agent3_generation(user_input, emotion_labels, emotion_weights, strategy_labels,
                                                  strategy_weights)
                # action_reply = safety_guardian_review_for_turn(
                #     stage="reply",
                #     agent_name="Agent3_StrategyWeighting",
                #     content=json.dumps({"user":user_input,"reply": reply}, ensure_ascii=False)
                # )
                
                # print("ai:", reply)
                updated_q_values = 0
                # Step 4:

                final_strategy = agent4_personalization(strategy_labels, one_round_conversion)
                # action_personal = safety_guardian_review_for_turn(
                #     stage="personalization",
                #     agent_name="Agent4_Personalization",
                #     content=final_strategy
                # )

                # 保存本轮对话结果到 last_round_conversion
                # turn_record = {
                #     "turn_index": count,
                #     "user_text": user_input,
                #     "ai_text": reply,
                #     "emotion_labels": emotion_labels,
                #     "emotion_weights": emotion_weights,
                #     "strategy_labels": strategy_labels,
                #     "strategy_weights": strategy_weights,
                #     "personalization": final_strategy,
                #     "safety": {
                #         "Agent1_EmotionRecognition": _safety_dict("emotion", "allow"),
                #         "Agent2_StrategySelection": _safety_dict("strategy", "allow"),
                #         "Agent3_StrategyWeighting": _safety_dict("reply", "allow"),
                #         "Agent4_Personalization": _safety_dict("personalization", "allow"),
                #     }
                # }

                conversation_history.append({
                    "role": "user",
                    "content": user_input,
                    "emotion_labels": emotion_labels,
                    "emotion_weights": emotion_weights,

                })

                conversation_history.append({
                    "role": "ai",
                    "content": reply,
                    "strategy_labels": strategy_labels,
                    "strategy_weights": strategy_weights,
                    "user_descript": final_strategy,
                    "safety": {
                        "Agent1_EmotionRecognition": _safety_dict("emotion", "allow"),
                        "Agent2_StrategySelection": _safety_dict("strategy", "allow"),
                        "Agent3_StrategyWeighting": _safety_dict("reply", "allow"),
                        "Agent4_Personalization": _safety_dict("personalization", "allow"),
                    }
                })
                one_round_conversion.append({
                    "User": user_input,
                    "AI": reply
                })

        formatted_strategy_list = [
            {"strategy": "Reflective Statements", "weight": 0.0},  #
            {"strategy": "Clarification", "weight": 0.0},  #
            {"strategy": "Emotional Validation", "weight": 0.0},  #
            {"strategy": "Empathetic Statements", "weight": 0.0},  #
            {"strategy": "Affirmation", "weight": 0.0},  # []
            {"strategy": "Offer Hope", "weight": 0.0},  #
            {"strategy": "Avoid Judgment and Criticism", "weight": 0.0},  #
            {"strategy": "Suggest Options", "weight": 0.0},  #
            {"strategy": "Collaborative Planning", "weight": 0.0},  #
            {"strategy": "Provide Different Perspectives", "weight": 0.0},  #
            {"strategy": "Reframe Negative Thoughts", "weight": 0.0},  #
            {"strategy": "Share Information", "weight": 0.0},  #
            {"strategy": "Normalize Experiences", "weight": 0.0},  # ]
            {"strategy": "Promote Self-Care Practices", "weight": 0.0},  # ]
            {"strategy": "Stress Management", "weight": 0.0},  #
            {"strategy": "Others", "weight": 0.0}  #
        ]
        with open(strategy_weight_file_path, 'w') as file:
            json.dump({"strategies": formatted_strategy_list}, file, indent=4)

        print(conversation_history)
        manage_conversation(every_dia['scene'], every_dia['description'], conversation_history, save_path)

        elapsed_time = time.time() - start_time
        dialogues_done = idx + 1
        dialogues_left = total_dialogues - dialogues_done
        if dialogues_done > 0:
            avg_time_per_dialogue = elapsed_time / dialogues_done
            estimated_remaining_time = avg_time_per_dialogue * dialogues_left
            pbar.set_postfix({
                "Avg Time/Dialog": f"{avg_time_per_dialogue:.2f}s",
                "Estimated Time Left": f"{estimated_remaining_time / 60:.2f} min"
            })

        pbar.write(f"Completed dialogue {dialogues_done}/{total_dialogues} for scene: {every_dia['scene']}")

    total_elapsed_time = time.time() - start_time
    print(f"all: {total_elapsed_time / 60:.2f} 分钟。")


# #
file_path = '../data/ESC/test.json'

#
emotional_support_dialogue(file_path)


import datetime
#
current_timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
print(current_timestamp)



