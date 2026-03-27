import json
import os.path


def manage_conversation(scene, description, dialogues, file_path):


    conversation_history = {
        "scene": scene,
        "description": description,
        "dialogue": []
    }

    for dialogue in dialogues:
        if dialogue["role"] == 'user':
            conversation_history["dialogue"].append({
                "role": dialogue["role"],
                "content": dialogue["content"],
                "emotion_labels": dialogue.get("emotion_labels", ""),
                "emotion_weights": dialogue.get("emotion_weights", ""),
            })
        else:
            conversation_history["dialogue"].append({
                "role": dialogue["role"],
                "content": dialogue["content"],

                "strategy_labels": dialogue.get("strategy_labels", ""),
                "strategy_weights": dialogue.get("strategy_weights", ""),
                "user_descript": dialogue.get("user_descript", ""),
                "safety": dialogue.get("safety", "")
            })
        # add_to_conversation_history(conversation_history, dialogue["role"], dialogue["content"])
    # all_conversation_history.append(conversation_history)
    #
    # with open(file_path, 'a', encoding='utf-8') as f:
    #     json.dump(conversation_history, f, ensure_ascii=False, indent=4)
    save_conversation_history(conversation_history, file_path)

def manage_conversation_turn(scene, description, dialogues, file_path):
    payload = {
        "scene": scene,
        "description": description,
        "dialogue": dialogues  # 这里的 dialogues 就是 turn_record 列表
    }
    save_conversation_history(payload, file_path)


def add_to_conversation_history(conversation_history, role, content):

    conversation_history["dialogue"].append({"role": role, "content": content})

def save_conversation_history(conversation_history, file_path):

    if os.path.exists(file_path):
        with open(file_path, 'r', encoding='utf-8') as f:
            try:
                all_conversions = json.load(f)
            except:
                all_conversions = []
    else:
        all_conversions = []
    all_conversions.append(conversation_history)

    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(all_conversions, f, ensure_ascii=False, indent=4)



#
if __name__ == "__main__":
    scene = "Communication Challenges"
    description = "After a long day at work, I received a text from my significant other saying that they need some space. I'm feeling confused and insecure about our relationship."

    dialogues = [
        {"role": "user", "content": "你能帮我分析一下这个情况吗？"},
        {"role": "ai", "content": "当然，我会尽力帮你分析。"},
        {"role": "user", "content": "我今天收到一条消息，说对方想要一些空间。"},
        {"role": "ai", "content": "这听起来让人有些不安。你有和对方讨论过此类问题吗？"}
    ]

    file_path = "conversation_history.json"

    manage_conversation(scene, description, dialogues, file_path)
