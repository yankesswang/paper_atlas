"""執行 python3 mini_harness.py，或在檔名後加上 missing、conflict。"""
import argparse
import json

TARGET = "# 项目说明"


def model(messages):
    """以固定規則模擬模型。字典代表工具要求，字串代表最終回覆。"""
    last = messages[-1]
    if last["role"] != "tool":
        return {"name": "read"}
    text = last["text"]
    if text == "UPDATED":
        return "已更新標題"
    if text == TARGET:
        return "標題已符合要求"
    if text == "STALE":  # 舊標題已失效，需要重新讀檔
        return {"name": "read"}
    return {"name": "edit", "old_string": text, "new_string": TARGET}


def run(scenario="normal", initial="# 示例项目"):
    # log 給模型看，trace 讓你回放每一步。file 只存在記憶體中。
    log = [{"role": "user", "text": "把 intro.md 的標題改成「项目说明」"}]
    file = initial
    trace = []
    for step in range(1, 6):  # 最多執行五步，避免重複讀檔停不下來
        messages = log.copy()  # 保存當時的輸入，後續新增的訊息不會混進來
        call = model(messages)
        if isinstance(call, str):
            trace.append(dict(step=step, messages=messages, call=call,
                              file=file, result="完成"))
            break

        log.append({"role": "assistant", "call": call})
        if scenario == "conflict" and step == 2:
            file = "# 他人剛更新的標題"

        # 模型提出要求，工具才實際讀寫。
        if call["name"] == "read":
            result = file
        elif file != call["old_string"]:
            result = "STALE"  # 舊值不符，保留他人剛改的內容
        else:
            file = call["new_string"]
            result = "UPDATED"

        # missing 故意漏掉回傳值。觀察下一步的 messages[-1] 會是誰。
        if scenario != "missing":
            log.append({"role": "tool", "text": result})
        trace.append(dict(step=step, messages=messages, call=call,
                          file=file, result=result))
    return trace


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="回放改標題的 Agent Loop")
    parser.add_argument("scenario", nargs="?", default="normal",
                        choices=["normal", "missing", "conflict"])
    frames = run(parser.parse_args().scenario)
    for frame in frames:
        print(f"\n第 {frame['step']} 步")
        print("傳入訊息", json.dumps(frame["messages"], ensure_ascii=False))
        print("模型回傳", frame["call"])
        print("執行結果", frame["result"])
        print("目前標題", frame["file"])
    if frames[-1]["result"] != "完成":
        print("到達五步上限，任務尚未完成。")
