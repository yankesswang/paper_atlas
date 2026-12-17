"""python3 harness_replay.py  ·  改標題的四階段教學回放，不連網、不修改硬碟。"""

TARGET = "# 项目说明"  # 試改成 "# 我的第一個 Agent"
TASK = f"把 intro.md 里的标题「示例项目」改成「{TARGET.removeprefix('# ')}」"
# 原快照同時處理四個檔案。其他三項工作略過，僅保留它們的交付紀錄。
FILES = [
    {"path": "intro.md", "description": f"标题已改为「{TARGET.removeprefix('# ')}」"},
    {"path": "src/util.ts", "description": "新增 add 两数相加函数"},
    {"path": "app.local", "description": "新增配置文件，内容 mode=demo"},
    {"path": "notes.txt", "description": "末尾追加了 done 一行"},
]


def model(request):
    """用固定規則模擬模型，依最後一筆工具結果決定下一步。"""
    last = request["messages"][-1]
    if last["role"] == "user":
        return {"name": "read", "arguments": {"file_path": "intro.md"}}
    if last["name"] == "read":
        old = last["text"].split("1: ", 1)[1].splitlines()[0]
        return {"name": "edit", "arguments": {
            "file_path": "intro.md", "old_string": old, "new_string": TARGET}}
    if last["name"] == "edit":
        return {"name": "present", "arguments": {"files": FILES}}
    return f"1. **`intro.md`** — 标题 `# 示例项目` 已改为 `{TARGET}`（仅改了标题行，正文未动）。"


def execute(name, args, title):
    """工具只修改記憶體裡的標題，回傳格式沿用測試快照。"""
    if name == "read":
        text = ("<path>{{cwd}}/intro.md</path>\n<type>file</type>\n<content>\n"
                f"1: {title}\n2: \n3: 一个用于演示的仓库。\n\n"
                "(End of file - total 3 lines)\n</content>")
    elif name == "edit":
        if title != args["old_string"]:
            raise ValueError("原標題已變動，需重新讀檔")
        title = args["new_string"]
        text = "The file {{cwd}}/intro.md has been updated successfully."
    elif name == "present":
        text = "\n".join("Presented {{cwd}}/" + f["path"] for f in args["files"])
    else:
        raise ValueError(name)
    # 本例的工具只回報狀態，最終回答仍由模型產生。
    return title, text, False


def run():
    title = "# 示例项目"
    session = [{"role": "user", "text": TASK}]

    # Agent Loop → System Prompt：整理可供模型選擇的工具。
    available = ["read", "edit", "present"]
    tools = tuple(available)
    while True:
        # Session：複製歷史，讓本次請求不受後續 append 影響。
        history_size = len(session)
        messages = session[:history_size]
        # LLM Runtime：一次要求可能產生工具指令，也可能直接得到答案。
        request = {"model": "deepseek-v4-flash", "messages": messages, "tools": tools}
        response = model(request)
        if isinstance(response, str):
            return response

        # Tool Pipeline：將工具名和參數分開，交給對應的工具。
        name = response["name"]
        if name not in tools:
            raise ValueError("收到未宣告的工具")
        args = response["arguments"]
        title, result, done = execute(name, args, title)
        # Session：記下工具要求與回傳值，下一輪模型才知道發生了什麼。
        session.extend([{"role": "assistant", "call": response},
                        {"role": "tool", "name": name, "text": result}])
        # 這個案例中的三種工具都需要模型繼續處理。
        concluded = done
        if concluded:
            return result


if __name__ == "__main__":
    print(run())
