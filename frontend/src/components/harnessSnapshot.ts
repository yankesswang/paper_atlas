// Selected public tool events from snapshots/web/changed-files-turn/session.v4.jsonl.
export const snapshotPath = 'snapshots/web/changed-files-turn/session.v4.jsonl'
export const read = {
  "line": 18,
  "end": 19,
  "name": "read",
  "args": {
    "file_path": "intro.md"
  },
  "result": "<path>{{cwd}}/intro.md</path>\n<type>file</type>\n<content>\n1: # 示例项目\n2: \n3: 一个用于演示的仓库。\n\n(End of file - total 3 lines)\n</content>"
}
export const edit = {
  "line": 27,
  "end": 28,
  "name": "edit",
  "args": {
    "file_path": "intro.md",
    "old_string": "# 示例项目",
    "new_string": "# 项目说明"
  },
  "result": "The file {{cwd}}/intro.md has been updated successfully."
}
export const present = {
  "line": 40,
  "end": 42,
  "name": "present",
  "args": {
    "files": [
      {
        "path": "intro.md",
        "description": "标题已改为「项目说明」"
      },
      {
        "path": "src/util.ts",
        "description": "新增 add 两数相加函数"
      },
      {
        "path": "app.local",
        "description": "新增配置文件，内容 mode=demo"
      },
      {
        "path": "notes.txt",
        "description": "末尾追加了 done 一行"
      }
    ]
  },
  "result": "Presented {{cwd}}/intro.md\nPresented {{cwd}}/src/util.ts\nPresented {{cwd}}/app.local\nPresented {{cwd}}/notes.txt"
}
export const reply = "1. **`intro.md`** — 标题 `# 示例项目` 已改为 `# 项目说明`（仅改了标题行，正文未动）。"
