// Keyed by the annotated source location. These illustrate contracts, not a second runtime.
const snippets: Record<string, string> = {
  'core/agent-loop/src/agent.ts:332': `async def turn(agent):
    # 同一輪可以多次詢問模型
    step = 0
    while True:
        step += 1
        decision = await agent.pre_step(step)
        if decision.kind == "reject":
            return "blocked"
        if step == 1 and not decision.messages:
            return "completed"
        agent.session.append("step/start", {"step": step})
        reason = await agent.step(decision)
        if reason and not agent.inbox.next_step:
            return reason`,
  'core/agent-loop/src/agent.ts:710': `def build_request(session, config, tools):
    # 取出模型可見的歷史。tuple 固定順序，並未凍結內部物件。
    messages = tuple(session.derive_messages())
    return {
        **config,
        "messages": messages,
        "toolHistory": session.tool_history(),
        "tools": tools,
        "sessionId": session.id,
    }`,
  'core/agent-loop/src/agent.ts:461': `async def stream_reply(agent, prepared_call):
    request = agent.build_request()
    # 優先使用已準備好的模型連線
    client = prepared_call if prepared_call is not None else agent.llm
    async for chunk in client.stream(request):
        yield chunk  # 每次只交出一小段回覆`,
  'core/agent-loop/src/agent.ts:568': `async def handle_reply(agent, message):
    # Python 的串列推導式對應原始碼的 filter()
    calls = [block for block in message.content
             if block.type == "tool-call"]
    if not calls:
        return "completed"

    result = await agent.tools.execute(calls)
    agent.inbox.next_step.extend(result.additional_contexts)
    # None 對應 null，外層迴圈可以繼續
    return "completed" if result.concluded else None`,
  'core/agent-loop/src/agent.ts:375': `async def should_stop(agent, reason):
    # 即使一次 step 已結束，整個 turn 仍可能繼續
    if reason and not agent.inbox.next_step:
        await agent.notify("agent/turn-stopping")

    # 等待外掛時可能收到訊息，所以要再檢查一次
    return bool(reason and not agent.inbox.next_step)`,
  'fs/tool-fs/src/edit.ts:118': `async def edit(args, context):
    change = parse_edit_args(args)
    policy = await context.resolve_policy("edit", args)
    path = await context.fs.resolve(change.file_path)
    # 外掛可以提供版本條件，也可能回傳 None
    intent = await context.edit_intent(path)
    return await context.fs.edit_text(
        path, change.old_string, change.new_string,
        replace_all=change.replace_all,
        intent=intent, policy=policy,
    )`,
  'core/agent/src/index.ts:451': `async def create(registry, options):
    # Registry 只負責找出已註冊的工廠
    factory = registry.require_factory()
    return await factory.create_agent(registry.context, options)`,
  'core/session/src/session.ts:215': `def derive_messages(session):
    # 簡化示意：投影規則決定哪些事件要進入模型歷史
    messages = []
    for event in session.visible_events():
        message = project_message(event)
        if message is not None:
            messages.append(message)
    return messages`,
  'core/system-prompt/src/index.ts:696': `def collect_sections(global_layer, scope_layers):
    sections = {}
    # 從全域到局部，保留同名段落的註冊順序
    for layer in [global_layer, *scope_layers]:
        for name, items in layer.sections.items():
            sections.setdefault(name, []).extend(items)
    return sections`,
  'llm/llm/src/index.ts:955': `async def prepare_call(runtime, config):
    provider = config["provider"]
    adapter = runtime.registration(provider).adapter
    # 準備好轉接器，真正的串流請求稍後才送出
    return await adapter.prepare_call(provider, config["model"])`,
  'core/tools/src/pipeline.ts:421': `async def dispatch(pipeline, context):
    # 外掛可以參與執行，預設交給工具本體
    result = await pipeline.waterfall(
        "tools/execute", context,
        lambda: pipeline.dispatch_tool_body(context),
    )
    return pipeline.normalize_result(context, result)`,
  'bundle/base/cordis.patch.yml:541': `# 原檔是 YAML。這裡用 Python 字典表示部分設定。
plugins = [
    {"id": "tools", "name": "@deepseek-ai/dsh-tools"},
    {"id": "tool-registry-ptc", "disabled": True},
    {"id": "system-prompt", "name": "@deepseek-ai/dsh-system-prompt"},
    {"id": "agent-loop", "name": "@deepseek-ai/dsh-agent-loop"},
]
enabled = [p for p in plugins if not p.get("disabled", False)]`,
}

export function pythonExample(path: string | null, line: number | null) {
  return snippets[path?.replace(/^packages\//, '') + ':' + line]
}
