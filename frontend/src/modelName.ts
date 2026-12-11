export function modelDisplayName(id: string) {
  const name = id.replace(/^(?:lmstudio|ollama|vllm|llamacpp|comfyui|dkol|gcc):/i, '')
  const shortName = name.slice(name.lastIndexOf('/') + 1)
  return name === 'unsloth/qwen3.5-4b' ? `${shortName}（Unsloth）` : shortName
}
