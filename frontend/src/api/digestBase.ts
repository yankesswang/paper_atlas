export function digestBase(): string {
  const env = (import.meta.env.VITE_DIGEST_URL as string | undefined)?.trim()
  if (env) return env.replace(/\/$/, '')
  return `${window.location.protocol}//${window.location.hostname}:1710`
}
