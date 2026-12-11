import { useId } from 'react'
import type { NoteModel } from '../api/client'
import { modelDisplayName } from '../modelName'

export default function NoteModelSelect({ label, models, value, onChange }: {
  label: string; models: NoteModel[]; value: string; onChange: (id: string) => void
}) {
  const id = useId()
  const available = models.some((model) => model.id === value)
  return (
    <div className="field">
      <label htmlFor={id}>{label}</label>
      <select id={id} className="input" value={available ? value : ''} onChange={(e) => onChange(e.target.value)}>
        <option value="" disabled>{value ? `${modelDisplayName(value)} 暫時無法使用` : '請選擇模型'}</option>
        {models.map((model) => (
          <option key={model.id} value={model.id}>
            {modelDisplayName(model.id)}
          </option>
        ))}
      </select>
    </div>
  )
}
