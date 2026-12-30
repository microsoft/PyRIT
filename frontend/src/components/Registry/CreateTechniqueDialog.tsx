import TechniqueEditor from '@/components/Techniques/TechniqueEditor'

interface CreateTechniqueDialogProps {
  onClose: () => void
  onCreated: () => void
}

/** Registry creation uses the shared form, but retains its global admission path. */
export default function CreateTechniqueDialog({ onClose, onCreated }: CreateTechniqueDialogProps) {
  return <TechniqueEditor job={{ kind: 'create', onCreated }} onClose={onClose} />
}
